"""Retriage, family notification, and clinical validation router for AI Clinical Triage API."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status

from api.auth import AuthUser, get_current_user
from api.queue_service import (
    _queue_lock,
    apply_validation_to_queue,
    assessment_db,
    patient_queue_db,
)
from api.schemas import NurseValidationRequest, ReassessmentRequest
from api.services.retriage_service import evaluate_patient_reassessment
from api.state import related_person_db
from core.fhir import (
    AuditActionType,
    FHIRAuditEvent,
    audit_repository,
    detect_override_pattern,
)

retriage_router = APIRouter(tags=["Retriage & Validation"])


@retriage_router.post("/api/v1/triage/reassess/{assessment_id}")
def reassess_patient_triage(
    assessment_id: str,
    payload: ReassessmentRequest,
    current_user: AuthUser = Depends(get_current_user),
):
    """Continuous ED clinical reassessment endpoint.

    Re-runs full multi-tier clinical pipeline.
    If acuity increases (lower ESI number), deterioration_detected is flagged true in FHIR AuditEvent.
    """
    return evaluate_patient_reassessment(assessment_id, payload, current_user)


@retriage_router.post("/api/v1/triage/notify-family/{assessment_id}")
def notify_family_contact(
    assessment_id: str,
    current_user: AuthUser = Depends(get_current_user),
):
    """Records an emergency contact notification event for clinical audit compliance."""
    if assessment_id not in assessment_db:
        raise HTTPException(status_code=404, detail="Assessment ID not found.")

    assessment = assessment_db[assessment_id]
    related_person = related_person_db.get(assessment_id)
    contact_dict = None

    with _queue_lock:
        for item in patient_queue_db:
            if item["assessment_id"] == assessment_id:
                contact_dict = item.get("emergency_contact")
                break

    if not related_person and not contact_dict:
        raise HTTPException(
            status_code=422,
            detail="No emergency family contact registered for this patient assessment.",
        )

    now_iso = datetime.now(timezone.utc).isoformat()

    if related_person:
        related_person.notified_at = now_iso

    with _queue_lock:
        for item in patient_queue_db:
            if item["assessment_id"] == assessment_id and item.get("emergency_contact"):
                item["emergency_contact"]["notified_at"] = now_iso
                contact_dict = item["emergency_contact"]
                break

    contact_name = contact_dict.get("name", "Family") if contact_dict else (related_person.name[0].family if related_person else "Contact")
    relationship = contact_dict.get("relationship", "Next of Kin") if contact_dict else "RelatedPerson"

    audit_event = FHIRAuditEvent(
        patient_id=assessment.subject_id,
        assessment_id=assessment_id,
        action=AuditActionType.FAMILY_NOTIFICATION,
        clinician_id=current_user.username,
        predicted_esi=assessment.prediction.esi_level,
        override_justification=f"Family emergency contact notification registered for {contact_name} ({relationship})",
    )
    audit_repository.record_event(audit_event)

    return {
        "status": "success",
        "assessment_id": assessment_id,
        "notified_at": now_iso,
        "emergency_contact": contact_dict,
        "audit_event_id": audit_event.id,
    }


@retriage_router.post("/api/v1/triage/validate/{assessment_id}")
def validate_triage_assessment(
    assessment_id: str,
    payload: NurseValidationRequest,
    current_user: AuthUser = Depends(get_current_user),
):
    """Records nurse confirmation or clinical override of the automated ESI recommendation.

    Enforces clinical safety floor and RBAC (only physician/admin can downgrade ESI-1/2).
    """
    if assessment_id not in assessment_db:
        raise HTTPException(status_code=404, detail="Assessment ID not found.")

    assessment = assessment_db[assessment_id]
    clinician_id = current_user.username
    user_roles = current_user.roles

    # Clinical Safety Floor & RBAC checks
    if payload.nurse_override_level is not None:
        initial_esi = assessment.prediction.esi_level
        if initial_esi in [1, 2] and payload.nurse_override_level > initial_esi:
            has_physician_authority = any(r in user_roles for r in ["physician", "admin"])
            if not has_physician_authority:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=(
                        f"RBAC Authorization Required: Clinician '{clinician_id}' lacks authority to downgrade "
                        f"critical/emergent patient (ESI-{initial_esi} -> ESI-{payload.nurse_override_level}). "
                        "Downgrading ESI-1 or ESI-2 cases requires an emergency physician or clinical administrator role."
                    ),
                )

            if payload.nurse_override_level >= 4 and assessment.prediction.is_safety_override:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        f"Clinical Safety Floor Violation: Cannot downgrade patient with active safety override "
                        f"({assessment.prediction.safety_override_reason}) to non-urgent ESI-{payload.nurse_override_level}."
                    ),
                )
            if not payload.nurse_notes or len(payload.nurse_notes.strip()) < 20:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=(
                        "Clinical Safety Floor Mandate: Downgrading a critical/emergent patient (ESI-1 or ESI-2) "
                        "requires a detailed clinical justification note (minimum 20 characters) for regulatory audit compliance."
                    ),
                )

    assessment.nurse_validated = payload.nurse_validated
    assessment.nurse_override_level = payload.nurse_override_level
    assessment.nurse_notes = payload.nurse_notes

    # Update queue entry
    apply_validation_to_queue(assessment_id, payload.nurse_override_level)

    # Record immutable audit event for clinician action
    action = (
        AuditActionType.CLINICIAN_OVERRIDE
        if payload.nurse_override_level is not None
        else AuditActionType.CLINICIAN_VALIDATION
    )
    audit_event = FHIRAuditEvent(
        patient_id=assessment.subject_id,
        assessment_id=assessment_id,
        action=action,
        clinician_id=clinician_id,
        predicted_esi=assessment.prediction.esi_level,
        is_overridden=payload.nurse_override_level is not None,
        override_esi=payload.nurse_override_level,
        override_justification=payload.nurse_notes,
    )
    audit_repository.record_event(audit_event)

    # Check for systematic clinician override patterns for clinical governance review
    pattern_flagged = None
    if payload.nurse_override_level is not None:
        pattern_flagged = detect_override_pattern(clinician_id)

    return {
        "status": "success",
        "assessment_id": assessment_id,
        "nurse_validated": assessment.nurse_validated,
        "nurse_override_level": assessment.nurse_override_level,
        "audit_event_id": audit_event.id,
        "clinician_id": clinician_id,
        "pattern_flagged": pattern_flagged,
    }

