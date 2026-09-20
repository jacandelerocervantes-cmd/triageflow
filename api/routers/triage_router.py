"""Triage assessment and audit trail router for AI Clinical Triage API."""
from typing import Any, Dict, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request

from api.auth import AuthUser, get_current_user, get_current_user_optional
from api.queue_service import assessment_db
from api.schemas import TriageAssessmentRequest
from api.services.triage_service import evaluate_triage_assessment
from core.fhir import RiskAssessment, audit_repository
from core.fhir.compatibility import convert_risk_assessment_to_r4

triage_router = APIRouter(tags=["Triage Assessment"])


@triage_router.post("/api/v1/triage/assess", response_model=Union[RiskAssessment, Dict[str, Any]])
def assess_patient_triage(
    http_request: Request,
    request: TriageAssessmentRequest,
    fhir_version: str = "R5",
    current_user: Optional[AuthUser] = Depends(get_current_user_optional),
):
    """Executes initial ESI triage prediction using glass-box EBM and deterministic safety floor."""
    return evaluate_triage_assessment(
        request,
        fhir_version=fhir_version,
        current_user=current_user,
        featherless_client=http_request.app.state.featherless_client,
    )


@triage_router.get(
    "/api/v1/triage/assessment/{assessment_id}",
    response_model=Union[RiskAssessment, Dict[str, Any]],
)
def get_triage_assessment(
    assessment_id: str,
    fhir_version: str = "R5",
    current_user: AuthUser = Depends(get_current_user),
):
    """Returns full FHIR RiskAssessment with local EBM attributions, conformal prediction set,

    and comorbidity rules. Supports ?fhir_version=R4. Requires an authenticated clinician session.
    """
    if assessment_id not in assessment_db:
        raise HTTPException(status_code=404, detail="Assessment ID not found.")
    assessment = assessment_db[assessment_id]
    if fhir_version.upper() == "R4":
        return convert_risk_assessment_to_r4(assessment)
    return assessment


@triage_router.get("/api/v1/triage/audit-trail/{assessment_id}")
def get_assessment_audit_trail(
    assessment_id: str,
    current_user: AuthUser = Depends(get_current_user),
):
    """Returns immutable HL7 FHIR AuditEvents for this triage assessment,

    guaranteeing complete regulatory traceability under EU AI Act and GDPR/DSGVO Art. 9.
    Requires an authenticated clinician session.
    """
    events = audit_repository.get_by_assessment_id(assessment_id)
    if not events:
        raise HTTPException(status_code=404, detail="Audit trail not found for this assessment.")
    return {
        "assessment_id": assessment_id,
        "events_count": len(events),
        "events": events,
    }
