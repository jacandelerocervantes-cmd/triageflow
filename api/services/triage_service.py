"""Clinical triage evaluation pipeline service.

Executes the multi-tier explainable triage decision workflow:
1. Hemodynamic biomarker derivation (Shock Index, MAP, PP, qSOFA)
2. Early warning scores (NEWS2, PEWS, ROX)
3. Clinical comorbidity compounding rules
4. Deterministic clinical safety guardrails (Overrides)
5. Explainable Boosting Machine (EBM) inference
6. ESI Decision Points C and D (Resources & Danger Zone)
7. Conformal prediction uncertainty sets
8. Local explainability attributions
9. Deterministic explanation synthesis with optional semantic translation
10. Immutable HL7 FHIR R5 AuditEvent recording and queue persistence
"""

import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from fastapi import HTTPException, status

from api.auth import AuthUser
from api.explainer_service import build_clinical_explanation
from api.queue_service import add_queue_entry, assessment_db
from api.schemas import TriageAssessmentRequest
from api.services.local_attributions import build_local_attributions
from api.services.supplementary_explanation import add_supplementary_explanation
from api.state import get_triage_model, related_person_db
from core.clinical_indices import compute_news2, compute_pews, compute_rox_index
from core.comorbidities import evaluate_patient_comorbidities
from core.esi_resources import resolve_esi_tree
from core.fhir import (
    AuditActionType,
    FHIRAuditEvent,
    RiskAssessment,
    audit_repository,
    create_fhir_related_person,
)
from core.fhir.compatibility import convert_risk_assessment_to_r4
from core.hemodynamics import extract_hemodynamic_profile
from core.retriage_policy import calculate_next_reassessment_due
from ml_engine.conformal_predictor import default_conformal_predictor
from ml_engine.safety_guardrails import evaluate_clinical_safety_guardrails
from services.featherless_service import FeatherlessClient


def evaluate_triage_assessment(
    request: TriageAssessmentRequest,
    fhir_version: str = "R5",
    current_user: Optional[AuthUser] = None,
    featherless_client: Optional[FeatherlessClient] = None,
) -> Union[RiskAssessment, Dict[str, Any]]:
    """Evaluates full clinical triage prediction and records immutable FHIR resources."""
    if os.getenv("REQUIRE_ASSESSMENT_AUTH", "true").lower() == "true" and current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required for triage assessment.",
        )

    try:
        triage_model = get_triage_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="Triage ML model is not available.") from exc

    current_time = datetime.now(timezone.utc).isoformat()

    # 1. Compute derived hemodynamic biomarkers
    hemodynamic_profile = extract_hemodynamic_profile(
        heart_rate=request.heart_rate,
        systolic_bp=request.systolic_bp,
        diastolic_bp=request.diastolic_bp,
        respiratory_rate=request.respiratory_rate,
        spo2=request.spo2,
        consciousness=request.consciousness,
    )

    # 1b. Compute early warning scores (NEWS2, PEWS, ROX)
    news2_score, news2_risk = compute_news2(
        respiratory_rate=request.respiratory_rate,
        spo2=request.spo2,
        on_supplemental_oxygen=request.on_supplemental_oxygen,
        temperature_c=request.temperature_c,
        systolic_bp=request.systolic_bp,
        heart_rate=request.heart_rate,
        consciousness=request.consciousness,
        has_hypercapnic_failure=request.has_hypercapnic_failure or request.has_copd,
    )
    hemodynamic_profile["news2_score"] = news2_score
    hemodynamic_profile["news2_risk"] = news2_risk

    pews_score = None
    pews_risk = None
    if request.age < 18:
        pews_score, pews_risk = compute_pews(
            behavior=request.behavior,
            capillary_refill_seconds=int(request.capillary_refill_seconds),
            heart_rate=request.heart_rate,
            respiratory_rate=request.respiratory_rate,
            work_of_breathing=request.work_of_breathing,
            age_years=request.age,
        )
        hemodynamic_profile["pews_score"] = pews_score
        hemodynamic_profile["pews_risk"] = pews_risk

    rox_index = None
    rox_status = None
    if request.spo2 < 95.0 or request.on_supplemental_oxygen or request.fio2_fraction > 0.21:
        rox_index, rox_status = compute_rox_index(
            spo2=request.spo2,
            fio2_fraction=request.fio2_fraction,
            respiratory_rate=request.respiratory_rate,
        )
        hemodynamic_profile["rox_index"] = rox_index
        hemodynamic_profile["rox_status"] = rox_status

    # 2. Evaluate Clinical Comorbidity Compounding Rules (Phase 1)
    comorbidity_result = evaluate_patient_comorbidities(
        has_anticoagulation=request.has_anticoagulation,
        has_head_trauma=request.has_head_trauma,
        has_copd=request.has_copd,
        has_chf=request.has_chf,
        is_immunosuppressed=request.is_immunosuppressed,
        temperature_c=request.temperature_c,
        respiratory_rate=request.respiratory_rate,
        spo2=request.spo2,
        gcs=request.gcs,
        age=request.age,
        qsofa_score=hemodynamic_profile["qsofa_score"],
    )

    # 3. Evaluate Clinical Safety Guardrails (Deterministic Overrides)
    safety_context = request.chief_complaint
    if request.is_pregnant:
        safety_context += " pregnant"
    if request.has_suicidal_ideation:
        safety_context += " suicidal"
    override_level, override_rule, override_reason = evaluate_clinical_safety_guardrails(
        heart_rate=request.heart_rate,
        systolic_bp=request.systolic_bp,
        diastolic_bp=request.diastolic_bp,
        respiratory_rate=request.respiratory_rate,
        spo2=request.spo2,
        temperature_c=request.temperature_c,
        consciousness=request.consciousness,
        chief_complaint=safety_context,
        shock_index=hemodynamic_profile["shock_index"],
        age=request.age,
        news2_score=news2_score,
        rox_index=rox_index,
        pews_score=pews_score,
    )

    # 4. Prepare feature vector for EBM glass-box model
    patient_row = pd.DataFrame([{
        "age": request.age,
        "sex": "F" if request.gender.lower().startswith("f") else ("M" if request.gender.lower().startswith("m") else "X"),
        "chief_complaint": request.chief_complaint,
        "heart_rate": request.heart_rate,
        "systolic_bp": request.systolic_bp,
        "diastolic_bp": request.diastolic_bp,
        "respiratory_rate": request.respiratory_rate,
        "spo2": request.spo2,
        "temperature_c": request.temperature_c,
        "pain_score": request.pain_score,
        "consciousness": request.consciousness,
        "shock_index": hemodynamic_profile["shock_index"],
        "mean_arterial_pressure": hemodynamic_profile["mean_arterial_pressure"],
        "pulse_pressure": hemodynamic_profile["pulse_pressure"],
        "qsofa_score": hemodynamic_profile["qsofa_score"],
        "is_hypoxic": int(request.spo2 < 90.0),
        "is_hypotensive": int(request.systolic_bp < 90.0),
        "is_tachycardic": int(request.heart_rate > 100.0),
        "is_febrile": int(request.temperature_c >= 38.0),
        "altered_consciousness": int(request.consciousness.strip().lower() != "alert"),
    }])

    # 5. Predict using EBM model
    probabilities_raw = triage_model.predict_proba(patient_row)[0]
    classes = list(triage_model.classes_)
    prob_dict = {f"ESI-{c}": float(probabilities_raw[i]) for i, c in enumerate(classes)}

    model_predicted_level = int(triage_model.predict(patient_row)[0])
    model_confidence = float(np.max(probabilities_raw))

    # Determine final level considering safety guardrails, comorbidity ceilings, and ESI C/D resources
    final_esi_level = model_predicted_level
    is_override = False

    # 5b. Evaluate ESI Decision Points C and D (Resources & Danger Zone)
    comorbs_list = []
    if request.has_copd:
        comorbs_list.append("copd")
    if request.has_chf:
        comorbs_list.append("chf")
    if request.has_anticoagulation:
        comorbs_list.append("anticoagulation")

    esi_tree_res = resolve_esi_tree(
        ebm_predicted_level=model_predicted_level,
        chief_complaint=request.chief_complaint,
        age=request.age,
        heart_rate=request.heart_rate,
        respiratory_rate=request.respiratory_rate,
        spo2=request.spo2,
        pain_score=request.pain_score,
        comorbidities=comorbs_list,
        guardrail_override_level=override_level,
    )
    final_esi_level = esi_tree_res.final_esi_level
    hemodynamic_profile["predicted_resources_count"] = esi_tree_res.predicted_resource_count
    hemodynamic_profile["predicted_resources"] = esi_tree_res.predicted_resources

    if override_level is not None:
        final_esi_level = min(final_esi_level, override_level)
        is_override = True

    if esi_tree_res.danger_zone_escalation:
        is_override = True
        dz_text = f"ESI Point D Danger Zone: {'; '.join(esi_tree_res.danger_zone_reasons)}"
        override_reason = f"{override_reason}; {dz_text}" if override_reason else dz_text

    if comorbidity_result.effective_esi_ceiling is not None:
        if final_esi_level > comorbidity_result.effective_esi_ceiling:
            final_esi_level = comorbidity_result.effective_esi_ceiling
            is_override = True
            comorb_reason = "; ".join(comorbidity_result.summary_notes)
            override_reason = f"{override_reason}; {comorb_reason}" if override_reason else comorb_reason

    # 6. Conformal Prediction Set
    conformal_res = default_conformal_predictor.predict_conformal_set(
        probabilities_raw,
        point_prediction=final_esi_level,
        alpha=request.conformal_alpha,
        risk_profile=request.risk_profile or "standard",
        safety_override=is_override,
    )

    # 7. Extract local explainability attributions from EBM
    local_exp = triage_model.explain_local(patient_row)
    exp_data = local_exp.data(0)

    attributions_list = build_local_attributions(
        exp_data["names"], exp_data["scores"], classes, final_esi_level, patient_row,
    )
    top_attributions = attributions_list[:5]

    # 8. Build structured clinical explanation with Conformal Uncertainty & Comorbidities
    prediction = build_clinical_explanation(
        esi_level=final_esi_level,
        confidence=model_confidence,
        probabilities=prob_dict,
        top_attributions=top_attributions,
        safety_override=is_override,
        override_reason=override_reason,
        hemodynamic_profile=hemodynamic_profile,
        conformal_prediction_set=conformal_res.prediction_set,
        is_borderline=conformal_res.is_borderline,
        decision_margin=conformal_res.decision_margin,
        comorbidity_rules_triggered=[t.rule_id for t in comorbidity_result.triggered_rules],
    )
    if request.use_featherless:
        client = featherless_client or FeatherlessClient()
        prediction.supplementary_explanation = add_supplementary_explanation(
            client=client,
            local_attributions=top_attributions,
            language=request.language,
        )

    patient_id: str = request.patient_id or f"PAT-{uuid.uuid4().hex[:6].upper()}"
    request.patient_id = patient_id
    assessment_id = f"RA-{uuid.uuid4().hex[:8].upper()}"
    encounter_id = f"ENC-{uuid.uuid4().hex[:8].upper()}"

    risk_assessment = RiskAssessment(
        id=assessment_id,
        subject_id=patient_id,
        encounter_id=encounter_id,
        occurrence_datetime=current_time,
        prediction=prediction,
        nurse_validated=False,
    )

    # 10. Record immutable HL7 FHIR AuditEvent (EU AI Act & DSGVO Art. 9)
    medication_safety = [
        treatment for treatment in request.suggested_treatments
        if any(allergy.lower() in treatment.lower() for allergy in request.declared_allergies)
    ]
    audit_event = FHIRAuditEvent(
        patient_id=patient_id,
        assessment_id=assessment_id,
        action=AuditActionType.INITIAL_TRIAGE_ASSESSMENT,
        input_vitals={
            "heart_rate": request.heart_rate,
            "systolic_bp": request.systolic_bp,
            "diastolic_bp": request.diastolic_bp,
            "respiratory_rate": request.respiratory_rate,
            "spo2": request.spo2,
            "temperature_c": request.temperature_c,
            "pain_score": request.pain_score,
            "consciousness": request.consciousness,
            "source": request.source,
        },
        computed_biomarkers=hemodynamic_profile,
        predicted_esi=final_esi_level,
        conformal_prediction_set=conformal_res.prediction_set,
        comorbidity_triggers=[t.rule_id for t in comorbidity_result.triggered_rules],
        decision_rules=[rule for rule in [override_rule] if rule] + [t.rule_id for t in comorbidity_result.triggered_rules],
        external_calls=[
            {
                "provider": "featherless",
                "purpose": "supplementary_explanation",
                "configured": bool(featherless_client and featherless_client.is_configured),
                "outcome": _supplementary_outcome(prediction.supplementary_explanation),
            },
            {"provider": "medication_safety", "matched_allergy_treatments": medication_safety},
        ],
    )
    audit_repository.record_event(audit_event)

    # Save in-memory
    assessment_db[assessment_id] = risk_assessment

    # Map Emergency Contact to FHIR RelatedPerson if provided
    if request.emergency_contact:
        related_person = create_fhir_related_person(
            patient_id=patient_id,
            name=request.emergency_contact.name,
            relationship_code=request.emergency_contact.relationship,
            phone=request.emergency_contact.phone,
            notified_at=request.emergency_contact.notified_at,
            related_person_id=f"RP-{assessment_id}",
        )
        related_person_db[assessment_id] = related_person

    # Add to active queue
    next_due_dt = calculate_next_reassessment_due(datetime.now(timezone.utc), final_esi_level)
    ticket_number = f"TK-{uuid.uuid4().hex[:6].upper()}"
    queue_entry = {
        "assessment_id": assessment_id,
        "encounter_id": encounter_id,
        "patient_id": patient_id,
        "ticket_number": ticket_number,
        "patient_name": f"{request.family_name}, {request.given_name}",
        "age": request.age,
        "gender": request.gender,
        "chief_complaint": request.chief_complaint,
        "esi_level": final_esi_level,
        "esi_label": prediction.esi_label,
        "esi_color": prediction.esi_color,
        "arrival_time": current_time,
        "last_assessed_at": current_time,
        "next_reassessment_due_at": next_due_dt.isoformat(),
        "reassessment_count": 0,
        "emergency_contact": request.emergency_contact.model_dump() if request.emergency_contact else None,
        "vitals": {
            "heart_rate": request.heart_rate,
            "systolic_bp": request.systolic_bp,
            "diastolic_bp": request.diastolic_bp,
            "respiratory_rate": request.respiratory_rate,
            "spo2": request.spo2,
            "temperature_c": request.temperature_c,
            "shock_index": hemodynamic_profile["shock_index"],
        },
        "is_safety_override": is_override,
        "nurse_validated": False,
    }
    add_queue_entry(queue_entry)

    if fhir_version.upper() == "R4":
        return convert_risk_assessment_to_r4(risk_assessment)
    return risk_assessment


def _supplementary_outcome(supplementary_explanation: object) -> str:
    """Provide a non-secret audit outcome without provider response details."""
    if supplementary_explanation is None:
        return "not_requested_local_clinical_rationale_preserved"
    if getattr(supplementary_explanation, "used_local_fallback", True):
        return "local_fallback_local_clinical_rationale_preserved"
    return "supplementary_explanation_returned_local_clinical_rationale_preserved"
