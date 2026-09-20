"""Clinical retriage and continuous reassessment service.

Executes re-evaluation of patients in the emergency department queue:
- Computes updated hemodynamic biomarkers and early warning scores (NEWS2, PEWS, ROX)
- Evaluates clinical comorbidity compounding rules
- Enforces deterministic safety guardrails
- Runs EBM inference and ESI decision points C & D
- Obtains conformal uncertainty prediction set
- Detects clinical deterioration (acuity escalation)
- Updates in-memory RiskAssessment and active queue entry
- Records immutable HL7 FHIR AuditEvent
"""
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd
from fastapi import HTTPException

from api.auth import AuthUser
from api.explainer_service import build_clinical_explanation
from api.queue_service import _queue_lock, assessment_db, patient_queue_db
from api.schemas import ReassessmentRequest
from api.services.local_attributions import build_local_attributions
from api.state import get_triage_model
from core.clinical_indices import compute_news2, compute_pews, compute_rox_index
from core.comorbidities import evaluate_patient_comorbidities
from core.esi_resources import resolve_esi_tree
from core.fhir import AuditActionType, FHIRAuditEvent, audit_repository
from core.hemodynamics import extract_hemodynamic_profile
from core.retriage_policy import calculate_next_reassessment_due
from ml_engine.conformal_predictor import default_conformal_predictor
from ml_engine.safety_guardrails import evaluate_clinical_safety_guardrails


def evaluate_patient_reassessment(
    assessment_id: str,
    payload: ReassessmentRequest,
    current_user: AuthUser,
) -> Dict[str, Any]:
    """Re-runs the clinical assessment pipeline for an existing patient encounter."""
    if assessment_id not in assessment_db:
        raise HTTPException(status_code=404, detail="Assessment ID not found.")

    old_assessment = assessment_db[assessment_id]
    prior_esi_level = old_assessment.prediction.esi_level

    # Find matching patient in queue for baseline demographic context
    queue_item = None
    with _queue_lock:
        for item in patient_queue_db:
            if item["assessment_id"] == assessment_id:
                queue_item = item
                break

    age = queue_item.get("age", 40) if queue_item else 40
    gender = queue_item.get("gender", "unknown") if queue_item else "unknown"
    chief_complaint = queue_item.get("chief_complaint", "Clinical Reassessment") if queue_item else "Clinical Reassessment"
    patient_id = old_assessment.subject_id

    # 1. Derived hemodynamic biomarkers with updated vitals
    hemodynamic_profile = extract_hemodynamic_profile(
        heart_rate=payload.heart_rate,
        systolic_bp=payload.systolic_bp,
        diastolic_bp=payload.diastolic_bp,
        respiratory_rate=payload.respiratory_rate,
        spo2=payload.spo2,
        consciousness=payload.consciousness,
    )

    # 1b. Early warning scores
    news2_score, news2_risk = compute_news2(
        respiratory_rate=payload.respiratory_rate,
        spo2=payload.spo2,
        on_supplemental_oxygen=payload.on_supplemental_oxygen,
        temperature_c=payload.temperature_c,
        systolic_bp=payload.systolic_bp,
        heart_rate=payload.heart_rate,
        consciousness=payload.consciousness,
        has_hypercapnic_failure=payload.has_hypercapnic_failure,
    )
    hemodynamic_profile["news2_score"] = news2_score
    hemodynamic_profile["news2_risk"] = news2_risk

    pews_score = None
    pews_risk = None
    if age < 18:
        pews_score, pews_risk = compute_pews(
            behavior=payload.behavior,
            capillary_refill_seconds=int(payload.capillary_refill_seconds),
            heart_rate=payload.heart_rate,
            respiratory_rate=payload.respiratory_rate,
            work_of_breathing=payload.work_of_breathing,
            age_years=age,
        )
        hemodynamic_profile["pews_score"] = pews_score
        hemodynamic_profile["pews_risk"] = pews_risk

    rox_index = None
    rox_status = None
    if payload.spo2 < 95.0 or payload.on_supplemental_oxygen or payload.fio2_fraction > 0.21:
        rox_index, rox_status = compute_rox_index(
            spo2=payload.spo2,
            fio2_fraction=payload.fio2_fraction,
            respiratory_rate=payload.respiratory_rate,
        )
        hemodynamic_profile["rox_index"] = rox_index
        hemodynamic_profile["rox_status"] = rox_status

    # 2. Evaluate Clinical Comorbidity Compounding Rules
    comorbidity_result = evaluate_patient_comorbidities(
        has_anticoagulation=False,
        has_head_trauma=False,
        has_copd=payload.has_hypercapnic_failure,
        has_chf=False,
        is_immunosuppressed=False,
        temperature_c=payload.temperature_c,
        respiratory_rate=payload.respiratory_rate,
        spo2=payload.spo2,
        gcs=15 if payload.consciousness.strip().lower() == "alert" else 13,
        age=age,
        qsofa_score=hemodynamic_profile["qsofa_score"],
    )

    # 3. Clinical Safety Guardrails
    override_level, override_rule, override_reason = evaluate_clinical_safety_guardrails(
        heart_rate=payload.heart_rate,
        systolic_bp=payload.systolic_bp,
        diastolic_bp=payload.diastolic_bp,
        respiratory_rate=payload.respiratory_rate,
        spo2=payload.spo2,
        temperature_c=payload.temperature_c,
        consciousness=payload.consciousness,
        chief_complaint=chief_complaint,
        shock_index=hemodynamic_profile["shock_index"],
        age=age,
        news2_score=news2_score,
        rox_index=rox_index,
        pews_score=pews_score,
    )

    # 4. Prepare feature vector for EBM model
    patient_row = pd.DataFrame([{
        "age": age,
        "sex": "F" if gender.lower().startswith("f") else ("M" if gender.lower().startswith("m") else "X"),
        "chief_complaint": chief_complaint,
        "heart_rate": payload.heart_rate,
        "systolic_bp": payload.systolic_bp,
        "diastolic_bp": payload.diastolic_bp,
        "respiratory_rate": payload.respiratory_rate,
        "spo2": payload.spo2,
        "temperature_c": payload.temperature_c,
        "pain_score": payload.pain_score,
        "consciousness": payload.consciousness,
        "shock_index": hemodynamic_profile["shock_index"],
        "mean_arterial_pressure": hemodynamic_profile["mean_arterial_pressure"],
        "pulse_pressure": hemodynamic_profile["pulse_pressure"],
        "qsofa_score": hemodynamic_profile["qsofa_score"],
        "is_hypoxic": int(payload.spo2 < 90.0),
        "is_hypotensive": int(payload.systolic_bp < 90.0),
        "is_tachycardic": int(payload.heart_rate > 100.0),
        "is_febrile": int(payload.temperature_c >= 38.0),
        "altered_consciousness": int(payload.consciousness.strip().lower() != "alert"),
    }])

    # 5. Predict using EBM model
    try:
        model = get_triage_model()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail="Triage ML model is not available.") from exc

    probabilities_raw = model.predict_proba(patient_row)[0]
    classes = list(model.classes_)
    prob_dict = {f"ESI-{c}": float(probabilities_raw[i]) for i, c in enumerate(classes)}
    model_predicted_level = int(model.predict(patient_row)[0])
    model_confidence = float(np.max(probabilities_raw))

    final_esi_level = model_predicted_level
    is_override = False

    # 5b. Evaluate ESI Decision Points C and D
    esi_tree_res = resolve_esi_tree(
        ebm_predicted_level=model_predicted_level,
        chief_complaint=chief_complaint,
        age=age,
        heart_rate=payload.heart_rate,
        respiratory_rate=payload.respiratory_rate,
        spo2=payload.spo2,
        pain_score=payload.pain_score,
        comorbidities=[],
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

    # 6. Conformal Prediction Set
    conformal_res = default_conformal_predictor.predict_conformal_set(
        probabilities_raw,
        point_prediction=final_esi_level,
        alpha=0.10,
        risk_profile="standard",
        safety_override=is_override,
    )

    # 7. Local explainability attributions
    local_exp = model.explain_local(patient_row)
    exp_data = local_exp.data(0)
    attributions_list = build_local_attributions(
        exp_data["names"], exp_data["scores"], classes, final_esi_level, patient_row,
    )
    top_attributions = attributions_list[:5]

    # 8. Build structured clinical explanation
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

    deterioration_detected = bool(final_esi_level < prior_esi_level)
    now_utc = datetime.now(timezone.utc)
    now_iso = now_utc.isoformat()
    next_due_dt = calculate_next_reassessment_due(now_utc, final_esi_level)

    # Update in-memory RiskAssessment
    old_assessment.prediction = prediction
    old_assessment.occurrence_datetime = now_iso

    # Update queue entry
    with _queue_lock:
        if queue_item:
            queue_item["esi_level"] = final_esi_level
            queue_item["esi_label"] = prediction.esi_label
            queue_item["esi_color"] = prediction.esi_color
            queue_item["is_safety_override"] = is_override
            queue_item["last_assessed_at"] = now_iso
            queue_item["next_reassessment_due_at"] = next_due_dt.isoformat()
            queue_item["reassessment_count"] = queue_item.get("reassessment_count", 0) + 1
            queue_item["deterioration_detected"] = deterioration_detected
            queue_item["vitals"] = {
                "heart_rate": payload.heart_rate,
                "systolic_bp": payload.systolic_bp,
                "diastolic_bp": payload.diastolic_bp,
                "respiratory_rate": payload.respiratory_rate,
                "spo2": payload.spo2,
                "temperature_c": payload.temperature_c,
                "shock_index": hemodynamic_profile["shock_index"],
            }

    # 10. Record immutable HL7 FHIR AuditEvent for continuous retriage
    audit_event = FHIRAuditEvent(
        patient_id=patient_id,
        assessment_id=assessment_id,
        action=AuditActionType.REASSESSMENT,
        clinician_id=current_user.username,
        input_vitals={
            "heart_rate": payload.heart_rate,
            "systolic_bp": payload.systolic_bp,
            "diastolic_bp": payload.diastolic_bp,
            "respiratory_rate": payload.respiratory_rate,
            "spo2": payload.spo2,
            "temperature_c": payload.temperature_c,
            "pain_score": payload.pain_score,
            "consciousness": payload.consciousness,
        },
        computed_biomarkers=hemodynamic_profile,
        predicted_esi=final_esi_level,
        conformal_prediction_set=conformal_res.prediction_set,
        deterioration_detected=deterioration_detected,
        is_overridden=is_override,
        override_esi=prior_esi_level,
        override_justification=payload.reassessment_notes or (
            f"Acuity escalated from ESI-{prior_esi_level} to ESI-{final_esi_level}"
            if deterioration_detected else "Routine clinical retriage"
        ),
    )
    audit_repository.record_event(audit_event)

    return {
        "status": "success",
        "assessment_id": assessment_id,
        "ticket_number": queue_item.get("ticket_number") if queue_item else None,
        "prior_esi_level": prior_esi_level,
        "new_esi_level": final_esi_level,
        "deterioration_detected": deterioration_detected,
        "next_reassessment_due_at": next_due_dt.isoformat(),
        "audit_event_id": audit_event.id,
        "prediction": prediction,
    }
