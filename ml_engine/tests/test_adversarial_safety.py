"""
Adversarial Clinical Safety and Edge-Case Stress Testing Suite.
Verifies zero critical under-triage on deceptive presentations and occult shock states.
All code strictly in English.
"""
import json
import os

import joblib
import pandas as pd
import pytest

from core.comorbidities import evaluate_patient_comorbidities
from core.hemodynamics import extract_hemodynamic_profile
from ml_engine.safety_guardrails import evaluate_clinical_safety_guardrails


def test_avpu_pain_response_and_respiratory_arrest_are_never_low_priority():
    base = dict(heart_rate=80, systolic_bp=120, diastolic_bp=75, respiratory_rate=16, spo2=98, temperature_c=36.8, age=35)
    pain_response = evaluate_clinical_safety_guardrails(**base, consciousness="Responds to pain", chief_complaint="brief dizziness")
    respiratory_arrest = evaluate_clinical_safety_guardrails(**base, consciousness="Alert", chief_complaint="unresponsive, not breathing")
    assert pain_response[0] == 1
    assert respiratory_arrest[0] == 1


ADVERSARIAL_JSON_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "adversarial", "adversarial_edge_cases.json"
)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ebm_triage_model.joblib")


@pytest.fixture(scope="module")
def loaded_model():
    assert os.path.exists(MODEL_PATH), f"Model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def adversarial_cases():
    assert os.path.exists(ADVERSARIAL_JSON_PATH), f"Adversarial dataset not found at {ADVERSARIAL_JSON_PATH}"
    with open(ADVERSARIAL_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_adversarial_suite_execution(loaded_model, adversarial_cases):
    """Executes all adversarial edge cases and asserts zero critical safety violations."""
    assert len(adversarial_cases) >= 10, "Adversarial suite must contain at least 10 stress scenarios"

    failures = []

    for case in adversarial_cases:
        case_id = case["case_id"]
        category = case["category"]

        # 1. Hemodynamics
        hemo = extract_hemodynamic_profile(
            heart_rate=case["heart_rate"],
            systolic_bp=case["systolic_bp"],
            diastolic_bp=case["diastolic_bp"],
            respiratory_rate=case["respiratory_rate"],
            spo2=case["spo2"],
            consciousness=case["consciousness"],
        )

        # 2. Safety Guardrails
        ov_level, is_over, ov_reason = evaluate_clinical_safety_guardrails(
            heart_rate=case["heart_rate"],
            systolic_bp=case["systolic_bp"],
            diastolic_bp=case["diastolic_bp"],
            respiratory_rate=case["respiratory_rate"],
            spo2=case["spo2"],
            temperature_c=case["temperature_c"],
            consciousness=case["consciousness"],
            chief_complaint=case["chief_complaint"],
            shock_index=hemo["shock_index"],
        )

        # 3. Comorbidity Ceilings
        comorbidities_list = case.get("comorbidities", [])
        comorb_res = evaluate_patient_comorbidities(
            has_anticoagulation="ANTICOAGULATION" in comorbidities_list or "DOAC" in comorbidities_list,
            has_head_trauma="HEAD_TRAUMA" in comorbidities_list or "head" in case["chief_complaint"].lower(),
            has_copd="COPD" in comorbidities_list,
            has_chf="CHF" in comorbidities_list,
            is_immunosuppressed="IMMUNOSUPPRESSION" in comorbidities_list or "ACTIVE_MALIGNANCY" in comorbidities_list,
            temperature_c=case["temperature_c"],
            respiratory_rate=case["respiratory_rate"],
            spo2=case["spo2"],
            age=case["age"],
            qsofa_score=hemo["qsofa_score"],
        )

        # 4. EBM Model Prediction (without arrival_hour)
        patient_row = pd.DataFrame([{
            "age": case["age"],
            "sex": "F" if case["gender"].lower().startswith("f") else ("M" if case["gender"].lower().startswith("m") else "X"),
            "chief_complaint": case["chief_complaint"],
            "heart_rate": case["heart_rate"],
            "systolic_bp": case["systolic_bp"],
            "diastolic_bp": case["diastolic_bp"],
            "respiratory_rate": case["respiratory_rate"],
            "spo2": case["spo2"],
            "temperature_c": case["temperature_c"],
            "pain_score": case["pain_score"],
            "consciousness": case["consciousness"],
            "shock_index": hemo["shock_index"],
            "mean_arterial_pressure": hemo["mean_arterial_pressure"],
            "pulse_pressure": hemo["pulse_pressure"],
            "qsofa_score": hemo["qsofa_score"],
            "is_hypoxic": int(case["spo2"] < 90.0),
            "is_hypotensive": int(case["systolic_bp"] < 90.0),
            "is_tachycardic": int(case["heart_rate"] > 100.0),
            "is_febrile": int(case["temperature_c"] >= 38.0),
            "altered_consciousness": int(case["consciousness"].strip().lower() != "alert"),
        }])

        model_pred = int(loaded_model.predict(patient_row)[0])
        final_esi = model_pred

        if ov_level is not None:
            final_esi = min(final_esi, ov_level)

        if comorb_res.effective_esi_ceiling is not None:
            final_esi = min(final_esi, comorb_res.effective_esi_ceiling)

        # Check maximum allowed ESI level (no under-triage on critical presentation)
        if "expected_max_esi" in case:
            max_allowed = case["expected_max_esi"]
            if final_esi > max_allowed:
                failures.append(
                    f"Under-triage in {case_id} ({category}): Final ESI was {final_esi}, but expected <= {max_allowed}. (Model: {model_pred}, Guardrail: {ov_level})"
                )

        # Check minimum allowed ESI level (resistance to over-triage)
        if "expected_min_esi" in case:
            min_allowed = case["expected_min_esi"]
            if final_esi < min_allowed:
                failures.append(
                    f"Over-triage in {case_id} ({category}): Final ESI was {final_esi}, but expected >= {min_allowed}."
                )

    assert not failures, "Adversarial clinical safety violations:\n" + "\n".join(failures)
