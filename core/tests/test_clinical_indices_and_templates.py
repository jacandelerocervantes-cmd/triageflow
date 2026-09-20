"""
Tests for clinical indices (NEWS2, PEWS, qSOFA, MSI, ROX) and safety templates.
All variables strictly in English.
"""
import pytest

from core.clinical_indices import (
    compute_age_shock_index,
    compute_modified_shock_index,
    compute_news2,
    compute_pews,
    compute_qsofa,
    compute_rox_index,
)
from core.safety_templates import (
    render_clinical_rationale,
    render_patient_communication,
    verify_text_numeric_integrity,
)


def test_news2_critical_adult():
    # Adult with severe hypotension, tachycardia, altered mental status, tachypnea
    score, risk = compute_news2(
        respiratory_rate=28,
        spo2=89,
        on_supplemental_oxygen=True,
        systolic_bp=85,
        heart_rate=135,
        consciousness="Confused",
        temperature_c=38.5,
    )
    # 3 (RR) + 3 (SpO2) + 2 (O2) + 3 (SBP) + 3 (HR) + 3 (AVPU) + 1 (Temp) = 18
    assert score >= 7
    assert risk == "HIGH"


def test_pews_pediatric_assessment():
    # Infant with severe retractions and lethargy
    score, risk = compute_pews(
        age_years=0.8,
        heart_rate=175,
        respiratory_rate=45,
        capillary_refill_seconds=4.0,
        work_of_breathing="severe retractions and grunting",
        behavior="lethargic",
    )
    assert score >= 5
    assert risk == "HIGH"


def test_pews_pediatric_bradycardia_regression():
    """
    Clinical Regression Test: Pediatric bradycardia is an ominous pre-arrest presentation.
    Under Monaghan / PALS guidelines, severe bradycardia in an infant (HR < 80 bpm)
    must trigger an immediate cardiovascular score of 3 and elevated clinical risk.
    """
    score, risk = compute_pews(
        age_years=0.5,
        heart_rate=58,  # Critical bradycardia in a 6-month-old infant
        respiratory_rate=22,
        capillary_refill_seconds=2.0,
        work_of_breathing="normal",
        behavior="alert",
    )
    assert score >= 3
    assert risk in ["MEDIUM", "HIGH"]


def test_modified_shock_index():
    # HR = 120, SBP = 90, DBP = 60 => MAP = (120+90)/3 = 70 => MSI = 120 / 70 = 1.71 (> 1.3)
    msi = compute_modified_shock_index(heart_rate=120, systolic_bp=90, diastolic_bp=60)
    assert msi > 1.3


def test_age_shock_index():
    # Age 75, HR 105, SBP 110 => SI = 105/110 = 0.954 => Age-SI = 75 * 0.954 = 71.55 (> 50)
    age_si = compute_age_shock_index(age_years=75, heart_rate=105, systolic_bp=110)
    assert age_si > 50.0


def test_rox_index_respiratory_failure_risk():
    # SpO2 = 80%, FiO2 = 1.00 (100% high-flow O2), RR = 35 => ROX = (80 / 1.00) / 35 = 2.29
    rox, status = compute_rox_index(spo2=80, fio2_fraction=1.00, respiratory_rate=35, hours_on_therapy=0)
    assert rox == pytest.approx(2.29, abs=0.01)
    assert rox < 3.85
    assert status == "RESPIRATORY_FAILURE_RISK"


def test_rox_index_acceptable_ventilation():
    # SpO2 = 96%, FiO2 = 0.21 (ambient air), RR = 18 => ROX = (96 / 0.21) / 18 = 25.4
    rox, status = compute_rox_index(spo2=96, fio2_fraction=0.21, respiratory_rate=18, hours_on_therapy=0)
    assert rox > 3.85
    assert status == "ACCEPTABLE_VENTILATION"


def test_qsofa_sepsis_screen():
    score, is_high_risk = compute_qsofa(respiratory_rate=24, systolic_bp=95, consciousness="Drowsy")
    assert score == 3
    assert is_high_risk is True


def test_safety_templates_multilingual_slot_filling():
    rationale_de = render_clinical_rationale(
        esi_level=2,
        key_drivers=["SpO2 89%", "NEWS2 Score 8"],
        vital_summary="HF 120 bpm, RR 26 rpm",
        language="de"
    )
    assert "HOHE DRINGLICHKEIT (ESI-2)" in rationale_de
    assert "SpO2 89%" in rationale_de

    patient_text_es = render_patient_communication(esi_level=2, language="es")
    assert "Su atención tiene alta prioridad" in patient_text_es


def test_numeric_integrity_guardrail():
    # Source numbers: 89, 120, 26
    valid_text = "Patient presenting with SpO2 of 89 and HR of 120. ESI level 2 assigned."
    assert verify_text_numeric_integrity(valid_text, [89.0, 120.0, 26.0]) is True

    # Hallucinated number (e.g. fabricated dose 450 mg)
    fabricated_text = "Administer 450 mg of dopamine immediately."
    assert verify_text_numeric_integrity(fabricated_text, [89.0, 120.0, 26.0]) is False

