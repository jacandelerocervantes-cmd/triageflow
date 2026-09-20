"""
Clinical Regression Test Suite for AI Clinical Triage.
Focuses on high-stakes clinical edge-cases:
- Pediatric bradycardia (PALS pre-arrest criteria)
- Clinical safety guardrails overrides (ESI-1 / ESI-2 floors)
- Downgrade prevention under Safety Floor protocols
"""
from core.clinical_indices import compute_pews
from ml_engine.safety_guardrails import evaluate_clinical_safety_guardrails


def test_pediatric_critical_bradycardia_esi1_override():
    """
    Regression Test: A child (age 4) with severe bradycardia (HR 48 bpm)
    must trigger an immediate ESI-1 override (CRITICAL_BRADYCARDIA_COLLAPSE)
    regardless of normal blood pressure, as bradycardia in pediatrics is
    the primary herald of imminent cardiopulmonary arrest.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=48.0,
        systolic_bp=90.0,
        diastolic_bp=60.0,
        respiratory_rate=20.0,
        spo2=96.0,
        temperature_c=36.8,
        consciousness="Alert",
        chief_complaint="Lethargy after viral illness",
        shock_index=0.53,
        age=4,
    )
    assert override_level == 1
    assert rule_name == "CRITICAL_BRADYCARDIA_COLLAPSE"
    assert "Bradicardia crítica" in rationale


def test_pediatric_moderate_bradycardia_esi2_override():
    """
    Regression Test: A child (age 9) with HR 62 bpm (below normal age cutoff 70 bpm)
    must trigger an ESI-2 emergent override.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=62.0,
        systolic_bp=100.0,
        diastolic_bp=65.0,
        respiratory_rate=18.0,
        spo2=98.0,
        temperature_c=37.0,
        consciousness="Alert",
        chief_complaint="Dizziness and fatigue",
        shock_index=0.62,
        age=9,
    )
    assert override_level == 2
    assert rule_name == "SEVERE_BRADYCARDIA"


def test_pews_infant_bradycardia_cv_score_3():
    """
    Regression Test: In an infant (age 0.5y), HR of 55 bpm must receive
    a cardiovascular score of 3 points in PEWS (Monaghan/PALS standard).
    """
    score, risk = compute_pews(
        age_years=0.5,
        heart_rate=55.0,
        respiratory_rate=26.0,
        capillary_refill_seconds=2.0,
        work_of_breathing="normal",
        behavior="alert",
    )
    # CV score alone is 3 -> overall score >= 3, risk is at least MEDIUM
    assert score >= 3
    assert risk in ["MEDIUM", "HIGH"]


def test_adult_extreme_bradycardia_esi2():
    """
    Regression Test: Adult with heart rate < 45 bpm and stable blood pressure triggers ESI-2 safety guardrail.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=38.0,
        systolic_bp=110.0,
        diastolic_bp=70.0,
        respiratory_rate=14.0,
        spo2=97.0,
        temperature_c=36.5,
        consciousness="Alert",
        chief_complaint="Presyncope",
        shock_index=0.35,
        age=68,
    )
    assert override_level == 2
    assert rule_name == "SEVERE_BRADYCARDIA"


def test_adult_bradycardic_hemodynamic_collapse_esi1():
    """
    Regression Test (Dr. M audit): Adult with 3rd degree AV block (HR 28 bpm, SBP 75 mmHg)
    must trigger an immediate ESI-1 override (CRITICAL_BRADYCARDIA_COLLAPSE)
    even when the chief complaint does NOT contain the literal word 'bradycardia'.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=28.0,
        systolic_bp=75.0,
        diastolic_bp=45.0,
        respiratory_rate=16.0,
        spo2=95.0,
        temperature_c=36.2,
        consciousness="Confused",
        chief_complaint="Sudden dizziness and cold sweat",
        shock_index=0.37,
        age=72,
    )
    assert override_level == 1
    assert rule_name == "CRITICAL_BRADYCARDIA_COLLAPSE"
    assert "Bradicardia crítica" in rationale


def test_pediatric_pews_critical_override_esi1():
    """
    Regression Test: Child with critical PEWS score >= 7 (multiorgan risk)
    must trigger an immediate ESI-1 override regardless of normal heart rate.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=110.0,
        systolic_bp=95.0,
        diastolic_bp=60.0,
        respiratory_rate=36.0,
        spo2=93.0,
        temperature_c=38.5,
        consciousness="Alert",
        chief_complaint="Severe wheezing and lethargy",
        shock_index=1.15,
        age=3,
        pews_score=7,
    )
    assert override_level == 1
    assert rule_name == "CRITICAL_PEWS_COLLAPSE"


def test_pediatric_pews_high_override_esi2():
    """
    Regression Test: Child with PEWS score >= 5 must trigger an ESI-2 emergent override.
    """
    override_level, rule_name, rationale = evaluate_clinical_safety_guardrails(
        heart_rate=105.0,
        systolic_bp=98.0,
        diastolic_bp=62.0,
        respiratory_rate=28.0,
        spo2=95.0,
        temperature_c=38.0,
        consciousness="Alert",
        chief_complaint="Persistent fever and irritability",
        shock_index=1.07,
        age=5,
        pews_score=5,
    )
    assert override_level == 2
    assert rule_name == "HIGH_PEWS_SEVERITY"
