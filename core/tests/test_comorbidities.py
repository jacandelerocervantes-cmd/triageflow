"""
Unit tests for Comorbidity Risk Compounding Engine (NICE CG176, GOLD 2024, Surviving Sepsis 2021).
All code strictly in English.
"""
from core.comorbidities import (
    evaluate_anticoagulation_trauma_risk,
    evaluate_cardiopulmonary_reserve_risk,
    evaluate_neutropenic_fever_risk,
    evaluate_patient_comorbidities,
)


def test_anticoagulation_head_trauma_rule():
    # Negative case: has anticoagulation but no head trauma
    rule_neg = evaluate_anticoagulation_trauma_risk(has_anticoagulation=True, has_head_trauma=False)
    assert rule_neg is None

    # Positive case: has anticoagulation AND head trauma (even with GCS 15)
    rule_pos = evaluate_anticoagulation_trauma_risk(
        has_anticoagulation=True,
        has_head_trauma=True,
        gcs=15,
        age=72,
    )
    assert rule_pos is not None
    assert rule_pos.rule_id == "RULE-DOAC-TBI"
    assert rule_pos.forced_esi_ceiling == 2
    assert "NICE CG176" in rule_pos.guideline_reference
    assert "intracranial hemorrhage" in rule_pos.clinical_rationale.lower()


def test_copd_chf_reserve_and_rox_calibration():
    # Negative case: healthy baseline
    rule_healthy = evaluate_cardiopulmonary_reserve_risk(
        has_copd=False,
        has_chf=False,
        respiratory_rate=16.0,
        spo2=98.0,
    )
    assert rule_healthy is None

    # Positive case: COPD with mild tachypnea
    rule_copd = evaluate_cardiopulmonary_reserve_risk(
        has_copd=True,
        has_chf=False,
        respiratory_rate=22.0,
        spo2=92.0,
    )
    assert rule_copd is not None
    assert rule_copd.rule_id == "RULE-CARDIOPULM-RESERVE"
    assert rule_copd.rox_cutoff_modifier > 0.0
    assert rule_copd.use_news2_hypercapnic_scale is True
    assert "GOLD Report 2024" in rule_copd.guideline_reference


def test_neutropenic_fever_rule():
    # Negative case: immunosuppressed but afebrile
    rule_afebrile = evaluate_neutropenic_fever_risk(
        is_immunosuppressed=True,
        temperature_c=36.8,
    )
    assert rule_afebrile is None

    # Positive case: immunosuppressed with fever >= 38.0 C
    rule_febrile = evaluate_neutropenic_fever_risk(
        is_immunosuppressed=True,
        temperature_c=38.6,
        qsofa_score=1,
    )
    assert rule_febrile is not None
    assert rule_febrile.rule_id == "RULE-FEBRILE-NEUTROPENIA"
    assert rule_febrile.forced_esi_ceiling == 2
    assert "Surviving Sepsis" in rule_febrile.guideline_reference


def test_composite_comorbidity_evaluation():
    # Patient with DOAC and Head Trauma + COPD
    result = evaluate_patient_comorbidities(
        has_anticoagulation=True,
        has_head_trauma=True,
        has_copd=True,
        temperature_c=36.7,
        respiratory_rate=22.0,
        spo2=92.0,
    )
    assert result.has_active_triggers is True
    assert len(result.triggered_rules) == 2
    assert result.effective_esi_ceiling == 2
    assert result.effective_rox_cutoff == 4.88
    assert result.use_news2_hypercapnic_scale is True

