"""
Unit tests for demographic fairness audit suite.
Complies with EU AI Act Annex III and MDR SaMD Class IIb requirements.
"""
from ml_engine.fairness_audit import run_fairness_audit


def test_fairness_audit_execution():
    results = run_fairness_audit(save_report=False)
    assert "overall" in results
    assert "by_sex" in results
    assert "by_age_quartile" in results
    assert "by_life_stage" in results
    assert "disparities" in results

    # Demographic subgroups exist
    assert "F" in results["by_sex"]
    assert "M" in results["by_sex"]
    assert results["by_sex"]["F"]["n"] > 50
    assert results["by_sex"]["M"]["n"] > 50

    # Critical TPR disparity must be bounded within regulatory tolerance (< 5%)
    disparity = results["disparities"]["sex_critical_tpr_disparity"]
    assert disparity <= 0.05

    # Pediatric cohort evaluated
    assert "Pediatric (<18y)" in results["by_life_stage"]
    assert results["by_life_stage"]["Pediatric (<18y)"]["critical_under_triage_rate"] <= 0.05

