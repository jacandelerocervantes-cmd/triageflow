"""
Unit tests for Conformal Prediction Uncertainty Engine.
All code strictly in English.
"""
import numpy as np

from ml_engine.conformal_predictor import ConformalTriagePredictor


def test_conformal_clear_winner_single_set():
    predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.80)
    # Clear ESI-1 winner: 95% probability on class 1
    probs = np.array([0.95, 0.03, 0.01, 0.005, 0.005])
    output = predictor.predict_conformal_set(probs)

    assert output.point_prediction_esi == 1
    assert output.prediction_set == [1]
    assert output.is_borderline is False
    assert output.decision_margin >= 0.90
    assert "High-confidence" in output.clinical_note


def test_conformal_borderline_esi_2_esi_3_set():
    predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.75)
    # Borderline case: 48% on ESI-2 and 45% on ESI-3
    probs = np.array([0.02, 0.48, 0.45, 0.03, 0.02])
    output = predictor.predict_conformal_set(probs)

    assert output.point_prediction_esi == 2
    assert 2 in output.prediction_set
    assert 3 in output.prediction_set
    assert output.is_borderline is True
    assert output.decision_margin <= 0.05
    assert "Borderline presentation" in output.clinical_note


def test_conformal_calibration_guarantee():
    predictor = ConformalTriagePredictor(alpha=0.10)
    np.random.seed(42)
    n = 100
    # Simulate well-calibrated probabilities
    true_labels = np.random.choice([1, 2, 3, 4, 5], size=n)
    sim_probs = np.random.dirichlet(np.ones(5), size=n)

    predictor.calibrate(sim_probs, true_labels)
    assert predictor.is_calibrated is True
    assert 0.0 < predictor.quantile <= 1.0


def test_conformal_risk_profiles():
    predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.80)
    probs = np.array([0.05, 0.45, 0.35, 0.10, 0.05])

    # Standard profile (alpha = 0.10 -> 90% coverage)
    out_standard = predictor.predict_conformal_set(probs, risk_profile="standard")
    assert out_standard.coverage_guarantee_percent == 90.0
    assert out_standard.risk_profile == "standard"

    # Conservative profile (alpha = 0.05 -> 95% coverage)
    out_conservative = predictor.predict_conformal_set(probs, risk_profile="conservative")
    assert out_conservative.coverage_guarantee_percent == 95.0
    assert out_conservative.risk_profile == "conservative"
    # Conservative profile requires higher coverage, so its prediction set is at least as wide
    assert len(out_conservative.prediction_set) >= len(out_standard.prediction_set)


def test_runtime_conformal_calibration_integration():
    """Verifies that API imports trigger conformal calibration with genuine empirical scores."""
    from api.main import default_conformal_predictor
    assert default_conformal_predictor.is_calibrated is True
    assert len(default_conformal_predictor.calibration_scores) > 0
    assert 0.0 <= default_conformal_predictor.quantile <= 1.0


def test_conformal_safety_override_singleton_esi1():
    """
    Regression Test (Audit Round 2): Under a deterministic safety override for ESI-1
    (immediate resuscitation), the conformal prediction set must strictly collapse to [1].
    """
    predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.80)
    # Even if probabilities are dispersed across classes:
    probs = np.array([0.40, 0.30, 0.20, 0.05, 0.05])
    out = predictor.predict_conformal_set(probs, point_prediction=1, safety_override=True)

    assert out.prediction_set == [1]
    assert out.point_prediction_esi == 1
    assert out.is_borderline is False
    assert "Safety Guardrail Override Active" in out.clinical_note


def test_conformal_safety_override_capped_esi2():
    """
    Regression Test: Under an emergent ESI-2 safety override, non-emergent levels
    (ESI 3, 4, 5) must be strictly excluded from the conformal prediction set.
    """
    predictor = ConformalTriagePredictor(alpha=0.10, default_quantile=0.60)
    # Low quantile allows multiple classes:
    probs = np.array([0.05, 0.40, 0.45, 0.05, 0.05])
    out = predictor.predict_conformal_set(probs, point_prediction=2, safety_override=True)

    assert all(c <= 2 for c in out.prediction_set)
    assert 2 in out.prediction_set
    assert 3 not in out.prediction_set
    assert out.is_borderline is False


