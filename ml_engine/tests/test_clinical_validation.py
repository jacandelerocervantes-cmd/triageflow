"""
Unit tests for Clinical Validation and Safety Audit Metrics (ENA / ACEP standards).
All code strictly in English.
"""
import numpy as np

from ml_engine.clinical_validation import compute_clinical_safety_metrics


def test_clinical_safety_perfect_agreement():
    y_true = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    y_pred = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])

    metrics = compute_clinical_safety_metrics(y_true, y_pred)
    assert metrics["critical_under_triage_rate"] == 0.0
    assert metrics["passes_under_triage_standard"] is True
    assert metrics["non_urgent_over_triage_rate"] == 0.0
    assert metrics["passes_over_triage_standard"] is True
    assert metrics["quadratic_weighted_kappa"] == 1.0
    assert metrics["clinical_safety_certified"] is True


def test_clinical_safety_under_triage_detection():
    # 4 critical cases (1, 2, 1, 2), one ESI-1 is under-triaged as ESI-3
    y_true = np.array([1, 2, 1, 2, 3, 4, 5])
    y_pred = np.array([1, 2, 3, 2, 3, 4, 5])  # Index 2: 1 predicted as 3

    metrics = compute_clinical_safety_metrics(y_true, y_pred)
    assert metrics["critical_cases_count"] == 4
    assert metrics["critical_under_triaged_count"] == 1
    assert metrics["critical_under_triage_rate"] == 0.25  # 25% > 5% threshold
    assert metrics["passes_under_triage_standard"] is False
    assert metrics["clinical_safety_certified"] is False


def test_clinical_safety_over_triage_detection():
    # 2 non-urgent cases (4, 5), one is over-triaged as ESI-2 (safe, but counts as over-triage)
    y_true = np.array([1, 2, 3, 4, 5])
    y_pred = np.array([1, 2, 3, 2, 5])  # Index 3: 4 predicted as 2

    metrics = compute_clinical_safety_metrics(y_true, y_pred)
    assert metrics["non_urgent_cases_count"] == 2
    assert metrics["non_urgent_over_triaged_count"] == 1
    assert metrics["non_urgent_over_triage_rate"] == 0.50
    assert metrics["passes_over_triage_standard"] is False

