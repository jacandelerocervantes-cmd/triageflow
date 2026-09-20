"""Unit and integration test for FedMML external cross-dataset validation."""

import os

from ml_engine.external_validation import (
    METRICS_JSON_PATH,
    REPORT_MD_PATH,
    run_external_validation,
)


def test_external_cross_dataset_validation_metrics():
    results = run_external_validation()

    assert results["sample_size"] == 300
    assert results["hospital_sites_count"] == 5
    assert results["quadratic_weighted_kappa"] >= 0.750  # Substantial clinical agreement
    assert results["guardrail_under_triage_rate"] < 0.05  # ENA/ACEP mandate (< 5.0%)
    assert results["raw_accuracy"] >= 0.70
    assert results["conformal_empirical_coverage"] >= 0.80

    assert os.path.exists(REPORT_MD_PATH)
    assert os.path.getsize(REPORT_MD_PATH) > 500

    assert os.path.exists(METRICS_JSON_PATH)
    assert os.path.getsize(METRICS_JSON_PATH) > 100

