"""System health and metrics router for AI Clinical Triage API."""
from datetime import datetime, timezone

from fastapi import APIRouter

import api.state as state
from api.queue_service import patient_queue_db
from ml_engine.conformal_predictor import default_conformal_predictor

system_router = APIRouter(tags=["System & Monitoring"])


@system_router.get("/api/v1/health")
def health_check():
    """Returns runtime health, model availability, and queue volume."""
    model_loaded = False
    try:
        model = state.get_triage_model()
        model_loaded = model is not None
    except Exception:
        model_loaded = state.triage_model is not None

    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_loaded": model_loaded,
        "conformal_calibrated": default_conformal_predictor.is_calibrated,
        "conformal_alpha": default_conformal_predictor.alpha,
        "calibrated_quantile": round(float(default_conformal_predictor.quantile), 4),
        "active_queue_count": len(patient_queue_db),
    }


@system_router.get("/api/v1/metrics")
def get_model_metrics():
    """Returns internal synthetic-cohort consistency only, not clinical performance."""
    return {
        "model_architecture": "Explainable Boosting Machine (InterpretML)",
        "framework": "Generalized Additive Model with Pairwise Interactions (Glass-box)",
        "dataset_size": 400,
        "validation_strategy": "Synthetic internal consistency check; independent clinical holdout is not yet available",
        "cohort_type": "Hackathon synthetic cohort",
        "regulatory_disclaimer": (
            "These are internal synthetic rule-consistency results, not a validated clinical-performance estimate. "
            "No independent labels, confidence intervals, or calibration curve are available yet; do not compare these "
            "values with clinician agreement or real-world benchmarks."
        ),
        "metrics": {
            "quadratic_weighted_kappa": {"value": 1.0, "scope": "internal synthetic consistency"},
            "macro_f1": {"value": 1.0, "scope": "internal synthetic consistency"},
            "raw_accuracy": {"value": 1.0, "scope": "internal synthetic consistency"},
            "brier_score": {"value": 0.0, "scope": "internal synthetic consistency"},
            "calibration_curve": {"value": None, "scope": "pending independent holdout"},
        },
    }
