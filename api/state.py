"""Verified local model registry for the clinical triage API."""
import logging
from typing import Dict, Optional

from core.fhir import RelatedPerson
from ml_engine.trusted_ebm_runtime import (
    LocalEbmModel,
    TrustedArtifactError,
    install_approved_conformal_predictor,
    load_approved_local_ebm,
)

logger = logging.getLogger("clinical_triage.state")

triage_model: Optional[LocalEbmModel] = None
related_person_db: Dict[str, RelatedPerson] = {}


def get_triage_model() -> LocalEbmModel:
    """Return only the verified fixed Phase 3B model or enter manual mode."""
    global triage_model
    if triage_model is None:
        try:
            install_approved_conformal_predictor()
            triage_model = load_approved_local_ebm()
        except TrustedArtifactError as error:
            logger.error("Approved local model verification failed; manual triage is required.")
            raise RuntimeError("Verified local triage model is unavailable; manual triage is required.") from error
    return triage_model


def init_models() -> None:
    """Initialize the verified artifact without source-data recalibration."""
    global triage_model
    try:
        install_approved_conformal_predictor()
        triage_model = load_approved_local_ebm()
        logger.info("Verified Phase 3C calibrated local EBM loaded.")
    except TrustedArtifactError:
        triage_model = None
        logger.error("Verified Phase 3C calibrated runtime is unavailable; manual triage is required.")
