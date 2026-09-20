"""Controlled publisher for the immutable Phase 3C calibrated runtime package."""
import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np

from ml_engine.conformal_predictor import ConformalTriagePredictor
from ml_engine.phase3b_local_runner import _load_authoritative_manifest
from ml_engine.training_config import TrainingConfiguration
from ml_engine.training_dataset import extract_feature_matrix, load_authorized_dataset_copy
from ml_engine.training_execution import TrainedLocalEbm
from ml_engine.training_splits import create_deterministic_splits

PHASE3B_DIRECTORY = Path(r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant\AI CLINICAL TRIAGE\artifacts\phase3b\synthetic_esi_triage_ebm_v3")
PHASE3C_DIRECTORY = Path(r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant\AI CLINICAL TRIAGE\artifacts\phase3c\synthetic_esi_triage_ebm_v3_conformal")
ALLOWED_FILENAMES = frozenset({"ebm_model.joblib", "conformal_calibration.json", "runtime_metadata.json", "integrity.json"})


class Phase3CCalibrationError(RuntimeError):
    """Raised when Phase 3C calibration or atomic publication is unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def _validate_directory(directory: Path) -> None:
    names = frozenset(path.name for path in directory.iterdir() if path.is_file())
    if names != ALLOWED_FILENAMES or any(path.is_symlink() for path in directory.iterdir()):
        raise Phase3CCalibrationError("Phase 3C artifact allow-list validation failed.")
    integrity = json.loads((directory / "integrity.json").read_text(encoding="utf-8"))
    if not isinstance(integrity, dict):
        raise Phase3CCalibrationError("Phase 3C integrity metadata is invalid.")
    hashes = integrity.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != ALLOWED_FILENAMES - {"integrity.json"}:
        raise Phase3CCalibrationError("Phase 3C integrity metadata is incomplete.")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or _sha256(directory / name) != expected:
            raise Phase3CCalibrationError("Phase 3C artifact integrity validation failed.")


def publish_phase3c_calibrated_runtime() -> None:
    """Calibrate only the approved validation partition and publish atomically once."""
    if PHASE3C_DIRECTORY.exists():
        raise Phase3CCalibrationError("Phase 3C destination already exists; overwrite is prohibited.")
    model_path = PHASE3B_DIRECTORY / "ebm_model.joblib"
    if not model_path.is_file():
        raise Phase3CCalibrationError("Approved Phase 3B model is unavailable.")
    manifest = _load_authoritative_manifest()
    configuration_payload = json.loads((PHASE3B_DIRECTORY / "training_configuration.json").read_text(encoding="utf-8"))
    if not isinstance(configuration_payload, dict):
        raise Phase3CCalibrationError("Approved Phase 3B configuration is invalid.")
    configuration_payload.pop("manifest_fingerprint", None)
    configuration = TrainingConfiguration.model_validate(configuration_payload)
    dataset = load_authorized_dataset_copy(configuration.source_dataset_path)
    _, validation_partition, _, split_manifest = create_deterministic_splits(dataset, configuration)
    if split_manifest.validation_record_count != len(validation_partition):
        raise Phase3CCalibrationError("Approved validation partition is inconsistent.")
    validation_features, validation_labels = extract_feature_matrix(validation_partition)
    trained = joblib.load(model_path)
    if not isinstance(trained, TrainedLocalEbm):
        raise Phase3CCalibrationError("Approved Phase 3B model container is invalid.")
    predictor = ConformalTriagePredictor(alpha=0.10)
    predictor.calibrate(np.asarray(trained.estimator.predict_proba(validation_features)), validation_labels.to_numpy(dtype=int))
    if not predictor.is_calibrated:
        raise Phase3CCalibrationError("Validation calibration did not produce a calibrated predictor.")
    temporary = PHASE3C_DIRECTORY.parent / f".{PHASE3C_DIRECTORY.name}.{uuid4().hex}.tmp"
    try:
        temporary.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(model_path, temporary / "ebm_model.joblib")
        split_sha = _sha256(PHASE3B_DIRECTORY / "dataset_split_manifest.json")
        calibration = {
            "schema_version": "3c.1.0", "method": "split_conformal", "method_version": "1.0",
            "alpha": predictor.alpha, "quantile": predictor.quantile,
            "calibration_scores": [float(score) for score in predictor.calibration_scores],
            "calibration_sample_count": int(len(validation_labels)), "partition_role": "validation",
            "class_mapping": [int(value) for value in trained.estimator.classes_],
            "synthetic_only": True,
        }
        metadata = {
            "schema_version": "3c.1.0", "created_at": datetime.now(timezone.utc).isoformat(),
            "model_sha256": _sha256(model_path), "source_dataset_fingerprint": manifest.sha256_hash,
            "source_manifest_fingerprint": manifest.sha256_hash, "split_fingerprint": split_sha,
            "split_version": "phase3b.patient_grouped.seed42", "partition_role": "validation",
            "calibration_method": "split_conformal", "calibration_method_version": "1.0",
            "class_mapping": [int(value) for value in trained.estimator.classes_],
            "synthetic_only_limitation": "Synthetic-only; not clinical validation, production approval, or regulatory authorization.",
        }
        _write_json(temporary / "conformal_calibration.json", calibration)
        _write_json(temporary / "runtime_metadata.json", metadata)
        hashes = {name: _sha256(temporary / name) for name in ALLOWED_FILENAMES - {"integrity.json"}}
        _write_json(temporary / "integrity.json", {"sha256": hashes})
        _validate_directory(temporary)
        os.replace(temporary, PHASE3C_DIRECTORY)
    except (OSError, TypeError, ValueError, Phase3CCalibrationError):
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
