"""Fail-closed loader for the single approved Phase 3B local EBM artifact."""
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from json import JSONDecodeError
from numbers import Real
from pathlib import Path
from pickle import UnpicklingError
from typing import Protocol, TypedDict

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier

from ml_engine.conformal_predictor import ConformalTriagePredictor, default_conformal_predictor
from ml_engine.training_config import APPROVED_FEATURE_COLUMNS
from ml_engine.training_execution import TrainedLocalEbm

PHASE3B_ARTIFACT_DIRECTORY = Path(
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\artifacts\phase3b\synthetic_esi_triage_ebm_v3"
)
APPROVED_MANIFEST_PATH = Path(
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\data\manifests\synthetic_esi_triage.phase3.json"
)
APPROVED_MODEL_SHA256 = "568d3110b8b96ff4b3a3281b804ace6c7839bc925149b30c0b0fab769ae5da8a"
APPROVED_MANIFEST_FINGERPRINT = "ffffe30ea6fe963eda362f4fae0fb24055cbc05f53351e234c085385d565fab0"
APPROVED_ARTIFACT_DIRECTORY = Path(
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\artifacts\phase3c\synthetic_esi_triage_ebm_v3_conformal"
)
REQUIRED_ARTIFACT_NAMES = frozenset({"ebm_model.joblib", "conformal_calibration.json", "runtime_metadata.json", "integrity.json"})
FORBIDDEN_SERIALIZED_TOKENS = (b"triage_note", b"patient_id", b"encounter_id")


class LocalExplanationData(TypedDict):
    """Validated names and numeric scores for one local explanation row."""

    names: tuple[str, ...]
    scores: tuple[float | tuple[float, ...], ...]


class LocalExplanationResult(Protocol):
    """Typed local explanation result returned by the approved EBM."""

    def data(self, index: int) -> LocalExplanationData:
        """Return a single explanation payload by row index."""


class LocalEbmModel(Protocol):
    """Trusted EBM inference and local explanation contract for API orchestration."""

    @property
    def classes_(self) -> Sequence[int]:
        """Return the immutable local EBM class ordering."""
        ...

    def predict(self, values: pd.DataFrame) -> Sequence[int]:
        """Return local EBM class predictions."""

    def predict_proba(self, values: pd.DataFrame) -> Sequence[Sequence[float]]:
        """Return local EBM class probabilities."""

    def explain_local(self, values: pd.DataFrame) -> LocalExplanationResult:
        """Return local transparent factors for the supplied DataFrame."""


class _RawLocalExplanationResult(Protocol):
    """Untrusted explanation shape returned by the third-party estimator."""

    def data(self, index: int) -> object:
        """Return an unvalidated explanation payload."""


class _ValidatedLocalExplanationResult:
    """Convert malformed explanation payloads into an empty, safe factor set."""

    def __init__(self, raw_result: _RawLocalExplanationResult, class_count: int) -> None:
        self._raw_result = raw_result
        self._class_count = class_count

    def data(self, index: int) -> LocalExplanationData:
        raw_data = self._raw_result.data(index)
        if not isinstance(raw_data, Mapping):
            return {"names": (), "scores": ()}
        raw_names = raw_data.get("names")
        raw_scores = raw_data.get("scores")
        if (
            not isinstance(raw_names, Sequence)
            or isinstance(raw_names, (str, bytes))
            or not isinstance(raw_scores, (Sequence, np.ndarray))
            or isinstance(raw_scores, (str, bytes))
            or len(raw_names) != len(raw_scores)
        ):
            return {"names": (), "scores": ()}
        names: list[str] = []
        scores: list[float | tuple[float, ...]] = []
        for raw_name, raw_score in zip(raw_names, raw_scores, strict=True):
            if not isinstance(raw_name, str) or not raw_name:
                return {"names": (), "scores": ()}
            if isinstance(raw_score, (Sequence, np.ndarray)) and not isinstance(raw_score, (str, bytes)):
                if len(raw_score) != self._class_count:
                    return {"names": (), "scores": ()}
                vector: list[float] = []
                for value in raw_score:
                    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
                        return {"names": (), "scores": ()}
                    vector.append(float(value))
                scores.append(tuple(vector))
            elif isinstance(raw_score, bool) or not isinstance(raw_score, Real) or not math.isfinite(float(raw_score)):
                return {"names": (), "scores": ()}
            else:
                scores.append(float(raw_score))
            names.append(raw_name)
        return {"names": tuple(names), "scores": tuple(scores)}


class _TrustedLocalEbmAdapter:
    """Expose an EBM only through validated inference and explanation contracts."""

    def __init__(self, estimator: ExplainableBoostingClassifier) -> None:
        self._estimator = estimator

    @property
    def classes_(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self._estimator.classes_)

    def predict(self, values: pd.DataFrame) -> tuple[int, ...]:
        return tuple(int(value) for value in self._estimator.predict(values))

    def predict_proba(self, values: pd.DataFrame) -> tuple[tuple[float, ...], ...]:
        return tuple(
            tuple(float(value) for value in row)
            for row in self._estimator.predict_proba(values)
        )

    def explain_local(self, values: pd.DataFrame) -> LocalExplanationResult:
        raw_result: _RawLocalExplanationResult = self._estimator.explain_local(values)
        return _ValidatedLocalExplanationResult(raw_result, len(self.classes_))


class TrustedArtifactError(RuntimeError):
    """Raised when the fixed local artifact does not satisfy its trust contract."""


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, JSONDecodeError) as error:
        raise TrustedArtifactError("Approved artifact metadata is unavailable or malformed.") from error
    if not isinstance(payload, dict):
        raise TrustedArtifactError("Approved artifact metadata has an invalid schema.")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as artifact_file:
            for block in iter(lambda: artifact_file.read(65536), b""):
                digest.update(block)
    except OSError as error:
        raise TrustedArtifactError("Approved local model artifact is unavailable.") from error
    return digest.hexdigest()


def _verify_directory() -> None:
    try:
        approved_directory = APPROVED_ARTIFACT_DIRECTORY.resolve(strict=True)
        entries = tuple(approved_directory.iterdir())
        artifact_names = frozenset(path.name for path in entries if path.is_file())
    except OSError as error:
        raise TrustedArtifactError("Approved local artifact directory is unavailable.") from error
    if (approved_directory != APPROVED_ARTIFACT_DIRECTORY.resolve() or artifact_names != REQUIRED_ARTIFACT_NAMES
            or any(path.is_symlink() for path in entries)):
        raise TrustedArtifactError("Approved local artifact allow-list verification failed.")


def _verify_lineage() -> None:
    manifest = _read_json(APPROVED_MANIFEST_PATH)
    metadata = _read_json(APPROVED_ARTIFACT_DIRECTORY / "runtime_metadata.json")
    calibration = _read_json(APPROVED_ARTIFACT_DIRECTORY / "conformal_calibration.json")
    if manifest.get("sha256_hash") != APPROVED_MANIFEST_FINGERPRINT:
        raise TrustedArtifactError("Approved source manifest fingerprint verification failed.")
    required = ("model_sha256", "source_dataset_fingerprint", "source_manifest_fingerprint", "split_fingerprint", "split_version", "partition_role", "calibration_method", "calibration_method_version", "class_mapping", "synthetic_only_limitation")
    if any(key not in metadata for key in required):
        raise TrustedArtifactError("Phase 3C runtime lineage metadata is incomplete.")
    if metadata.get("source_dataset_fingerprint") != APPROVED_MANIFEST_FINGERPRINT or metadata.get("source_manifest_fingerprint") != APPROVED_MANIFEST_FINGERPRINT:
        raise TrustedArtifactError("Phase 3C source lineage verification failed.")
    if metadata.get("partition_role") != "validation" or calibration.get("partition_role") != "validation":
        raise TrustedArtifactError("Phase 3C calibration partition verification failed.")
    if metadata.get("calibration_method") != "split_conformal" or calibration.get("method") != "split_conformal":
        raise TrustedArtifactError("Phase 3C calibration method verification failed.")
    if metadata.get("model_sha256") != APPROVED_MODEL_SHA256:
        raise TrustedArtifactError("Phase 3C model lineage verification failed.")


def _verify_integrity() -> None:
    integrity = _read_json(APPROVED_ARTIFACT_DIRECTORY / "integrity.json")
    hashes = integrity.get("sha256")
    if not isinstance(hashes, dict) or set(hashes) != REQUIRED_ARTIFACT_NAMES - {"integrity.json"}:
        raise TrustedArtifactError("Phase 3C integrity metadata is incomplete.")
    for name, expected in hashes.items():
        if not isinstance(expected, str) or _sha256(APPROVED_ARTIFACT_DIRECTORY / name) != expected:
            raise TrustedArtifactError("Phase 3C artifact integrity verification failed.")


def _verify_serialized_boundary(model_path: Path) -> None:
    try:
        content = model_path.read_bytes()
    except OSError as error:
        raise TrustedArtifactError("Approved local model artifact is unavailable.") from error
    if any(token in content for token in FORBIDDEN_SERIALIZED_TOKENS):
        raise TrustedArtifactError("Approved artifact contains prohibited per-record content.")
    if _sha256(model_path) != APPROVED_MODEL_SHA256:
        raise TrustedArtifactError("Approved local model integrity verification failed.")


def load_approved_local_ebm() -> LocalEbmModel:
    """Verify every fixed trust gate before loading the sole approved artifact."""
    _verify_directory()
    _verify_integrity()
    _verify_lineage()
    model_path = APPROVED_ARTIFACT_DIRECTORY / "ebm_model.joblib"
    _verify_serialized_boundary(model_path)
    try:
        trained_model = joblib.load(model_path)
    except (OSError, EOFError, ImportError, ModuleNotFoundError, UnpicklingError, ValueError, TypeError) as error:
        raise TrustedArtifactError("Approved local model could not be loaded.") from error
    if not isinstance(trained_model, TrainedLocalEbm):
        raise TrustedArtifactError("Approved local model has an untrusted container type.")
    if trained_model.manifest_fingerprint != APPROVED_MANIFEST_FINGERPRINT:
        raise TrustedArtifactError("Approved local model lineage does not match the manifest.")
    model = trained_model.estimator
    if not isinstance(model, ExplainableBoostingClassifier):
        raise TrustedArtifactError("Approved local model has an untrusted type.")
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None or frozenset(str(name) for name in feature_names) != APPROVED_FEATURE_COLUMNS:
        raise TrustedArtifactError("Approved local model feature boundary verification failed.")
    return _TrustedLocalEbmAdapter(model)


def load_approved_conformal_predictor() -> ConformalTriagePredictor:
    """Load only the verified Phase 3C persisted conformal calibration."""
    _verify_directory()
    _verify_integrity()
    _verify_lineage()
    calibration = _read_json(APPROVED_ARTIFACT_DIRECTORY / "conformal_calibration.json")
    scores = calibration.get("calibration_scores")
    quantile = calibration.get("quantile")
    alpha = calibration.get("alpha")
    if (not isinstance(scores, list) or isinstance(quantile, bool) or not isinstance(quantile, (int, float))
            or isinstance(alpha, bool) or not isinstance(alpha, (int, float))):
        raise TrustedArtifactError("Phase 3C conformal calibration is malformed.")
    score_array = np.asarray(scores, dtype=float)
    predictor = ConformalTriagePredictor(alpha=float(alpha))
    try:
        predictor.load_verified_calibration(float(quantile), score_array)
    except ValueError as error:
        raise TrustedArtifactError("Phase 3C conformal calibration is invalid.") from error
    return predictor


def install_approved_conformal_predictor() -> None:
    """Install verified calibration into the existing API singleton without simulation."""
    verified = load_approved_conformal_predictor()
    default_conformal_predictor.load_verified_calibration(verified.quantile, verified.calibration_scores)
