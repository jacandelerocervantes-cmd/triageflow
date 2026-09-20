"""Controlled local Phase 3B EBM fitting and aggregate holdout evaluation.

This module intentionally exposes no row-level predictions, artifacts, free text,
or remote operations. Fitting is limited to the declared train partition; holdout
data can only enter ``evaluate_holdout_aggregate`` after fitting is complete.
"""
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

from core.data_governance.manifest import CohortManifest
from ml_engine.training_contracts import (
    APPROVED_ESTIMATOR_CLASS,
    ArtifactOutputContract,
    CalibrationStatus,
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    SplitStrategy,
    TrainingConfiguration,
    TrainingReadinessStatus,
)
from ml_engine.training_dataset import Phase3DataGovernanceError, extract_feature_matrix

ESI_CLASSES: Tuple[int, ...] = (1, 2, 3, 4, 5)
SYNTHETIC_LIMITATIONS: Tuple[str, ...] = (
    "Synthetic dataset only; no real-patient performance is represented.",
    "Aggregate evaluation is not clinical validation, clinical safety approval, or fairness approval.",
    "This result is not production-readiness evidence or regulatory authorization.",
)


class Phase3TrainingExecutionError(RuntimeError):
    """Raised when controlled local Phase 3B execution violates a governance gate."""


@dataclass(frozen=True)
class TrainedLocalEbm:
    """In-memory EBM and non-row-level lineage needed for a single evaluation."""

    estimator: ExplainableBoostingClassifier
    configuration: TrainingConfiguration
    manifest_fingerprint: str
    split_manifest: DatasetSplitManifest


@dataclass(frozen=True)
class AggregateEvaluationResult:
    """Aggregate-only holdout evaluation with no source rows or predictions."""

    sample_count: int
    confusion_matrix_rows: Tuple[Tuple[int, ...], ...]
    raw_accuracy: float
    macro_f1: float
    quadratic_weighted_kappa: float
    under_triage_rate: float
    over_triage_rate: float
    calibration_status: CalibrationStatus
    feature_attribution_available: bool
    manifest_fingerprint: str
    split_manifest: DatasetSplitManifest
    explicit_limitations: Tuple[str, ...] = SYNTHETIC_LIMITATIONS


def _require_execution_contracts(
    manifest: CohortManifest,
    readiness: DatasetTrainingReadiness,
    split_manifest: DatasetSplitManifest,
    configuration: TrainingConfiguration,
    artifact_contract: ArtifactOutputContract,
) -> None:
    """Confirm immutable Phase 3A gates before any EBM object is constructed."""
    if not isinstance(manifest, CohortManifest):
        raise Phase3TrainingExecutionError("A valid CohortManifest is required for EBM fitting.")
    if not isinstance(readiness, DatasetTrainingReadiness):
        raise Phase3TrainingExecutionError("A validated DatasetTrainingReadiness is required for EBM fitting.")
    if not isinstance(split_manifest, DatasetSplitManifest):
        raise Phase3TrainingExecutionError("A validated DatasetSplitManifest is required for EBM fitting.")
    if not isinstance(configuration, TrainingConfiguration):
        raise Phase3TrainingExecutionError("An immutable TrainingConfiguration is required for EBM fitting.")
    if not isinstance(artifact_contract, ArtifactOutputContract):
        raise Phase3TrainingExecutionError("An explicit ArtifactOutputContract is required for EBM fitting.")
    if readiness.status is not TrainingReadinessStatus.READY:
        raise Phase3TrainingExecutionError("Dataset readiness is not READY; EBM fitting is blocked.")
    readiness_flags = (
        readiness.synthetic_provenance_verified,
        readiness.training_use_authorized,
        readiness.group_identifier_verified,
        readiness.integrity_verified,
        readiness.approved_features_present,
        readiness.label_column_verified,
        readiness.forbidden_columns_absent,
    )
    if not all(readiness_flags) or readiness.blocking_reasons:
        raise Phase3TrainingExecutionError("Dataset readiness governance evidence is incomplete; EBM fitting is blocked.")
    if readiness.manifest_name != manifest.name or readiness.manifest_version != manifest.version:
        raise Phase3TrainingExecutionError("Readiness lineage does not match the supplied manifest.")
    if readiness.sha256_fingerprint != manifest.sha256_hash:
        raise Phase3TrainingExecutionError("Readiness fingerprint does not match the supplied manifest.")
    if configuration.estimator_class != APPROVED_ESTIMATOR_CLASS:
        raise Phase3TrainingExecutionError("Only ExplainableBoostingClassifier is permitted.")
    if split_manifest.split_strategy is not SplitStrategy.PATIENT_GROUPED:
        raise Phase3TrainingExecutionError("Only deterministic synthetic-grouped splitting is permitted.")
    if split_manifest.deterministic_seed != configuration.deterministic_seed:
        raise Phase3TrainingExecutionError("Split manifest seed does not match the training configuration.")
    if not split_manifest.patient_overlap_verified_absent:
        raise Phase3TrainingExecutionError("Split isolation is not verified; EBM fitting is blocked.")
    if artifact_contract.output_directory == "":
        raise Phase3TrainingExecutionError("An explicit artifact output contract is required.")


def _validate_feature_matrix(X: pd.DataFrame) -> None:
    """Reject missing, non-finite, and blank feature values without repairing them."""
    if X.isna().any().any():
        invalid_columns = tuple(sorted(str(column) for column in X.columns[X.isna().any()]))
        raise Phase3TrainingExecutionError(
            f"Feature matrix contains missing values in approved columns: {invalid_columns}."
        )
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series) and not np.isfinite(series.to_numpy(dtype=float)).all():
            raise Phase3TrainingExecutionError(f"Feature matrix contains non-finite values in column '{column}'.")
        if not pd.api.types.is_numeric_dtype(series) and series.astype(str).str.strip().eq("").any():
            raise Phase3TrainingExecutionError(f"Feature matrix contains blank values in column '{column}'.")


def train_local_ebm(
    train_partition: pd.DataFrame,
    manifest: CohortManifest,
    readiness: DatasetTrainingReadiness,
    split_manifest: DatasetSplitManifest,
    configuration: TrainingConfiguration,
    artifact_contract: ArtifactOutputContract,
) -> TrainedLocalEbm:
    """Fit one local EBM exclusively on the deterministic train partition.

    Validation and holdout frames are intentionally absent from this interface, so
    neither can be passed to fitting, calibration, or model selection.
    """
    _require_execution_contracts(manifest, readiness, split_manifest, configuration, artifact_contract)
    if len(train_partition) != split_manifest.train_record_count:
        raise Phase3TrainingExecutionError("Train partition size does not match the deterministic split manifest.")
    try:
        X_train, y_train = extract_feature_matrix(train_partition)
    except (Phase3DataGovernanceError, ValueError) as exc:
        raise Phase3TrainingExecutionError("Train partition failed feature governance validation.") from exc
    _validate_feature_matrix(X_train)
    estimator = ExplainableBoostingClassifier(
        random_state=configuration.deterministic_seed,
        max_bins=configuration.max_bins,
        interactions=configuration.interactions,
        outer_bags=configuration.outer_bags,
        inner_bags=configuration.inner_bags,
    )
    estimator.fit(X_train, y_train)
    return TrainedLocalEbm(
        estimator=estimator,
        configuration=configuration,
        manifest_fingerprint=manifest.sha256_hash,
        split_manifest=split_manifest,
    )


def evaluate_holdout_aggregate(
    trained_model: TrainedLocalEbm,
    holdout_partition: pd.DataFrame,
) -> AggregateEvaluationResult:
    """Evaluate the untouched holdout once and return only aggregate technical metrics."""
    if not isinstance(trained_model.estimator, ExplainableBoostingClassifier):
        raise Phase3TrainingExecutionError("Aggregate evaluation accepts only ExplainableBoostingClassifier.")
    if len(holdout_partition) != trained_model.split_manifest.holdout_test_record_count:
        raise Phase3TrainingExecutionError("Holdout partition size does not match the deterministic split manifest.")
    try:
        X_holdout, y_holdout = extract_feature_matrix(holdout_partition)
    except (Phase3DataGovernanceError, ValueError) as exc:
        raise Phase3TrainingExecutionError("Holdout partition failed feature governance validation.") from exc
    _validate_feature_matrix(X_holdout)
    predictions = np.asarray(trained_model.estimator.predict(X_holdout), dtype=int)
    truth = y_holdout.to_numpy(dtype=int)
    if len(predictions) != len(truth):
        raise Phase3TrainingExecutionError("EBM returned an invalid aggregate prediction length.")
    matrix = confusion_matrix(truth, predictions, labels=ESI_CLASSES)
    return AggregateEvaluationResult(
        sample_count=len(truth),
        confusion_matrix_rows=tuple(tuple(int(value) for value in row) for row in matrix),
        raw_accuracy=float(accuracy_score(truth, predictions)),
        macro_f1=float(f1_score(truth, predictions, labels=ESI_CLASSES, average="macro", zero_division=0)),
        quadratic_weighted_kappa=float(cohen_kappa_score(truth, predictions, labels=ESI_CLASSES, weights="quadratic")),
        under_triage_rate=float(np.mean(predictions > truth)),
        over_triage_rate=float(np.mean(predictions < truth)),
        calibration_status=CalibrationStatus.NOT_PERFORMED,
        feature_attribution_available=callable(getattr(trained_model.estimator, "explain_global", None)),
        manifest_fingerprint=trained_model.manifest_fingerprint,
        split_manifest=trained_model.split_manifest,
    )
