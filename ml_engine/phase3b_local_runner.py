"""One-time controlled local Phase 3B EBM training execution.

This runner is intentionally narrow: it loads the registered synthetic manifest,
reuses the Phase 3A preparation and split functions, fits one local EBM on the
train partition, evaluates the untouched holdout once, and publishes only the
approved aggregate artifact set.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from pydantic import ValidationError

from core.data_governance.manifest import (
    CohortManifest,
    DataType,
    GroupIdentifierRole,
    PermittedUse,
    PHIAssessmentStatus,
    compute_file_sha256,
    verify_file_integrity,
)
from ml_engine.training_config import (
    ALLOWED_ARTIFACT_FILENAMES,
    APPROVED_FEATURE_COLUMNS,
    APPROVED_LABEL_COLUMN,
    AUTHORIZED_PHASE3_DATASET_PATH,
    RECORD_ID_COLUMN,
    VALID_ESI_LABEL_VALUES,
    ArtifactOutputContract,
)
from ml_engine.training_contracts import (
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    TrainingConfiguration,
)
from ml_engine.training_dataset import extract_feature_matrix, load_authorized_dataset_copy
from ml_engine.training_execution import (
    AggregateEvaluationResult,
    TrainedLocalEbm,
    evaluate_holdout_aggregate,
    train_local_ebm,
)
from ml_engine.training_pipeline import prepare_training_pipeline, validate_artifact_output_path
from ml_engine.training_splits import create_deterministic_splits

AUTHORIZED_MANIFEST_PATH = Path(
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\data\manifests\synthetic_esi_triage.phase3.json"
)
AUTHORIZED_ARTIFACT_DIRECTORY = Path(
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\artifacts\phase3b\synthetic_esi_triage_ebm_v3"
)


class Phase3BRunnerError(RuntimeError):
    """Raised when a Phase 3B runtime or publication requirement fails."""


@dataclass(frozen=True)
class ExecutionContext:
    """In-memory partition boundary; no frame is serialized to an artifact."""

    train_partition: pd.DataFrame
    validation_partition: pd.DataFrame
    holdout_partition: pd.DataFrame
    readiness: DatasetTrainingReadiness
    split_manifest: DatasetSplitManifest
    configuration: TrainingConfiguration


def _load_authoritative_manifest() -> CohortManifest:
    """Load the manifest from its fixed canonical path only."""
    manifest_path = AUTHORIZED_MANIFEST_PATH.resolve()
    if manifest_path != AUTHORIZED_MANIFEST_PATH.resolve():
        raise Phase3BRunnerError("Manifest path is not the authoritative canonical path.")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        return CohortManifest.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise Phase3BRunnerError("Authoritative manifest could not be loaded.") from exc


def _validate_runtime_gates(manifest: CohortManifest) -> None:
    """Verify all source, manifest, and artifact gates before EBM construction."""
    source_path = Path(AUTHORIZED_PHASE3_DATASET_PATH)
    if source_path.resolve() != Path(manifest.path).resolve():
        raise Phase3BRunnerError("Manifest source path does not equal the authoritative CSV path.")
    if manifest.data_type is not DataType.SYNTHETIC:
        raise Phase3BRunnerError("Manifest data type must be synthetic.")
    if PermittedUse.MODEL_TRAINING not in manifest.permitted_uses:
        raise Phase3BRunnerError("Manifest does not permit MODEL_TRAINING.")
    if manifest.phi_assessment_status is not PHIAssessmentStatus.PASSED_NO_PHI:
        raise Phase3BRunnerError("Manifest PHI assessment must be PASSED_NO_PHI.")
    if manifest.group_identifier_column != RECORD_ID_COLUMN:
        raise Phase3BRunnerError("Manifest must declare record_id as the grouping column.")
    if manifest.group_identifier_role is not GroupIdentifierRole.SYNTHETIC_SUBJECT_OR_GROUP:
        raise Phase3BRunnerError("record_id must only have the synthetic_subject_or_group role.")
    if not verify_file_integrity(source_path, manifest.sha256_hash, manifest.size_bytes):
        raise Phase3BRunnerError("Authoritative CSV SHA-256 or file size does not match the manifest.")
    if compute_file_sha256(source_path) != manifest.sha256_hash:
        raise Phase3BRunnerError("Authoritative CSV fingerprint does not match the manifest.")
    output_path = AUTHORIZED_ARTIFACT_DIRECTORY
    if "data" in output_path.resolve().parts:
        raise Phase3BRunnerError("Artifact output directory cannot be inside data/.")
    if output_path.exists() and any(output_path.iterdir()):
        raise Phase3BRunnerError("Artifact output directory already exists and is non-empty.")


def _prepare_execution_context(manifest: CohortManifest) -> Tuple[ExecutionContext, ArtifactOutputContract]:
    """Reuse Phase 3A preparation and splitting without serializing partitions."""
    result = prepare_training_pipeline(
        manifest=manifest,
        output_directory=str(AUTHORIZED_ARTIFACT_DIRECTORY),
    )
    artifact_contract = result.artifact_output_contract
    if artifact_contract is None:
        raise Phase3BRunnerError("Phase 3A preparation did not provide an artifact contract.")
    dataset = load_authorized_dataset_copy(AUTHORIZED_PHASE3_DATASET_PATH)
    train_partition, validation_partition, holdout_partition, split_manifest = create_deterministic_splits(
        dataset, result.configuration
    )
    recreated_lineage = split_manifest.model_dump(exclude={"created_at"})
    prepared_lineage = result.split_manifest.model_dump(exclude={"created_at"})
    if recreated_lineage != prepared_lineage:
        raise Phase3BRunnerError("Recreated deterministic split lineage does not match Phase 3A preparation.")
    _validate_partition_values(train_partition)
    _validate_partition_values(validation_partition)
    _validate_partition_values(holdout_partition)
    return ExecutionContext(
        train_partition=train_partition,
        validation_partition=validation_partition,
        holdout_partition=holdout_partition,
        readiness=result.readiness,
        split_manifest=result.split_manifest,
        configuration=result.configuration,
    ), artifact_contract


def _validate_partition_values(partition: pd.DataFrame) -> None:
    """Run the existing extraction contract before fitting without retaining X or y."""
    feature_matrix, labels = extract_feature_matrix(partition)
    if tuple(sorted(feature_matrix.columns)) != tuple(sorted(APPROVED_FEATURE_COLUMNS)):
        raise Phase3BRunnerError("Approved feature list is invalid.")
    if labels.name != APPROVED_LABEL_COLUMN:
        raise Phase3BRunnerError("Approved label contract is invalid.")
    if feature_matrix.isna().any().any() or labels.isna().any():
        raise Phase3BRunnerError("Feature or label values contain missing values.")
    raw_labels = pd.to_numeric(partition[APPROVED_LABEL_COLUMN], errors="coerce")
    label_values = raw_labels.to_numpy(dtype=float)
    if (
        not np.isfinite(label_values).all()
        or not np.equal(label_values, np.floor(label_values)).all()
        or not set(label_values.astype(int)).issubset(VALID_ESI_LABEL_VALUES)
    ):
        raise Phase3BRunnerError("Feature or label values contain invalid label values.")
    for column in feature_matrix.select_dtypes(include="number").columns:
        if not np.isfinite(feature_matrix[column].to_numpy(dtype=float)).all():
            raise Phase3BRunnerError("Feature values contain non-finite values.")
    for column in feature_matrix.select_dtypes(exclude="number").columns:
        if feature_matrix[column].astype(str).str.strip().eq("").any():
            raise Phase3BRunnerError("Feature values contain blank values.")


def _artifact_payloads(
    trained_model: TrainedLocalEbm,
    evaluation: AggregateEvaluationResult,
    manifest: CohortManifest,
) -> dict[str, str]:
    """Build aggregate-only JSON and Markdown payloads without source records."""
    fingerprint = manifest.sha256_hash
    configuration = trained_model.configuration.model_dump(mode="json")
    configuration["manifest_fingerprint"] = fingerprint
    split_manifest = trained_model.split_manifest.model_dump(mode="json")
    split_manifest["manifest_fingerprint"] = fingerprint
    evaluation_payload = {
        "sample_count": evaluation.sample_count,
        "confusion_matrix": evaluation.confusion_matrix_rows,
        "raw_accuracy": evaluation.raw_accuracy,
        "macro_f1": evaluation.macro_f1,
        "quadratic_weighted_kappa": evaluation.quadratic_weighted_kappa,
        "under_triage_rate": evaluation.under_triage_rate,
        "over_triage_rate": evaluation.over_triage_rate,
        "calibration_status": evaluation.calibration_status.value,
        "feature_attribution_available": evaluation.feature_attribution_available,
        "manifest_fingerprint": fingerprint,
        "split_lineage": split_manifest,
        "explicit_limitations": evaluation.explicit_limitations,
    }
    manifest_payload = {
        "manifest_reference": str(AUTHORIZED_MANIFEST_PATH),
        "manifest_name": manifest.name,
        "manifest_version": manifest.version,
        "manifest_fingerprint": fingerprint,
    }
    card = "\n".join((
        "# Phase 3B Local EBM Model Card",
        "",
        f"Manifest fingerprint: `{fingerprint}`",
        "",
        "## Limitations",
        "",
        "- Synthetic dataset only; no real-patient performance is represented.",
        "- No clinical validation or clinical safety approval has been performed.",
        "- No regulatory authorization has been granted.",
        "- This model is not production-ready.",
        "",
    ))
    return {
        "training_configuration.json": json.dumps(configuration, indent=2, sort_keys=True) + "\n",
        "manifest_fingerprint.json": json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
        "dataset_split_manifest.json": json.dumps(split_manifest, indent=2, sort_keys=True) + "\n",
        "aggregate_evaluation.json": json.dumps(evaluation_payload, indent=2, sort_keys=True) + "\n",
        "model_card.md": card,
    }


def _publish_artifacts(
    artifact_contract: ArtifactOutputContract,
    trained_model: TrainedLocalEbm,
    evaluation: AggregateEvaluationResult,
    manifest: CohortManifest,
) -> None:
    """Write temporary artifacts, then publish the complete allow-listed set."""
    output_path = Path(artifact_contract.output_directory)
    validate_artifact_output_path(str(output_path))
    output_path.mkdir(parents=True, exist_ok=False)
    temporary_paths: list[Path] = []
    published_paths: list[Path] = []
    try:
        model_temp = output_path / f".{uuid4().hex}.ebm_model.joblib.tmp"
        joblib.dump(trained_model, model_temp)
        temporary_paths.append(model_temp)
        for filename, content in _artifact_payloads(trained_model, evaluation, manifest).items():
            temporary_path = output_path / f".{uuid4().hex}.{filename}.tmp"
            temporary_path.write_text(content, encoding="utf-8", newline="\n")
            temporary_paths.append(temporary_path)
        artifact_names = {path.name.split(".", 2)[2].removesuffix(".tmp") for path in temporary_paths}
        if artifact_names != set(ALLOWED_ARTIFACT_FILENAMES):
            raise Phase3BRunnerError("Artifact publication attempted a non-allow-listed filename.")
        for temporary_path in temporary_paths:
            destination = output_path / temporary_path.name.split(".", 2)[2].removesuffix(".tmp")
            os.replace(temporary_path, destination)
            published_paths.append(destination)
    except (OSError, TypeError, ValueError, Phase3BRunnerError):
        for path in temporary_paths + published_paths:
            if path.exists():
                path.unlink()
        if output_path.exists() and not any(output_path.iterdir()):
            output_path.rmdir()
        raise


def run_controlled_phase3b_training() -> AggregateEvaluationResult:
    """Run the sole authorized local Phase 3B train-and-evaluate execution."""
    manifest = _load_authoritative_manifest()
    _validate_runtime_gates(manifest)
    context, artifact_contract = _prepare_execution_context(manifest)
    trained_model = train_local_ebm(
        context.train_partition,
        manifest,
        context.readiness,
        context.split_manifest,
        context.configuration,
        artifact_contract,
    )
    evaluation = evaluate_holdout_aggregate(trained_model, context.holdout_partition)
    _publish_artifacts(artifact_contract, trained_model, evaluation, manifest)
    return evaluation
