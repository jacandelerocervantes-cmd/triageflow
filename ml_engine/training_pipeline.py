"""
Phase 3A pipeline orchestrator.

Assembles governance gates, dataset loading, splitting, and training preparation
into a single fail-closed pipeline entry point.

Does NOT perform training during this phase. Codex executes training in a
separate controlled step after validation of this pipeline.
No artifacts are written during Phase 3A preparation.
"""
from pathlib import Path
from typing import Mapping, Optional

from pydantic import ValidationError

from core.data_governance.manifest import CohortManifest
from ml_engine.training_contracts import (
    AUTHORIZED_PHASE3_DATASET_PATH,
    RECORD_ID_COLUMN,
    ArtifactOutputContract,
    DatasetTrainingReadiness,
    TrainingConfiguration,
    TrainingReadinessStatus,
    TrainingResult,
)
from ml_engine.training_dataset import (
    Phase3DataGovernanceError,
    extract_feature_matrix,
    load_authorized_dataset_copy,
    verify_dataset_readiness,
)
from ml_engine.training_splits import SplitGovernanceError, create_deterministic_splits


class Phase3PipelineError(RuntimeError):
    """Raised when the Phase 3A pipeline cannot proceed due to governance or data errors."""


def prepare_training_pipeline(
    manifest: Optional[CohortManifest] = None,
    output_directory: Optional[str] = None,
    allow_overwrite: bool = False,
    config_overrides: Optional[Mapping[str, object]] = None,
) -> TrainingResult:
    """
    Execute Phase 3A training pipeline preparation.

    Steps performed:
    1. Build TrainingConfiguration (validated, frozen).
    2. Verify dataset readiness (all governance gates).
    3. Load authorized dataset into an isolated copy.
    4. Create deterministic train / validation / holdout splits.
    5. Extract feature matrix and label vector (dry-run only — no training yet).
    6. Assemble and return immutable TrainingResult.

    No model artifacts are written during this call.
    Training is intentionally deferred to the Codex execution step.

    Args:
        manifest: A pre-registered CohortManifest for the authorized dataset.
                  Supplying None causes an immediate BLOCKED readiness result.
        output_directory: Optional future artifact output path. Validated but
                          not written to during Phase 3A.
        allow_overwrite: Whether to allow overwriting an existing artifact.
                         Default False (fail-closed).
        config_overrides: Optional dict of TrainingConfiguration fields to override.
                          Only non-critical fields are accepted; source path and
                          estimator class cannot be changed.

    Returns:
        TrainingResult with full governance and split lineage.

    Raises:
        Phase3PipelineError: if the readiness gate is BLOCKED and training
                             cannot proceed.
    """
    # Build configuration
    base_config_values: dict[str, object] = {
        "source_dataset_path": AUTHORIZED_PHASE3_DATASET_PATH,
    }
    if config_overrides:
        # Prevent overriding the source path or estimator class
        forbidden_overrides = {"source_dataset_path", "estimator_class", "record_id_column"}
        illegal = set(config_overrides.keys()) & forbidden_overrides
        if illegal:
            raise Phase3PipelineError(
                f"Config fields {sorted(illegal)} cannot be overridden. "
                f"The source dataset path and estimator class are fixed by governance."
            )
        base_config_values.update(config_overrides)

    try:
        config = TrainingConfiguration.model_validate(base_config_values)
    except ValidationError as exc:
        raise Phase3PipelineError(
            f"TrainingConfiguration construction failed: {exc}"
        ) from exc

    # Validate artifact output contract (if requested) — no writes yet
    artifact_contract: Optional[ArtifactOutputContract] = None
    if output_directory is not None:
        try:
            artifact_contract = ArtifactOutputContract(
                output_directory=output_directory,
                allow_overwrite=allow_overwrite,
            )
        except ValidationError as exc:
            raise Phase3PipelineError(
                f"ArtifactOutputContract rejected: {exc}"
            ) from exc

    # Dataset readiness gates
    readiness: DatasetTrainingReadiness = verify_dataset_readiness(
        dataset_path=AUTHORIZED_PHASE3_DATASET_PATH,
        manifest=manifest,
    )

    if readiness.status == TrainingReadinessStatus.BLOCKED:
        # Return a TrainingResult that captures the blocked state
        # Raise to ensure callers cannot continue silently
        blocked_msg = (
            f"Phase 3A training pipeline is BLOCKED by {len(readiness.blocking_reasons)} "
            f"governance gate(s):\n"
            + "\n".join(f"  - {r}" for r in readiness.blocking_reasons)
        )
        raise Phase3PipelineError(blocked_msg)

    # Load isolated dataset copy
    try:
        df = load_authorized_dataset_copy(AUTHORIZED_PHASE3_DATASET_PATH)
    except (Phase3DataGovernanceError, ValueError) as exc:
        raise Phase3PipelineError(
            f"Authorized dataset loading failed: {exc}"
        ) from exc

    # Verify record_id presence (required for split grouping)
    if RECORD_ID_COLUMN not in df.columns:
        raise Phase3PipelineError(
            f"Record identifier column '{RECORD_ID_COLUMN}' is absent after loading. "
            f"Patient-grouped splitting cannot proceed."
        )

    # Deterministic splits
    try:
        train_df, val_df, holdout_df, split_manifest = create_deterministic_splits(
            df=df,
            config=config,
        )
    except (SplitGovernanceError, ValueError) as exc:
        raise Phase3PipelineError(
            f"Deterministic split creation failed: {exc}"
        ) from exc

    # Dry-run feature matrix extraction (validates feature + label contracts)
    try:
        extract_feature_matrix(train_df)
        extract_feature_matrix(val_df)
        # The holdout dataframe is deliberately not read here. Its first use is
        # restricted to the explicit aggregate evaluation entry point.
    except (Phase3DataGovernanceError, ValueError) as exc:
        raise Phase3PipelineError(
            f"Feature matrix extraction failed: {exc}"
        ) from exc

    # Assemble result — no artifacts written, no model trained
    result = TrainingResult(
        configuration=config,
        readiness=readiness,
        split_manifest=split_manifest,
        validation_metrics=None,  # Populated after actual training
        artifact_output_contract=artifact_contract,
        artifact_written=False,
    )

    return result


def validate_artifact_output_path(output_directory: str, allow_overwrite: bool = False) -> ArtifactOutputContract:
    """
    Validate an artifact output directory without writing anything.

    Raises:
        Phase3PipelineError: if the path is inside data/, at the source CSV,
            or (when allow_overwrite is False) already contains artifacts.
    """
    try:
        contract = ArtifactOutputContract(
            output_directory=output_directory,
            allow_overwrite=allow_overwrite,
        )
    except Exception as exc:
        raise Phase3PipelineError(
            f"Artifact output path rejected: {exc}"
        ) from exc

    if not allow_overwrite:
        output_path = Path(output_directory)
        if output_path.exists() and any(output_path.iterdir()):
            raise Phase3PipelineError(
                f"Output directory '{output_directory}' already exists and is non-empty. "
                f"Set allow_overwrite=True to permit overwriting (not recommended)."
            )

    return contract
