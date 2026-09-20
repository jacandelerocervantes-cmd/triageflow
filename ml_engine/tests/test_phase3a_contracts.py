"""Tests for immutable Phase 3A configuration and result contracts."""
import pytest
from pydantic import ValidationError

from ml_engine.training_contracts import (
    AUTHORIZED_PHASE3_DATASET_PATH,
    ArtifactOutputContract,
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    SplitStrategy,
    TrainingConfiguration,
    TrainingReadinessStatus,
    TrainingResult,
)
from ml_engine.training_pipeline import Phase3PipelineError, validate_artifact_output_path


def _split_manifest():
    return DatasetSplitManifest(
        split_strategy=SplitStrategy.PATIENT_GROUPED, deterministic_seed=42, total_records=10,
        unique_record_ids=10, train_record_count=7, validation_record_count=1, holdout_test_record_count=2,
    )


def test_configuration_rejects_unapproved_source_and_estimator():
    with pytest.raises(ValidationError):
        TrainingConfiguration(source_dataset_path="C:/unapproved.csv")
    with pytest.raises(ValidationError, match="ExplainableBoostingClassifier"):
        TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH, estimator_class="RandomForest")


def test_artifacts_cannot_be_written_under_data_or_without_contract(tmp_path):
    with pytest.raises(ValidationError):
        ArtifactOutputContract(output_directory=str(tmp_path / "data" / "models"))
    with pytest.raises(ValidationError, match="artifact_written"):
        TrainingResult(
            configuration=TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH),
            readiness=DatasetTrainingReadiness(status=TrainingReadinessStatus.READY, dataset_path="source"),
            split_manifest=_split_manifest(), artifact_written=True,
        )


def test_nonempty_output_needs_explicit_overwrite_permission(tmp_path):
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "model.bin").write_bytes(b"old")
    with pytest.raises(Phase3PipelineError, match="non-empty"):
        validate_artifact_output_path(str(output))
