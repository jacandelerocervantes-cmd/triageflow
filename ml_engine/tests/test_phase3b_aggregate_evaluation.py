"""Phase 3B aggregate-only holdout evaluation and artifact-boundary tests."""
from pathlib import Path

import numpy as np
import pytest
from interpret.glassbox import ExplainableBoostingClassifier

from ml_engine.tests.conftest import make_prepared_dataframe
from ml_engine.tests.test_phase3b_training import _contracts
from ml_engine.training_contracts import DatasetSplitManifest, SplitStrategy
from ml_engine.training_execution import (
    AggregateEvaluationResult,
    Phase3TrainingExecutionError,
    TrainedLocalEbm,
    evaluate_holdout_aggregate,
)
from ml_engine.training_pipeline import Phase3PipelineError, validate_artifact_output_path


class _AggregateOnlyEbm(ExplainableBoostingClassifier):
    """Minimal local EBM-shaped test double; it exposes no row-level output API."""

    def predict(self, frame):
        return np.ones(len(frame), dtype=int)

    def explain_global(self):
        return object()


def _trained_holdout_model(tmp_path: Path) -> TrainedLocalEbm:
    manifest, _, _, configuration, _ = _contracts(tmp_path)
    split = DatasetSplitManifest(
        split_strategy=SplitStrategy.PATIENT_GROUPED, deterministic_seed=42, total_records=10,
        unique_record_ids=10, train_record_count=8, validation_record_count=0, holdout_test_record_count=2,
        patient_overlap_verified_absent=True,
    )
    return TrainedLocalEbm(_AggregateOnlyEbm(), configuration, manifest.sha256_hash, split)


def test_holdout_evaluation_returns_aggregate_metrics_and_synthetic_limitations(tmp_path: Path):
    result = evaluate_holdout_aggregate(_trained_holdout_model(tmp_path), make_prepared_dataframe(2))
    assert isinstance(result, AggregateEvaluationResult)
    assert result.sample_count == 2
    assert len(result.confusion_matrix_rows) == 5
    assert result.feature_attribution_available is True
    assert result.explicit_limitations
    assert not {"rows", "record_id", "predictions", "triage_note"} & set(result.__dict__)


def test_holdout_lineage_and_partition_size_are_enforced(tmp_path: Path):
    with pytest.raises(Phase3TrainingExecutionError, match="size"):
        evaluate_holdout_aggregate(_trained_holdout_model(tmp_path), make_prepared_dataframe(3))


def test_artifact_paths_inside_data_and_nonempty_overwrite_attempts_are_rejected(tmp_path: Path):
    with pytest.raises(Phase3PipelineError):
        validate_artifact_output_path(str(tmp_path / "data" / "artifacts"))
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "previous.bin").write_bytes(b"x")
    with pytest.raises(Phase3PipelineError, match="non-empty"):
        validate_artifact_output_path(str(output))
