"""Focused governance tests for the controlled Phase 3B local runner."""
import json
from pathlib import Path

import joblib
import pytest
from interpret.glassbox import ExplainableBoostingClassifier

from core.data_governance.manifest import CohortManifest, DataType
from ml_engine import phase3b_local_runner as runner
from ml_engine.training_contracts import (
    ALLOWED_ARTIFACT_FILENAMES,
    APPROVED_FEATURE_COLUMNS,
    AUTHORIZED_PHASE3_DATASET_PATH,
    ArtifactOutputContract,
    CalibrationStatus,
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    SplitStrategy,
    TrainingConfiguration,
    TrainingReadinessStatus,
)
from ml_engine.training_execution import AggregateEvaluationResult, TrainedLocalEbm


def _manifest() -> CohortManifest:
    """Load the checked-in authoritative synthetic manifest for runner tests."""
    return runner._load_authoritative_manifest()


def _split_manifest() -> DatasetSplitManifest:
    """Return non-row-level split lineage for artifact publication tests."""
    return DatasetSplitManifest(
        split_strategy=SplitStrategy.PATIENT_GROUPED,
        deterministic_seed=42,
        total_records=10,
        unique_record_ids=10,
        train_record_count=7,
        validation_record_count=1,
        holdout_test_record_count=2,
        patient_overlap_verified_absent=True,
    )


def _trained_model() -> TrainedLocalEbm:
    """Build an unfitted local EBM holder without source records or predictions."""
    manifest = _manifest()
    configuration = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH)
    return TrainedLocalEbm(
        estimator=ExplainableBoostingClassifier(),
        configuration=configuration,
        manifest_fingerprint=manifest.sha256_hash,
        split_manifest=_split_manifest(),
    )


def _evaluation() -> AggregateEvaluationResult:
    """Return a fixed aggregate-only evaluation payload."""
    manifest = _manifest()
    return AggregateEvaluationResult(
        sample_count=2,
        confusion_matrix_rows=((0, 0, 0, 0, 0),) * 5,
        raw_accuracy=0.0,
        macro_f1=0.0,
        quadratic_weighted_kappa=0.0,
        under_triage_rate=0.0,
        over_triage_rate=0.0,
        calibration_status=CalibrationStatus.NOT_PERFORMED,
        feature_attribution_available=False,
        manifest_fingerprint=manifest.sha256_hash,
        split_manifest=_split_manifest(),
    )


def test_failed_runtime_gate_aborts_before_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-synthetic manifest must stop the real runner before fit is invoked."""
    blocked_manifest = _manifest().model_copy(update={"data_type": DataType.BENCHMARK})

    def fail_if_fit_is_called(*arguments: object) -> TrainedLocalEbm:
        raise AssertionError(f"fit must not run after a failed gate: {len(arguments)} arguments received")

    monkeypatch.setattr(runner, "_load_authoritative_manifest", lambda: blocked_manifest)
    monkeypatch.setattr(runner, "train_local_ebm", fail_if_fit_is_called)

    with pytest.raises(runner.Phase3BRunnerError, match="synthetic"):
        runner.run_controlled_phase3b_training()


def test_prepared_context_has_isolated_groups_and_excludes_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reused preparation path keeps validation and holdout separate from training."""
    monkeypatch.setattr(runner, "AUTHORIZED_ARTIFACT_DIRECTORY", tmp_path / "artifacts")
    context, _ = runner._prepare_execution_context(_manifest())
    train_ids = set(context.train_partition["record_id"])
    validation_ids = set(context.validation_partition["record_id"])
    holdout_ids = set(context.holdout_partition["record_id"])

    assert not train_ids & validation_ids
    assert not train_ids & holdout_ids
    assert not validation_ids & holdout_ids
    assert set(APPROVED_FEATURE_COLUMNS).isdisjoint({"record_id", "triage_note", "esi_label"})


def test_runner_passes_only_train_to_fit_and_only_holdout_to_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The runner never passes validation or holdout frames to the fit boundary."""
    configuration = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH)
    readiness = DatasetTrainingReadiness(
        status=TrainingReadinessStatus.READY,
        dataset_path=AUTHORIZED_PHASE3_DATASET_PATH,
    )
    context = runner.ExecutionContext(
        train_partition=runner.pd.DataFrame({"partition": ["train"]}),
        validation_partition=runner.pd.DataFrame({"partition": ["validation"]}),
        holdout_partition=runner.pd.DataFrame({"partition": ["holdout"]}),
        readiness=readiness,
        split_manifest=_split_manifest(),
        configuration=configuration,
    )
    contract = ArtifactOutputContract(output_directory=str(tmp_path / "artifacts"))
    trained_model = _trained_model()
    evaluation = _evaluation()

    def bypass_gates(manifest: CohortManifest) -> None:
        del manifest

    def fake_prepare(manifest: CohortManifest) -> tuple[runner.ExecutionContext, ArtifactOutputContract]:
        del manifest
        return context, contract

    def fake_train(*arguments: object) -> TrainedLocalEbm:
        assert arguments[0] is context.train_partition
        assert all(argument is not context.validation_partition for argument in arguments)
        assert all(argument is not context.holdout_partition for argument in arguments)
        return trained_model

    def fake_evaluate(*arguments: object) -> AggregateEvaluationResult:
        assert arguments[1] is context.holdout_partition
        assert all(argument is not context.validation_partition for argument in arguments)
        return evaluation

    def skip_publish(*arguments: object) -> None:
        del arguments

    monkeypatch.setattr(runner, "_validate_runtime_gates", bypass_gates)
    monkeypatch.setattr(runner, "_prepare_execution_context", fake_prepare)
    monkeypatch.setattr(runner, "train_local_ebm", fake_train)
    monkeypatch.setattr(runner, "evaluate_holdout_aggregate", fake_evaluate)
    monkeypatch.setattr(runner, "_publish_artifacts", skip_publish)

    assert runner.run_controlled_phase3b_training() is evaluation


def test_publication_uses_only_allow_list_and_aggregate_payloads(tmp_path: Path) -> None:
    """Published files are allow-listed and contain no source rows or record predictions."""
    output_path = tmp_path / "artifacts"
    contract = ArtifactOutputContract(output_directory=str(output_path))
    model = _trained_model()
    evaluation = _evaluation()
    manifest = _manifest()

    runner._publish_artifacts(contract, model, evaluation, manifest)

    assert {path.name for path in output_path.iterdir()} == set(ALLOWED_ARTIFACT_FILENAMES)
    for path in output_path.glob("*.json"):
        content = path.read_text(encoding="utf-8")
        assert "MTE-" not in content
        assert "triage_note" not in content
        assert "predictions" not in content
        assert "raw_features" not in content
        assert manifest.sha256_hash in content
    assert manifest.sha256_hash in (output_path / "model_card.md").read_text(encoding="utf-8")
    persisted_model = joblib.load(output_path / "ebm_model.joblib")
    assert persisted_model.manifest_fingerprint == manifest.sha256_hash
    assert json.loads((output_path / "aggregate_evaluation.json").read_text(encoding="utf-8"))["sample_count"] == 2


def test_publication_failure_removes_unpublished_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A temporary model write failure leaves no output directory or published model."""
    output_path = tmp_path / "artifacts"
    contract = ArtifactOutputContract(output_directory=str(output_path))

    def fail_model_dump(*arguments: object) -> None:
        del arguments
        raise OSError("simulated write failure")

    monkeypatch.setattr(runner.joblib, "dump", fail_model_dump)

    with pytest.raises(OSError, match="simulated"):
        runner._publish_artifacts(contract, _trained_model(), _evaluation(), _manifest())

    assert not output_path.exists()
