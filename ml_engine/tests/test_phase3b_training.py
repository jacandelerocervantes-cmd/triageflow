"""Phase 3B controlled local EBM training boundary tests."""
from pathlib import Path

import numpy as np
import pytest

from core.data_governance.manifest import (
    CohortManifest,
    DataType,
    GroupIdentifierRole,
    PermittedUse,
    PHIAssessmentStatus,
    PromotionZone,
)
from ml_engine.tests.conftest import make_prepared_dataframe
from ml_engine.training_contracts import (
    AUTHORIZED_PHASE3_DATASET_PATH,
    ArtifactOutputContract,
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    SplitStrategy,
    TrainingConfiguration,
    TrainingReadinessStatus,
)
from ml_engine.training_execution import Phase3TrainingExecutionError, train_local_ebm


def _contracts(tmp_path: Path):
    configuration = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH)
    manifest = CohortManifest(
        name="synthetic_esi_triage_hackathon", version="3.0.0", path=AUTHORIZED_PHASE3_DATASET_PATH,
        sha256_hash="a" * 64, size_bytes=1, file_format="csv", license="test", provenance="synthetic",
        data_type=DataType.SYNTHETIC, phi_assessment_status=PHIAssessmentStatus.PASSED_NO_PHI,
        permitted_uses=[PermittedUse.MODEL_TRAINING], responsible_steward="test",
        promotion_zone=PromotionZone.TRAINING, group_identifier_column="record_id",
        group_identifier_role=GroupIdentifierRole.SYNTHETIC_SUBJECT_OR_GROUP,
    )
    readiness = DatasetTrainingReadiness(
        status=TrainingReadinessStatus.READY, dataset_path=AUTHORIZED_PHASE3_DATASET_PATH,
        sha256_fingerprint=manifest.sha256_hash, manifest_name=manifest.name, manifest_version=manifest.version,
        synthetic_provenance_verified=True, training_use_authorized=True, group_identifier_verified=True,
        integrity_verified=True, approved_features_present=True, label_column_verified=True,
        forbidden_columns_absent=True,
    )
    split = DatasetSplitManifest(
        split_strategy=SplitStrategy.PATIENT_GROUPED, deterministic_seed=42, total_records=10,
        unique_record_ids=10, train_record_count=10, validation_record_count=0, holdout_test_record_count=0,
        patient_overlap_verified_absent=True,
    )
    return manifest, readiness, split, configuration, ArtifactOutputContract(output_directory=str(tmp_path / "artifacts"))


def test_training_rejects_blocked_readiness_before_fit(tmp_path: Path):
    manifest, readiness, split, configuration, artifacts = _contracts(tmp_path)
    blocked = readiness.model_copy(update={"status": TrainingReadinessStatus.BLOCKED})
    with pytest.raises(Phase3TrainingExecutionError, match="not READY"):
        train_local_ebm(make_prepared_dataframe(10), manifest, blocked, split, configuration, artifacts)


def test_training_rejects_non_isolated_or_mismatched_splits_before_fit(tmp_path: Path):
    manifest, readiness, split, configuration, artifacts = _contracts(tmp_path)
    unsafe_split = split.model_copy(update={"patient_overlap_verified_absent": False})
    with pytest.raises(Phase3TrainingExecutionError, match="isolation"):
        train_local_ebm(make_prepared_dataframe(10), manifest, readiness, unsafe_split, configuration, artifacts)


def test_training_rejects_missing_feature_values_without_imputation(tmp_path: Path):
    manifest, readiness, split, configuration, artifacts = _contracts(tmp_path)
    frame = make_prepared_dataframe(10)
    frame.loc[0, "heart_rate"] = np.nan
    with pytest.raises(Phase3TrainingExecutionError, match="missing values"):
        train_local_ebm(frame, manifest, readiness, split, configuration, artifacts)


def test_training_interface_cannot_accept_validation_or_holdout_partition():
    assert "holdout_partition" not in train_local_ebm.__annotations__
    assert "validation_partition" not in train_local_ebm.__annotations__


def test_configuration_accepts_only_the_approved_ebm_estimator():
    with pytest.raises(ValueError, match="ExplainableBoostingClassifier"):
        TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH, estimator_class="RandomForest")


def test_configuration_rejects_substitute_labels_and_features():
    with pytest.raises(ValueError, match="label column"):
        TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH, label_column="outcome")
    with pytest.raises(ValueError, match="feature columns"):
        TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH, approved_feature_columns=("triage_note",))
