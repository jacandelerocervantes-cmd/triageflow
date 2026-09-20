"""Tests for deterministic synthetic-group split isolation."""
import pytest
from pydantic import ValidationError

from ml_engine.tests.conftest import make_prepared_dataframe
from ml_engine.training_contracts import (
    AUTHORIZED_PHASE3_DATASET_PATH,
    RECORD_ID_COLUMN,
    DatasetSplitManifest,
    SplitStrategy,
    TrainingConfiguration,
)
from ml_engine.training_splits import SplitGovernanceError, create_deterministic_splits


def test_splits_are_disjoint_and_complete():
    frame = make_prepared_dataframe(90)
    config = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH)
    train, validation, holdout, manifest = create_deterministic_splits(frame, config)
    train_ids, validation_ids, holdout_ids = map(lambda split: set(split[RECORD_ID_COLUMN]), (train, validation, holdout))
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(holdout_ids)
    assert validation_ids.isdisjoint(holdout_ids)
    assert manifest.total_records == len(frame)


def test_split_requires_grouping_column():
    frame = make_prepared_dataframe().drop(columns=[RECORD_ID_COLUMN])
    config = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH)
    with pytest.raises(SplitGovernanceError, match=RECORD_ID_COLUMN):
        create_deterministic_splits(frame, config)


def test_same_seed_has_identical_group_assignment():
    frame = make_prepared_dataframe(90)
    config = TrainingConfiguration(source_dataset_path=AUTHORIZED_PHASE3_DATASET_PATH, deterministic_seed=7)
    first = create_deterministic_splits(frame, config)
    second = create_deterministic_splits(frame, config)
    assert set(first[0][RECORD_ID_COLUMN]) == set(second[0][RECORD_ID_COLUMN])


def test_split_manifest_rejects_incomplete_assignment():
    with pytest.raises(ValidationError, match="Split totals"):
        DatasetSplitManifest(
            split_strategy=SplitStrategy.PATIENT_GROUPED, deterministic_seed=1, total_records=10,
            unique_record_ids=10, train_record_count=7, validation_record_count=1, holdout_test_record_count=1,
        )
