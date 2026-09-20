"""Tests for source-schema and feature-matrix governance boundaries."""
from unittest.mock import patch

import pytest

from ml_engine.tests.conftest import make_manifest, write_source_csv
from ml_engine.training_contracts import (
    APPROVED_FEATURE_COLUMNS,
    AUTHORIZED_PHASE3_DATASET_PATH,
    EXCLUDED_CSV_COLUMNS,
    RECORD_ID_COLUMN,
    TrainingReadinessStatus,
)
from ml_engine.training_dataset import (
    Phase3DataGovernanceError,
    extract_feature_matrix,
    load_authorized_dataset_copy,
    verify_dataset_readiness,
)


def _readiness(source_path, manifest):
    with patch("ml_engine.training_dataset.AUTHORIZED_PHASE3_DATASET_PATH", str(source_path)):
        return verify_dataset_readiness(str(source_path), manifest)


def test_authorized_source_metadata_is_allowed_but_not_a_feature(tmp_path):
    source = tmp_path / "synthetic_esi_triage.csv"
    write_source_csv(source)
    readiness = _readiness(source, make_manifest(source))
    assert readiness.status is TrainingReadinessStatus.READY
    with patch("ml_engine.training_dataset.AUTHORIZED_PHASE3_DATASET_PATH", str(source)):
        prepared = load_authorized_dataset_copy(str(source))
    matrix, _ = extract_feature_matrix(prepared)
    assert set(matrix.columns) == APPROVED_FEATURE_COLUMNS
    assert not set(matrix.columns) & EXCLUDED_CSV_COLUMNS
    assert RECORD_ID_COLUMN in prepared.columns


@pytest.mark.parametrize("column,value", [("ssn", "123-45-6789"), ("troponin", "2.0"), ("admission", "1")])
def test_real_phi_leakage_and_outcomes_in_source_remain_blocked(tmp_path, column, value):
    source = tmp_path / "synthetic_esi_triage.csv"
    write_source_csv(source, column, value)
    readiness = _readiness(source, make_manifest(source))
    assert readiness.status is TrainingReadinessStatus.BLOCKED
    assert not readiness.forbidden_columns_absent


def test_missing_manifest_group_declaration_blocks_even_when_record_id_exists(tmp_path):
    source = tmp_path / "synthetic_esi_triage.csv"
    write_source_csv(source)
    readiness = _readiness(source, make_manifest(source, declare_group=False))
    assert readiness.status is TrainingReadinessStatus.BLOCKED
    assert not readiness.group_identifier_verified
    assert "does not infer" in " ".join(readiness.blocking_reasons)


def test_feature_matrix_rejects_missing_or_invalid_label():
    from ml_engine.tests.conftest import make_prepared_dataframe

    prepared = make_prepared_dataframe().drop(columns=["esi_level"])
    with pytest.raises(Phase3DataGovernanceError, match="absent"):
        extract_feature_matrix(prepared)


def test_non_feature_columns_cannot_be_approved_features():
    assert not APPROVED_FEATURE_COLUMNS & EXCLUDED_CSV_COLUMNS
    assert AUTHORIZED_PHASE3_DATASET_PATH
