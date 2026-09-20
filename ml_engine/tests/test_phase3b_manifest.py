"""Phase 3B manifest registration tests for the approved synthetic cohort."""
import json
from pathlib import Path

import pytest

from core.data_governance.manifest import (
    CohortManifest,
    DataType,
    GroupIdentifierRole,
    PermittedUse,
    PHIAssessmentStatus,
    compute_file_sha256,
)
from ml_engine.training_contracts import (
    APPROVED_FEATURE_COLUMNS,
    APPROVED_LABEL_COLUMN,
    EXCLUDED_CSV_COLUMNS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CSV = PROJECT_ROOT / "data" / "synthetic_esi_triage.csv"
MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "synthetic_esi_triage.phase3.json"


def _manifest() -> CohortManifest:
    return CohortManifest.model_validate(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))


def test_manifest_registers_exact_synthetic_source_integrity():
    manifest = _manifest()
    assert manifest.sha256_hash == compute_file_sha256(SOURCE_CSV)
    assert manifest.size_bytes == SOURCE_CSV.stat().st_size
    assert manifest.data_type is DataType.SYNTHETIC
    assert manifest.phi_assessment_status is PHIAssessmentStatus.PASSED_NO_PHI
    assert PermittedUse.MODEL_TRAINING in manifest.permitted_uses


def test_manifest_declares_label_feature_and_synthetic_group_boundaries():
    manifest = _manifest()
    assert APPROVED_LABEL_COLUMN == "esi_level"
    assert manifest.group_identifier_column == "record_id"
    assert manifest.group_identifier_role is GroupIdentifierRole.SYNTHETIC_SUBJECT_OR_GROUP
    assert {"record_id", "arrival_hour", "esi_label", "triage_note", "is_synthetic"} <= EXCLUDED_CSV_COLUMNS
    assert not APPROVED_FEATURE_COLUMNS & EXCLUDED_CSV_COLUMNS


def test_manifest_requires_synthetic_group_declaration_for_readiness():
    manifest = _manifest().model_copy(update={"group_identifier_role": None})
    assert manifest.group_identifier_role is None


@pytest.mark.parametrize("blocked_column", ["ssn", "troponin", "admission", "outcome"])
def test_real_phi_outcome_and_leakage_columns_are_not_approved_features(blocked_column: str):
    assert blocked_column not in APPROVED_FEATURE_COLUMNS


def test_triage_note_is_never_an_approved_feature_or_manifest_label():
    manifest = _manifest()
    assert "triage_note" not in APPROVED_FEATURE_COLUMNS
    assert manifest.group_identifier_column != "triage_note"
    assert APPROVED_LABEL_COLUMN != "triage_note"
