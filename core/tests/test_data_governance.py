"""Unit tests for clinical data governance, cohort manifests, fail-closed validators, and splits.

Tests both valid and invalid boundary cases without reading production datasets from disk.
"""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from core.data_governance import (
    CohortManifest,
    DataType,
    PermittedUse,
    PHIAssessmentStatus,
    PromotionZone,
    center_grouped_split,
    compute_file_sha256,
    patient_grouped_split,
    temporal_split,
    validate_no_patient_leakage,
    validate_triage_dataframe,
    verify_file_integrity,
    verify_split_isolation,
)
from core.data_governance.splits import DataLeakageError
from core.data_governance.validators import ClinicalDataValidationError


def _create_valid_sample_dataframe() -> pd.DataFrame:
    """Helper to build an in-memory valid clinical triage cohort."""
    return pd.DataFrame({
        "patient_id": [f"PAT-{i:03d}" for i in range(1, 11)],
        "age": [45.0, 62.0, 28.0, 75.0, 34.0, 51.0, 80.0, 19.0, 67.0, 42.0],
        "heart_rate": [78.0, 92.0, 68.0, 110.0, 84.0, 72.0, 105.0, 64.0, 88.0, 76.0],
        "systolic_bp": [124.0, 138.0, 118.0, 95.0, 128.0, 130.0, 160.0, 112.0, 142.0, 120.0],
        "diastolic_bp": [78.0, 86.0, 74.0, 60.0, 82.0, 80.0, 96.0, 70.0, 88.0, 76.0],
        "respiratory_rate": [16.0, 18.0, 14.0, 24.0, 16.0, 15.0, 22.0, 12.0, 18.0, 16.0],
        "spo2": [98.0, 96.0, 99.0, 91.0, 97.0, 98.0, 93.0, 100.0, 95.0, 99.0],
        "temperature_c": [36.7, 37.1, 36.5, 38.4, 36.8, 36.6, 37.8, 36.4, 36.9, 36.6],
        "pain_score": [3.0, 7.0, 2.0, 8.0, 4.0, 1.0, 6.0, 0.0, 5.0, 2.0],
        "esi_level": [3, 2, 4, 2, 3, 4, 2, 5, 3, 4],
    })


# ─────────────────────────────────────────────────────────────
# 1. Manifest Tests
# ─────────────────────────────────────────────────────────────

def test_cohort_manifest_valid_creation_and_integrity(tmp_path):
    # Create small mock file in tmp_path
    sample_file = tmp_path / "mock_cohort.csv"
    content = b"col1,col2\n1,2\n"
    sample_file.write_bytes(content)

    file_hash = compute_file_sha256(sample_file)
    manifest = CohortManifest(
        name="munich_synthetic_dev",
        version="1.0.0",
        path=str(sample_file),
        sha256_hash=file_hash,
        size_bytes=len(content),
        file_format="csv",
        license="MIT",
        provenance="MunichTech Synthetic Engine v1",
        data_type=DataType.SYNTHETIC,
        phi_assessment_status=PHIAssessmentStatus.PASSED_NO_PHI,
        permitted_uses=[PermittedUse.MODEL_TRAINING, PermittedUse.SAFETY_CALIBRATION],
        responsible_steward="Dr. Weber",
        promotion_zone=PromotionZone.CURATED,
        row_count=1,
        column_count=2,
    )

    assert manifest.name == "munich_synthetic_dev"
    assert manifest.promotion_zone == PromotionZone.CURATED
    assert manifest.verify_integrity() is True


def test_cohort_manifest_invalid_sha256_rejected():
    with pytest.raises(ValidationError):
        CohortManifest(
            name="bad_hash_cohort",
            version="1.0.0",
            path="some/path.csv",
            sha256_hash="invalid_non_hex_hash",  # Must be 64-char hex
            size_bytes=100,
            file_format="csv",
            license="MIT",
            provenance="Test",
            data_type=DataType.SYNTHETIC,
            phi_assessment_status=PHIAssessmentStatus.PASSED_NO_PHI,
            responsible_steward="Dr. Weber",
        )


def test_verify_file_integrity_detects_tampering(tmp_path):
    sample_file = tmp_path / "immutable.csv"
    sample_file.write_bytes(b"original data")
    original_hash = compute_file_sha256(sample_file)

    assert verify_file_integrity(sample_file, original_hash, expected_size_bytes=13) is True
    # Corrupt data
    sample_file.write_bytes(b"tampered data")
    assert verify_file_integrity(sample_file, original_hash, expected_size_bytes=13) is False


# ─────────────────────────────────────────────────────────────
# 2. Validator Tests (Fail-Closed)
# ─────────────────────────────────────────────────────────────

def test_valid_triage_dataframe_passes():
    df = _create_valid_sample_dataframe()
    result = validate_triage_dataframe(df)
    assert result["status"] == "PASSED"
    assert result["verified_rows"] == 10
    assert result["violations_count"] == 0


def test_missing_required_column_rejected():
    df = _create_valid_sample_dataframe().drop(columns=["spo2"])
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(df)
    assert any(v.violation_type == "MISSING_REQUIRED_COLUMN" for v in exc_info.value.violations)


def test_forbidden_columns_rejected():
    forbidden_examples = [
        ("troponin", 0.05),
        ("nurse_notes", "Patient reports chest discomfort"),
        ("admission", 1),
        ("intubation", 0),
        ("hospital_los", 4.5),
        ("arrival_hour", 14),
        ("ssn", "123-45-6789"),
    ]
    for col_name, value in forbidden_examples:
        df = _create_valid_sample_dataframe()
        df[col_name] = value
        with pytest.raises(ClinicalDataValidationError) as exc_info:
            validate_triage_dataframe(df)
        assert any(v.violation_type == "FORBIDDEN_COLUMN" for v in exc_info.value.violations), f"Failed to reject {col_name}"


def test_physiological_range_violations_rejected():
    bad_vitals = [
        ("heart_rate", 350.0),  # > 300 bpm
        ("heart_rate", 10.0),   # < 20 bpm
        ("spo2", 105.0),        # > 100%
        ("spo2", 20.0),         # < 40%
        ("temperature_c", 48.0),  # > 45 °C
        ("temperature_c", 22.0),  # < 28 °C
        ("age", 150.0),         # > 125 years
    ]
    for col_name, bad_val in bad_vitals:
        df = _create_valid_sample_dataframe()
        df.loc[0, col_name] = bad_val
        with pytest.raises(ClinicalDataValidationError) as exc_info:
            validate_triage_dataframe(df)
        assert any(v.violation_type == "PHYSIOLOGICAL_RANGE_VIOLATION" for v in exc_info.value.violations)


def test_hemodynamic_inversion_rejected():
    df = _create_valid_sample_dataframe()
    # Systolic BP <= Diastolic BP is physiologically impossible
    df.loc[0, "systolic_bp"] = 80.0
    df.loc[0, "diastolic_bp"] = 90.0
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(df)
    assert any(v.violation_type == "HEMODYNAMIC_INVERSION" for v in exc_info.value.violations)


def test_sentinel_zero_rejected():
    df = _create_valid_sample_dataframe()
    df.loc[2, "respiratory_rate"] = 0.0
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(df)
    assert any(v.violation_type == "SENTINEL_ZERO_DISALLOWED" for v in exc_info.value.violations)


def test_null_value_rejected_without_silent_imputation():
    df = _create_valid_sample_dataframe()
    df.loc[1, "heart_rate"] = np.nan
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(df)
    assert any(v.violation_type == "NULL_VALUE_DISALLOWED" for v in exc_info.value.violations)


def test_duplicate_records_rejected():
    df = _create_valid_sample_dataframe()
    # Duplicate first row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(df)
    assert any(v.violation_type == "DUPLICATE_ROWS_DETECTED" for v in exc_info.value.violations)


def test_empty_dataframe_rejected():
    empty_df = pd.DataFrame(columns=["age", "heart_rate", "systolic_bp"])
    with pytest.raises(ClinicalDataValidationError) as exc_info:
        validate_triage_dataframe(empty_df)
    assert any(v.violation_type == "EMPTY_DATASET" for v in exc_info.value.violations)


# ─────────────────────────────────────────────────────────────
# 3. Split Isolation and Grouping Tests
# ─────────────────────────────────────────────────────────────

def test_patient_leakage_detection_raises_error():
    train_df = pd.DataFrame({"patient_id": ["PAT-001", "PAT-002", "PAT-003"]})
    test_df = pd.DataFrame({"patient_id": ["PAT-003", "PAT-004", "PAT-005"]})  # PAT-003 overlaps!

    with pytest.raises(DataLeakageError) as exc_info:
        validate_no_patient_leakage(train_df, test_df)
    assert "PAT-003" in str(exc_info.value)


def test_verify_split_isolation_success_and_failure():
    splits_clean = {
        "train": pd.DataFrame({"patient_id": ["P1", "P2"]}),
        "calibration": pd.DataFrame({"patient_id": ["P3"]}),
        "evaluation": pd.DataFrame({"patient_id": ["P4", "P5"]}),
    }
    sizes = verify_split_isolation(splits_clean)
    assert sizes == {"train": 2, "calibration": 1, "evaluation": 2}

    splits_contaminated = {
        "train": pd.DataFrame({"patient_id": ["P1", "P2"]}),
        "calibration": pd.DataFrame({"patient_id": ["P2", "P3"]}),  # P2 contaminated!
        "evaluation": pd.DataFrame({"patient_id": ["P4"]}),
    }
    with pytest.raises(DataLeakageError):
        verify_split_isolation(splits_contaminated)


def test_patient_grouped_split_guarantees_zero_leakage():
    # Cohort where patients have multiple emergency visits
    patient_ids = [f"PAT-{i // 3:03d}" for i in range(30)]  # 10 unique patients, 3 visits each
    df = _create_valid_sample_dataframe()
    # Replicate to match 30 rows
    df = pd.concat([df, df, df], ignore_index=True)
    df["patient_id"] = patient_ids

    train_df, calib_df, eval_df = patient_grouped_split(
        df,
        patient_id_col="patient_id",
        train_ratio=0.70,
        calib_ratio=0.15,
        eval_ratio=0.15,
        random_seed=123,
    )

    train_pats = set(train_df["patient_id"])
    calib_pats = set(calib_df["patient_id"])
    eval_pats = set(eval_df["patient_id"])

    assert len(train_pats) > 0
    assert len(calib_pats) > 0
    assert len(eval_pats) > 0
    assert train_pats.isdisjoint(calib_pats)
    assert train_pats.isdisjoint(eval_pats)
    assert calib_pats.isdisjoint(eval_pats)


def test_center_grouped_split():
    df = _create_valid_sample_dataframe()
    df["hospital_id"] = ["HOSP-MUC-1", "HOSP-MUC-1", "HOSP-MUC-1", "HOSP-MUC-1", "HOSP-MUC-1",
                         "HOSP-MUC-2", "HOSP-MUC-2", "HOSP-MUC-2", "HOSP-MUC-2", "HOSP-MUC-2"]

    train_df, eval_df = center_grouped_split(df, center_col="hospital_id", evaluation_centers=["HOSP-MUC-2"])
    assert set(train_df["hospital_id"]) == {"HOSP-MUC-1"}
    assert set(eval_df["hospital_id"]) == {"HOSP-MUC-2"}


def test_temporal_split():
    df = _create_valid_sample_dataframe()
    dates = [
        "2026-01-01", "2026-01-05", "2026-01-10", "2026-01-15", "2026-01-20",
        "2026-02-01", "2026-02-05", "2026-02-10", "2026-02-15", "2026-02-20",
    ]
    df["intake_date"] = dates

    train_df, eval_df = temporal_split(df, date_col="intake_date", cutoff_date="2026-02-01")
    assert len(train_df) == 5
    assert len(eval_df) == 5
    assert all(d < "2026-02-01" for d in train_df["intake_date"])
    assert all(d >= "2026-02-01" for d in eval_df["intake_date"])

