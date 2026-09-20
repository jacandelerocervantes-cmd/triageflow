"""
Phase 3A dataset loader and governance validator for the authorized synthetic dataset.

Enforces fail-closed governance: no silent imputation, no label ambiguity,
no forbidden columns, no PHI, and no mutation of the source dataframe.
All operations work on isolated copies.
"""
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from core.data_governance.manifest import (
    CohortManifest,
    DataType,
    GroupIdentifierRole,
    PermittedUse,
    PHIAssessmentStatus,
    PromotionZone,
    compute_file_sha256,
    verify_file_integrity,
)
from core.data_governance.validators import FORBIDDEN_TRIAGE_COLUMNS
from core.hemodynamics import (
    compute_mean_arterial_pressure,
    compute_pulse_pressure,
    compute_quick_sofa,
    compute_shock_index,
)
from ml_engine.training_contracts import (
    APPROVED_FEATURE_COLUMNS,
    APPROVED_LABEL_COLUMN,
    AUTHORIZED_PHASE3_DATASET_PATH,
    EXCLUDED_CSV_COLUMNS,
    RECORD_ID_COLUMN,
    VALID_ESI_LABEL_VALUES,
    DatasetTrainingReadiness,
    TrainingReadinessStatus,
)


class Phase3DataGovernanceError(ValueError):
    """Raised when the Phase 3A dataset fails any governance gate."""


def _check_authorized_path(dataset_path: str) -> None:
    """
    Fail closed if the supplied path does not resolve to the authorized dataset.

    Raises:
        Phase3DataGovernanceError: if the path is not the authorized CSV.
    """
    resolved = str(Path(dataset_path).resolve())
    authorized = str(Path(AUTHORIZED_PHASE3_DATASET_PATH).resolve())
    if resolved != authorized:
        raise Phase3DataGovernanceError(
            f"Dataset path '{dataset_path}' is NOT the authorized Phase 3 source. "
            f"Only '{AUTHORIZED_PHASE3_DATASET_PATH}' is accepted for Phase 3 training. "
            f"Do not use data/external/, data/quarantine/, MIMIC-IV-ED, FedMML, "
            f"PhysioNet, or any other dataset."
        )
    if not Path(dataset_path).is_file():
        raise Phase3DataGovernanceError(
            f"Authorized Phase 3 dataset not found at: '{dataset_path}'. "
            f"Verify the file exists and has not been moved or deleted."
        )


def _check_manifest(manifest: CohortManifest) -> Tuple[bool, bool, str]:
    """
    Inspect a CohortManifest and return governance gate results.

    Returns:
        Tuple of (synthetic_ok, training_authorized, sha256)
    """
    synthetic_ok = manifest.data_type == DataType.SYNTHETIC
    training_authorized = PermittedUse.MODEL_TRAINING in manifest.permitted_uses
    sha256 = manifest.sha256_hash
    return synthetic_ok, training_authorized, sha256


def _find_disallowed_source_columns(columns: pd.Index) -> set[str]:
    """Return PHI/leakage columns not explicitly authorized as source metadata."""
    forbidden_names = {
        name
        for names in FORBIDDEN_TRIAGE_COLUMNS.values()
        for name in names
    }
    return {
        column
        for column in columns
        if column.lower().strip() in forbidden_names
        and column not in EXCLUDED_CSV_COLUMNS
    }


def verify_dataset_readiness(
    dataset_path: str,
    manifest: Optional[CohortManifest] = None,
) -> DatasetTrainingReadiness:
    """
    Execute all Phase 3A governance gates and return a readiness verdict.

    A manifest is required for training. If none is supplied, the result is
    BLOCKED with an explicit reason — the pipeline never silently creates
    an unverified manifest.

    Args:
        dataset_path: Absolute path to the candidate training dataset.
        manifest: A pre-loaded CohortManifest for the dataset, or None.

    Returns:
        DatasetTrainingReadiness with status READY or BLOCKED.
    """
    blocking_reasons = []

    # Gate 1: Authorized path only
    try:
        _check_authorized_path(dataset_path)
    except Phase3DataGovernanceError as exc:
        return DatasetTrainingReadiness(
            status=TrainingReadinessStatus.BLOCKED,
            dataset_path=dataset_path,
            blocking_reasons=(str(exc),),
        )

    # Gate 2: Manifest must exist — no silent creation
    if manifest is None:
        return DatasetTrainingReadiness(
            status=TrainingReadinessStatus.BLOCKED,
            dataset_path=dataset_path,
            blocking_reasons=(
                "No CohortManifest was supplied for the authorized dataset. "
                "Training is blocked: a valid, externally registered manifest is mandatory. "
                "Do not silently create an unverified manifest.",
            ),
        )

    # Gate 3: Synthetic provenance
    synthetic_ok, training_authorized, declared_sha256 = _check_manifest(manifest)
    if not synthetic_ok:
        blocking_reasons.append(
            f"Manifest data_type is '{manifest.data_type.value}', expected 'synthetic'. "
            f"Non-synthetic data cannot be used for Phase 3 hackathon training."
        )

    # Gate 4: Training use must be explicitly authorized in manifest
    if not training_authorized:
        blocking_reasons.append(
            "PermittedUse.MODEL_TRAINING is absent from the manifest. "
            "Training is not authorized for this dataset version."
        )

    # Gate 5: the split group must be declared, never inferred from ``record_id``.
    group_identifier_verified = (
        manifest.group_identifier_column == RECORD_ID_COLUMN
        and manifest.group_identifier_role == GroupIdentifierRole.SYNTHETIC_SUBJECT_OR_GROUP
    )
    if not group_identifier_verified:
        blocking_reasons.append(
            "Manifest must explicitly declare 'record_id' as a "
            "synthetic_subject_or_group grouping identifier. The pipeline does not "
            "infer patient or subject identity from a column name."
        )

    # Gate 6: PHI assessment
    phi_passed = manifest.phi_assessment_status == PHIAssessmentStatus.PASSED_NO_PHI
    if not phi_passed:
        blocking_reasons.append(
            f"PHI assessment status is '{manifest.phi_assessment_status.value}'. "
            f"Only PASSED_NO_PHI datasets may be used for model training."
        )

    # Gate 7: Promotion zone
    approved_zones = {PromotionZone.TRAINING, PromotionZone.CURATED, PromotionZone.EVALUATION}
    if manifest.promotion_zone not in approved_zones:
        blocking_reasons.append(
            f"Manifest promotion zone '{manifest.promotion_zone.value}' is not approved for training. "
            f"Dataset must be in TRAINING, CURATED, or EVALUATION zone."
        )

    # Gate 8: SHA-256 integrity
    integrity_ok = False
    actual_sha256 = None
    try:
        actual_sha256 = compute_file_sha256(dataset_path)
        integrity_ok = verify_file_integrity(dataset_path, declared_sha256)
        if not integrity_ok:
            blocking_reasons.append(
                f"SHA-256 integrity check FAILED. "
                f"Declared: {declared_sha256[:16]}... | "
                f"Actual:   {actual_sha256[:16]}... "
                f"The source dataset may have been modified or corrupted."
            )
    except (OSError, ValueError) as exc:
        blocking_reasons.append(f"SHA-256 verification error: {exc}")

    # Gate 9: Load immutable source and check its schema.
    approved_features_present = False
    label_verified = False
    forbidden_absent = True
    row_count = None

    try:
        raw_df = pd.read_csv(dataset_path, dtype=str)
        row_count = len(raw_df)
        # Base CSV features that must actually be present in the immutable source.
        required_base_in_csv = APPROVED_FEATURE_COLUMNS - {
            "shock_index", "mean_arterial_pressure", "pulse_pressure",
            "qsofa_score", "is_hypoxic", "is_hypotensive",
            "is_tachycardic", "is_febrile", "altered_consciousness",
        }
        missing_base = required_base_in_csv - set(raw_df.columns)
        if missing_base:
            blocking_reasons.append(
                f"Approved base feature column(s) missing from CSV: {sorted(missing_base)}"
            )
        else:
            approved_features_present = True

        # Check label
        if APPROVED_LABEL_COLUMN not in raw_df.columns:
            blocking_reasons.append(
                f"Approved label column '{APPROVED_LABEL_COLUMN}' is missing from dataset."
            )
        else:
            label_series = pd.to_numeric(raw_df[APPROVED_LABEL_COLUMN], errors="coerce")
            null_labels = label_series.isna().sum()
            if null_labels > 0:
                blocking_reasons.append(
                    f"Label column '{APPROVED_LABEL_COLUMN}' contains {null_labels} "
                    f"missing or non-numeric value(s). Missing labels are not permitted."
                )
            else:
                invalid_labels = set(label_series.dropna().astype(int).unique()) - VALID_ESI_LABEL_VALUES
                if invalid_labels:
                    blocking_reasons.append(
                        f"Label column '{APPROVED_LABEL_COLUMN}' contains invalid ESI "
                        f"value(s): {sorted(invalid_labels)}. Valid values: {sorted(VALID_ESI_LABEL_VALUES)}."
                    )
                else:
                    label_verified = True

        # Source metadata is allowed when listed in EXCLUDED_CSV_COLUMNS, but PHI,
        # leakage, and outcome columns not explicitly approved for the source still block.
        disallowed_columns = _find_disallowed_source_columns(raw_df.columns)
        if disallowed_columns:
            forbidden_absent = False
            blocking_reasons.append(
                f"Disallowed PHI, leakage, or outcome column(s) in source: {sorted(disallowed_columns)}. "
                "Only explicitly permitted non-feature source metadata may be retained."
            )

    except (OSError, UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        blocking_reasons.append(f"Dataset schema inspection failed: {exc}")

    status = (
        TrainingReadinessStatus.READY
        if not blocking_reasons
        else TrainingReadinessStatus.BLOCKED
    )

    return DatasetTrainingReadiness(
        status=status,
        dataset_path=dataset_path,
        sha256_fingerprint=actual_sha256,
        manifest_name=manifest.name if manifest else None,
        manifest_version=manifest.version if manifest else None,
        synthetic_provenance_verified=synthetic_ok,
        training_use_authorized=training_authorized,
        group_identifier_verified=group_identifier_verified,
        integrity_verified=integrity_ok,
        approved_features_present=approved_features_present,
        label_column_verified=label_verified,
        forbidden_columns_absent=forbidden_absent,
        row_count=row_count,
        blocking_reasons=tuple(blocking_reasons),
    )


def load_authorized_dataset_copy(dataset_path: str) -> pd.DataFrame:
    """
    Load the authorized dataset and return a deep isolated copy with:

    - Numeric coercion (no silent imputation — nulls are preserved)
    - Derived hemodynamic features appended
    - Source metadata retained for auditing/grouped splitting but excluded from X
    - Source dataframe never mutated

    Raises:
        Phase3DataGovernanceError: if path is unauthorized or file not found.
        ValueError: if any required base column is absent after loading.
    """
    _check_authorized_path(dataset_path)

    raw_df = pd.read_csv(dataset_path)
    # Work exclusively on a copy — never mutate source
    df = raw_df.copy(deep=True)

    # Numeric coercion — preserve NaN (no imputation)
    numeric_base_cols = [
        "age", "heart_rate", "systolic_bp", "diastolic_bp",
        "respiratory_rate", "spo2", "temperature_c", "pain_score",
    ]
    for col in numeric_base_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Coerce label column
    if APPROVED_LABEL_COLUMN in df.columns:
        df[APPROVED_LABEL_COLUMN] = pd.to_numeric(df[APPROVED_LABEL_COLUMN], errors="coerce")

    # Append derived hemodynamic features — fail if dependencies missing
    required_for_derived = ["heart_rate", "systolic_bp", "diastolic_bp", "respiratory_rate", "consciousness"]
    missing_deps = [c for c in required_for_derived if c not in df.columns]
    if missing_deps:
        raise ValueError(
            f"Cannot compute derived features: required column(s) missing: {missing_deps}"
        )

    df["shock_index"] = df.apply(
        lambda r: compute_shock_index(r["heart_rate"], r["systolic_bp"]), axis=1
    )
    df["mean_arterial_pressure"] = df.apply(
        lambda r: compute_mean_arterial_pressure(r["systolic_bp"], r["diastolic_bp"]), axis=1
    )
    df["pulse_pressure"] = df.apply(
        lambda r: compute_pulse_pressure(r["systolic_bp"], r["diastolic_bp"]), axis=1
    )
    df["qsofa_score"] = df.apply(
        lambda r: compute_quick_sofa(r["respiratory_rate"], r["systolic_bp"], str(r["consciousness"])),
        axis=1,
    )

    # Binary clinical flags
    df["is_hypoxic"] = (df["spo2"] < 90.0).astype(int)
    df["is_hypotensive"] = (df["systolic_bp"] < 90.0).astype(int)
    df["is_tachycardic"] = (df["heart_rate"] > 100.0).astype(int)
    df["is_febrile"] = (df["temperature_c"] >= 38.0).astype(int)
    df["altered_consciousness"] = (df["consciousness"].str.lower() != "alert").astype(int)

    return df


def extract_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extract approved feature matrix X and label vector y from a prepared dataframe.

    Uses only APPROVED_FEATURE_COLUMNS. Does not impute missing values.
    Fails closed if the label column is absent, has nulls, or has invalid values.

    Args:
        df: Output of load_authorized_dataset_copy().

    Returns:
        Tuple of (X DataFrame, y Series[int]).

    Raises:
        Phase3DataGovernanceError: if label is missing, null, or invalid.
        ValueError: if required feature columns are absent.
    """
    # Verify label
    if APPROVED_LABEL_COLUMN not in df.columns:
        raise Phase3DataGovernanceError(
            f"Label column '{APPROVED_LABEL_COLUMN}' is absent from the prepared dataframe."
        )

    label_series = df[APPROVED_LABEL_COLUMN].copy()
    if label_series.isna().any():
        null_count = int(label_series.isna().sum())
        raise Phase3DataGovernanceError(
            f"Label column '{APPROVED_LABEL_COLUMN}' contains {null_count} null value(s). "
            f"All records must have a valid ESI label. Silent imputation is forbidden."
        )

    label_int = label_series.astype(int)
    invalid_vals = set(label_int.unique()) - VALID_ESI_LABEL_VALUES
    if invalid_vals:
        raise Phase3DataGovernanceError(
            f"Label column '{APPROVED_LABEL_COLUMN}' contains invalid ESI value(s): "
            f"{sorted(invalid_vals)}. Valid range: {sorted(VALID_ESI_LABEL_VALUES)}."
        )

    # Select only approved features present in the dataframe
    available_features = [c for c in sorted(APPROVED_FEATURE_COLUMNS) if c in df.columns]
    missing_features = APPROVED_FEATURE_COLUMNS - set(df.columns)
    if missing_features:
        raise ValueError(
            f"Approved feature column(s) not present in prepared dataframe: "
            f"{sorted(missing_features)}"
        )

    X = df[available_features].copy()
    leaked_columns = set(X.columns) & EXCLUDED_CSV_COLUMNS
    if leaked_columns:
        raise Phase3DataGovernanceError(
            f"Non-feature source column(s) attempted to enter X: {sorted(leaked_columns)}"
        )
    y = label_int.copy()
    return X, y
