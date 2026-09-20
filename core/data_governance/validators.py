"""Fail-closed CSV validators and physiological sanity checks for clinical cohorts.

Enforces strict zero-imputation policy, physiological boundaries, and prohibits
post-intake target leakage or PHI features in initial emergency triage training data.
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Core triage vital signs that must be present in any valid intake cohort
REQUIRED_TRIAGE_COLUMNS: List[str] = [
    "age",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
    "temperature_c",
]

# Strict physiological boundaries (units annotated in comments)
PHYSIOLOGICAL_RANGES: Dict[str, Tuple[float, float]] = {
    "age": (0.0, 125.0),  # years
    "heart_rate": (20.0, 300.0),  # beats per minute (bpm)
    "systolic_bp": (40.0, 280.0),  # mmHg
    "diastolic_bp": (20.0, 180.0),  # mmHg
    "respiratory_rate": (4.0, 80.0),  # breaths per minute
    "spo2": (40.0, 100.0),  # percentage (%)
    "temperature_c": (28.0, 45.0),  # degrees Celsius
    "pain_score": (0.0, 10.0),  # Visual Analog Scale (0-10)
    "esi_level": (1.0, 5.0),  # ESI triage acuity (1 to 5)
}

# Vital fields where a value of 0 indicates an unhandled sentinel missing value
SENTINEL_ZERO_COLUMNS: List[str] = [
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
]

# Prohibited columns: Features strictly forbidden in initial emergency triage modeling
# to prevent retrospective data leakage, target leakage, and GDPR Art. 9 privacy breaches
FORBIDDEN_TRIAGE_COLUMNS: Dict[str, List[str]] = {
    "clinical_notes": [
        "notes", "clinical_notes", "nurse_notes", "physician_notes",
        "doctor_notes", "triage_notes", "progress_notes", "discharge_summary",
    ],
    "laboratory_results": [
        "labs", "laboratory", "troponin", "lactate", "wbc", "crp",
        "creatinine", "hemoglobin", "blood_gas", "dimer", "bnp",
    ],
    "disposition": [
        "disposition", "admission", "admitted", "discharge",
        "icu_transfer", "icu_admit", "ward_admit", "death", "mortality",
    ],
    "treatments": [
        "treatment", "medication", "meds", "antibiotics", "intubation",
        "cpr", "surgery", "defibrillation", "iv_fluids",
    ],
    "post_triage_outcomes": [
        "hospital_los", "ed_los", "final_diagnosis", "icd10_final",
        "outcome", "complication",
    ],
    "temporal_leakage": [
        "arrival_hour", "arrival_time", "intake_timestamp",
        "checkout_time", "admit_time", "triage_time",
    ],
    "direct_identifiers": [
        "name", "full_name", "first_name", "last_name", "ssn",
        "social_security_number", "national_id", "phone", "email",
        "address", "versichertennummer", "dob", "date_of_birth",
    ],
}


@dataclass(frozen=True)
class ValidationViolation:
    """Detailed record of an individual clinical data governance violation."""

    violation_type: str
    column: Optional[str]
    row_index: Optional[int]
    invalid_value: Any
    message: str


class ClinicalDataValidationError(ValueError):
    """Exception raised when a clinical dataset fails fail-closed governance validation."""

    def __init__(self, message: str, violations: List[ValidationViolation]) -> None:
        super().__init__(message)
        self.violations = violations


def _find_forbidden_columns(columns: List[str]) -> List[ValidationViolation]:
    """Scans column names against forbidden feature dictionaries."""
    violations: List[ValidationViolation] = []
    normalized_cols = {c.lower().strip(): c for c in columns}

    for category, forbidden_names in FORBIDDEN_TRIAGE_COLUMNS.items():
        for forbidden in forbidden_names:
            if forbidden in normalized_cols:
                raw_col = normalized_cols[forbidden]
                violations.append(
                    ValidationViolation(
                        violation_type="FORBIDDEN_COLUMN",
                        column=raw_col,
                        row_index=None,
                        invalid_value=raw_col,
                        message=(
                            f"Column '{raw_col}' is forbidden for initial triage (category: {category}). "
                            "It constitutes potential target leakage, post-triage outcome, or direct PHI."
                        ),
                    )
                )
    return violations


def _check_missing_and_sentinel_values(
    df: pd.DataFrame,
    required_cols: List[str],
) -> List[ValidationViolation]:
    """Detects missing values (NaN/None) and sentinel zeros in vital signs."""
    violations: List[ValidationViolation] = []

    for col in required_cols:
        if col not in df.columns:
            continue

        # 1. Null / NaN check (strictly fail-closed: NO SILENT IMPUTATION)
        null_mask = df[col].isna()
        if null_mask.any():
            first_idx = int(df.index[null_mask][0])
            count = int(null_mask.sum())
            violations.append(
                ValidationViolation(
                    violation_type="NULL_VALUE_DISALLOWED",
                    column=col,
                    row_index=first_idx,
                    invalid_value=None,
                    message=(
                        f"Column '{col}' contains {count} unhandled null/missing value(s). "
                        "Silent imputation of normal physiological values is strictly forbidden by clinical governance."
                    ),
                )
            )

        # 2. Sentinel zero check in vital signs
        if col in SENTINEL_ZERO_COLUMNS:
            numeric_vals = pd.to_numeric(df[col], errors="coerce")
            zero_mask = numeric_vals == 0.0
            if zero_mask.any():
                first_zero_idx = int(df.index[zero_mask][0])
                count = int(zero_mask.sum())
                violations.append(
                    ValidationViolation(
                        violation_type="SENTINEL_ZERO_DISALLOWED",
                        column=col,
                        row_index=first_zero_idx,
                        invalid_value=0.0,
                        message=(
                            f"Column '{col}' contains {count} sentinel zero value(s) at row {first_zero_idx}. "
                            "Zero values in vital signs represent unvalidated missing data placeholders and are prohibited."
                        ),
                    )
                )

    return violations


def _check_physiological_ranges(df: pd.DataFrame) -> List[ValidationViolation]:
    """Enforces strict clinical physiological boundaries."""
    violations: List[ValidationViolation] = []

    for col, (min_val, max_val) in PHYSIOLOGICAL_RANGES.items():
        if col not in df.columns:
            continue

        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        out_of_bounds = (numeric_vals < min_val) | (numeric_vals > max_val)
        if out_of_bounds.any():
            first_idx = int(df.index[out_of_bounds][0])
            bad_value = float(numeric_vals.iloc[first_idx]) if not np.isnan(numeric_vals.iloc[first_idx]) else df[col].iloc[first_idx]
            violations.append(
                ValidationViolation(
                    violation_type="PHYSIOLOGICAL_RANGE_VIOLATION",
                    column=col,
                    row_index=first_idx,
                    invalid_value=bad_value,
                    message=(
                        f"Value {bad_value} in column '{col}' (row {first_idx}) is outside valid physiological bounds "
                        f"[{min_val}, {max_val}]."
                    ),
                )
            )

    # Hemodynamic constraint: systolic BP must strictly exceed diastolic BP
    if "systolic_bp" in df.columns and "diastolic_bp" in df.columns:
        sys_vals = pd.to_numeric(df["systolic_bp"], errors="coerce")
        dia_vals = pd.to_numeric(df["diastolic_bp"], errors="coerce")
        inversion_mask = sys_vals <= dia_vals
        if inversion_mask.any():
            first_inv_idx = int(df.index[inversion_mask][0])
            s_val = float(sys_vals.iloc[first_inv_idx])
            d_val = float(dia_vals.iloc[first_inv_idx])
            violations.append(
                ValidationViolation(
                    violation_type="HEMODYNAMIC_INVERSION",
                    column="systolic_bp",
                    row_index=first_inv_idx,
                    invalid_value=f"sys={s_val}, dia={d_val}",
                    message=(
                        f"Physiological hemodynamics inverted at row {first_inv_idx}: "
                        f"Systolic BP ({s_val}) <= Diastolic BP ({d_val}). Pulse pressure must be strictly positive."
                    ),
                )
            )

    return violations


def _check_duplicate_records(df: pd.DataFrame) -> List[ValidationViolation]:
    """Detects exact duplicate observation rows."""
    violations: List[ValidationViolation] = []
    dup_mask = df.duplicated(keep="first")
    if dup_mask.any():
        first_dup_idx = int(df.index[dup_mask][0])
        count = int(dup_mask.sum())
        violations.append(
            ValidationViolation(
                violation_type="DUPLICATE_ROWS_DETECTED",
                column=None,
                row_index=first_dup_idx,
                invalid_value=count,
                message=f"Dataset contains {count} exact duplicate row(s), first detected at index {first_dup_idx}.",
            )
        )
    return violations


def validate_triage_dataframe(
    df: pd.DataFrame,
    required_columns: Optional[List[str]] = None,
    allow_empty: bool = False,
) -> Dict[str, Any]:
    """Executes full fail-closed clinical data governance validation on a DataFrame.

    Raises:
        ClinicalDataValidationError: if any schema, physiological, or governance rule fails.
    """
    if df.empty and not allow_empty:
        raise ClinicalDataValidationError(
            "Empty dataframe rejected: cohort contains zero patient records.",
            [ValidationViolation("EMPTY_DATASET", None, None, 0, "Dataset contains 0 rows.")],
        )

    violations: List[ValidationViolation] = []
    target_required = required_columns if required_columns is not None else REQUIRED_TRIAGE_COLUMNS

    # 1. Schema check: all required columns must exist
    missing_cols = [c for c in target_required if c not in df.columns]
    for missing in missing_cols:
        violations.append(
            ValidationViolation(
                violation_type="MISSING_REQUIRED_COLUMN",
                column=missing,
                row_index=None,
                invalid_value=None,
                message=f"Required clinical column '{missing}' is missing from dataset schema.",
            )
        )

    # 2. Forbidden columns check (leakage and PHI prevention)
    violations.extend(_find_forbidden_columns(list(df.columns)))

    # 3. Missing values & sentinel zero check
    violations.extend(_check_missing_and_sentinel_values(df, target_required))

    # 4. Physiological range & hemodynamic check
    violations.extend(_check_physiological_ranges(df))

    # 5. Duplicate row check
    violations.extend(_check_duplicate_records(df))

    if violations:
        summary_lines = [f"- [{v.violation_type}] {v.message}" for v in violations[:10]]
        if len(violations) > 10:
            summary_lines.append(f"... and {len(violations) - 10} more violation(s).")
        raise ClinicalDataValidationError(
            f"Cohort failed fail-closed clinical governance validation with {len(violations)} violation(s):\n"
            + "\n".join(summary_lines),
            violations=violations,
        )

    return {
        "status": "PASSED",
        "verified_rows": len(df),
        "verified_columns": len(df.columns),
        "violations_count": 0,
    }

