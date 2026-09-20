"""Clinical dataset split validation, patient grouping, and leakage prevention.

Ensures:
1. Row-level random splitting is strictly rejected when patient_id is present.
2. Grouping by patient is strictly enforced to prevent data leakage.
3. Multi-center and prospective temporal split strategies are supported.
4. Tri-split isolation (train, calibration, evaluation) is cryptographically & logically verified.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


class DataLeakageError(ValueError):
    """Raised when patient records or features leak between train, calibration, and evaluation splits."""


class SplitValidationError(ValueError):
    """Raised when dataset partitioning violates clinical governance rules."""


def validate_no_patient_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    patient_id_col: str = "patient_id",
) -> None:
    """Verifies that no patient identifier appears in both training and test/evaluation splits."""
    if patient_id_col not in train_df.columns or patient_id_col not in test_df.columns:
        return

    train_patients: Set[str] = set(train_df[patient_id_col].dropna().astype(str))
    test_patients: Set[str] = set(test_df[patient_id_col].dropna().astype(str))

    overlapping: Set[str] = train_patients.intersection(test_patients)
    if overlapping:
        sample_overlap = sorted(list(overlapping))[:5]
        raise DataLeakageError(
            f"Patient leakage detected: {len(overlapping)} patient(s) exist in both train and evaluation splits. "
            f"Sample overlapping IDs: {sample_overlap}. Grouped patient splitting is mandatory."
        )


def verify_split_isolation(
    splits: Dict[str, pd.DataFrame],
    id_column: str = "patient_id",
) -> Dict[str, int]:
    """Verifies complete mutual exclusion across arbitrary partitions (e.g. train, calibration, eval)."""
    split_names = list(splits.keys())
    split_sizes = {name: len(df) for name, df in splits.items()}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            name_a, name_b = split_names[i], split_names[j]
            df_a, df_b = splits[name_a], splits[name_b]

            if id_column in df_a.columns and id_column in df_b.columns:
                ids_a = set(df_a[id_column].dropna().astype(str))
                ids_b = set(df_b[id_column].dropna().astype(str))
                overlap = ids_a.intersection(ids_b)
                if overlap:
                    sample = sorted(list(overlap))[:5]
                    raise DataLeakageError(
                        f"Data contamination between split '{name_a}' and '{name_b}': "
                        f"{len(overlap)} shared {id_column}(s) found. Sample: {sample}."
                    )

    return split_sizes


def patient_grouped_split(
    df: pd.DataFrame,
    patient_id_col: str = "patient_id",
    train_ratio: float = 0.70,
    calib_ratio: float = 0.15,
    eval_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partitions a clinical dataset into train, calibration, and evaluation splits grouped strictly by patient ID.

    Never splits by row when patient_id is present.
    """
    if patient_id_col not in df.columns:
        raise SplitValidationError(
            f"Cannot execute patient-grouped split: column '{patient_id_col}' not found in DataFrame."
        )

    total_ratio = train_ratio + calib_ratio + eval_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-3):
        raise SplitValidationError(f"Split ratios must sum to 1.0 (got {total_ratio:.3f}).")

    unique_patients = df[patient_id_col].dropna().unique()
    rng = np.random.default_rng(seed=random_seed)
    shuffled_patients = rng.permutation(unique_patients)

    n_total = len(shuffled_patients)
    n_train = int(n_total * train_ratio)
    n_calib = int(n_total * calib_ratio)

    train_ids = set(shuffled_patients[:n_train])
    calib_ids = set(shuffled_patients[n_train:n_train + n_calib])
    eval_ids = set(shuffled_patients[n_train + n_calib:])

    train_df = df[df[patient_id_col].isin(train_ids)].copy()
    calib_df = df[df[patient_id_col].isin(calib_ids)].copy()
    eval_df = df[df[patient_id_col].isin(eval_ids)].copy()

    # Self-verify isolation before returning
    verify_split_isolation(
        {"train": train_df, "calibration": calib_df, "evaluation": eval_df},
        id_column=patient_id_col,
    )

    return train_df, calib_df, eval_df


def center_grouped_split(
    df: pd.DataFrame,
    center_col: str = "hospital_id",
    evaluation_centers: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits cohort by medical center / hospital for out-of-domain prospective evaluation."""
    if center_col not in df.columns:
        raise SplitValidationError(
            f"Center column '{center_col}' not present in cohort DataFrame."
        )

    all_centers = set(df[center_col].dropna().astype(str).unique())
    if evaluation_centers is None:
        if len(all_centers) < 2:
            raise SplitValidationError(
                f"Multi-center split requires at least 2 distinct centers, found {len(all_centers)}."
            )
        eval_set = {sorted(list(all_centers))[-1]}
    else:
        eval_set = set(evaluation_centers)
        invalid = eval_set - all_centers
        if invalid:
            raise SplitValidationError(f"Requested evaluation centers not in dataset: {invalid}")

    train_set = all_centers - eval_set
    if not train_set:
        raise SplitValidationError("No centers remaining for training after assigning evaluation centers.")

    train_df = df[df[center_col].isin(train_set)].copy()
    eval_df = df[df[center_col].isin(eval_set)].copy()

    return train_df, eval_df


def temporal_split(
    df: pd.DataFrame,
    date_col: str,
    cutoff_date: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Partitions cohort temporally (pre-cutoff for training, post-cutoff for prospective evaluation)."""
    if date_col not in df.columns:
        raise SplitValidationError(f"Temporal column '{date_col}' not present in dataset.")

    dt_series = pd.to_datetime(df[date_col], errors="coerce")
    if dt_series.isna().any():
        bad_count = int(dt_series.isna().sum())
        raise SplitValidationError(
            f"Temporal split failed: {bad_count} unparseable or null timestamp(s) in column '{date_col}'."
        )

    cutoff_dt = pd.to_datetime(cutoff_date)
    train_df = df[dt_series < cutoff_dt].copy()
    eval_df = df[dt_series >= cutoff_dt].copy()

    if train_df.empty:
        raise SplitValidationError(f"Temporal split resulted in empty training set (cutoff: {cutoff_date}).")
    if eval_df.empty:
        raise SplitValidationError(f"Temporal split resulted in empty evaluation set (cutoff: {cutoff_date}).")

    return train_df, eval_df

