"""
Phase 3A deterministic data splitting for the authorized hackathon training dataset.

Wraps the existing core/data_governance split logic with Phase 3A-specific contracts:
- Groups by RECORD_ID_COLUMN (pseudonymized synthetic encounter identifier)
- Produces train / validation / holdout_test splits with zero patient overlap
- Returns an immutable DatasetSplitManifest capturing lineage and isolation status
- Never uses holdout data for feature selection, calibration, or model choice
"""
from typing import Tuple

import numpy as np
import pandas as pd

from core.data_governance.splits import (
    verify_split_isolation,
)
from ml_engine.training_contracts import (
    APPROVED_LABEL_COLUMN,
    RECORD_ID_COLUMN,
    DatasetSplitManifest,
    SplitStrategy,
    TrainingConfiguration,
)


class SplitGovernanceError(ValueError):
    """Raised when a Phase 3A split violates an isolation or governance requirement."""


def create_deterministic_splits(
    df: pd.DataFrame,
    config: TrainingConfiguration,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, DatasetSplitManifest]:
    """
    Partition the authorized dataset into train / validation / holdout_test splits.

    Grouping is by RECORD_ID_COLUMN to prevent cross-split leakage.
    Each record is assigned to exactly one split.
    The holdout_test split must remain untouched until final evaluation.

    Args:
        df: Prepared dataframe from load_authorized_dataset_copy().
        config: Frozen TrainingConfiguration with split ratios and seed.

    Returns:
        Tuple of (train_df, validation_df, holdout_test_df, DatasetSplitManifest).

    Raises:
        SplitGovernanceError: if RECORD_ID_COLUMN is absent, ratios don't sum to 1,
            or isolation verification fails.
        DataLeakageError: if cross-split patient overlap is detected.
    """
    if RECORD_ID_COLUMN not in df.columns:
        raise SplitGovernanceError(
            f"Record identifier column '{RECORD_ID_COLUMN}' is absent from the prepared "
            f"dataframe. Patient-grouped splitting cannot proceed without it."
        )

    total = config.train_ratio + config.validation_ratio + config.holdout_test_ratio
    if abs(total - 1.0) > 1e-6:
        raise SplitGovernanceError(
            f"Split ratios must sum to 1.0 (got {total:.6f})."
        )

    unique_ids = df[RECORD_ID_COLUMN].dropna().unique()
    n_total_ids = len(unique_ids)

    rng = np.random.default_rng(seed=config.deterministic_seed)
    shuffled = rng.permutation(unique_ids)

    n_train = int(n_total_ids * config.train_ratio)
    n_val = int(n_total_ids * config.validation_ratio)
    # holdout_test gets all remaining IDs (avoids rounding loss)

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train:n_train + n_val])
    holdout_ids = set(shuffled[n_train + n_val:])

    train_df = df[df[RECORD_ID_COLUMN].isin(train_ids)].copy()
    val_df = df[df[RECORD_ID_COLUMN].isin(val_ids)].copy()
    holdout_df = df[df[RECORD_ID_COLUMN].isin(holdout_ids)].copy()

    # Verify mutual exclusion using existing governance contract
    verify_split_isolation(
        {
            "train": train_df,
            "validation": val_df,
            "holdout_test": holdout_df,
        },
        id_column=RECORD_ID_COLUMN,
    )

    # Verify totals
    assigned = len(train_df) + len(val_df) + len(holdout_df)
    if assigned != len(df):
        raise SplitGovernanceError(
            f"Split assigned {assigned} records but total dataframe has {len(df)} rows. "
            f"Every record must appear in exactly one split."
        )

    # Build label distributions (non-PHI counts only)
    def _label_dist(split_df: pd.DataFrame) -> Tuple[Tuple[int, int], ...]:
        if APPROVED_LABEL_COLUMN not in split_df.columns:
            return ()
        counts = split_df[APPROVED_LABEL_COLUMN].astype(int).value_counts().sort_index()
        return tuple((int(label), int(count)) for label, count in counts.items())

    manifest = DatasetSplitManifest(
        split_strategy=SplitStrategy.PATIENT_GROUPED,
        deterministic_seed=config.deterministic_seed,
        total_records=len(df),
        unique_record_ids=n_total_ids,
        train_record_count=len(train_df),
        validation_record_count=len(val_df),
        holdout_test_record_count=len(holdout_df),
        train_label_distribution=_label_dist(train_df),
        validation_label_distribution=_label_dist(val_df),
        holdout_label_distribution=_label_dist(holdout_df),
        patient_overlap_verified_absent=True,
    )

    return train_df, val_df, holdout_df, manifest

