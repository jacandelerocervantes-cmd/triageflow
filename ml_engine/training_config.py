"""
Phase 3A training configuration and artifact output contracts.

Defines immutable typed contracts and constants for training setup,
including deterministic seeds, approved features, and artifact output paths.
"""
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import FrozenSet, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Canonical absolute path to the only authorized Phase 3 source dataset.
AUTHORIZED_PHASE3_DATASET_PATH: str = (
    r"C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant"
    r"\AI CLINICAL TRIAGE\data\synthetic_esi_triage.csv"
)

#: Approved feature columns from the authorized dataset (excludes label, IDs, forbidden cols).
APPROVED_FEATURE_COLUMNS: FrozenSet[str] = frozenset({
    "age",
    "sex",
    "chief_complaint",
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "respiratory_rate",
    "spo2",
    "temperature_c",
    "pain_score",
    "consciousness",
    # Derived hemodynamic features computed locally without imputation
    "shock_index",
    "mean_arterial_pressure",
    "pulse_pressure",
    "qsofa_score",
    "is_hypoxic",
    "is_hypotensive",
    "is_tachycardic",
    "is_febrile",
    "altered_consciousness",
})

#: The single approved label column for Phase 3 training.
APPROVED_LABEL_COLUMN: str = "esi_level"

#: Valid ESI label integer values (1 = most urgent, 5 = least urgent).
VALID_ESI_LABEL_VALUES: FrozenSet[int] = frozenset({1, 2, 3, 4, 5})

#: Manifest-declared synthetic grouping column; never a patient identity claim.
RECORD_ID_COLUMN: str = "record_id"

#: Authorized source metadata. These columns may be present in the immutable CSV,
#: but are never model features. ``record_id`` is retained for splitting only.
PERMITTED_NON_FEATURE_SOURCE_COLUMNS: FrozenSet[str] = frozenset({
    "arrival_hour",
    "triage_note",
    "esi_label",
    "is_synthetic",
    RECORD_ID_COLUMN,
})

#: Backward-compatible name for columns excluded from X, not from the source CSV.
EXCLUDED_CSV_COLUMNS: FrozenSet[str] = PERMITTED_NON_FEATURE_SOURCE_COLUMNS

#: Protected data root prefix — output artifacts must never be placed here.
PROTECTED_DATA_ROOT: str = "data"

#: Only this estimator class name is accepted.
APPROVED_ESTIMATOR_CLASS: str = "ExplainableBoostingClassifier"

#: The complete future artifact allow-list. Artifact payloads must never contain
#: source rows, synthetic group identifiers, free text, or raw feature values.
ALLOWED_ARTIFACT_FILENAMES: FrozenSet[str] = frozenset({
    "ebm_model.joblib",
    "training_configuration.json",
    "manifest_fingerprint.json",
    "dataset_split_manifest.json",
    "aggregate_evaluation.json",
    "model_card.md",
})


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SplitStrategy(str, Enum):
    """Synthetic-group isolation split strategy."""
    PATIENT_GROUPED = "patient_grouped"


# ---------------------------------------------------------------------------
# TrainingConfiguration
# ---------------------------------------------------------------------------

class TrainingConfiguration(BaseModel):
    """
    Immutable, typed training configuration contract.

    Captures all parameters required to reproduce a deterministic training run.
    Does not contain clinical thresholds, ESI policies, or treatment parameters.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    config_version: str = Field(
        default="3a.1.0",
        description="Semantic version of this training configuration schema"
    )
    deterministic_seed: int = Field(
        default=42,
        ge=0,
        description="Global random seed for fully deterministic reproducibility"
    )
    source_dataset_path: str = Field(
        ...,
        description="Absolute path to the authorized source dataset"
    )
    approved_feature_columns: Tuple[str, ...] = Field(
        default_factory=lambda: tuple(sorted(APPROVED_FEATURE_COLUMNS)),
        description="Approved feature columns from the authorized manifest"
    )
    label_column: str = Field(
        default=APPROVED_LABEL_COLUMN,
        description="Approved label column name"
    )
    record_id_column: str = Field(
        default=RECORD_ID_COLUMN,
        description="Manifest-declared synthetic grouping column; excluded from model features"
    )
    split_strategy: SplitStrategy = Field(
        default=SplitStrategy.PATIENT_GROUPED,
        description="Patient-isolation split strategy"
    )
    train_ratio: float = Field(
        default=0.70,
        gt=0.0,
        lt=1.0,
        description="Proportion of records assigned to the training split"
    )
    validation_ratio: float = Field(
        default=0.15,
        gt=0.0,
        lt=1.0,
        description="Proportion of records assigned to the validation split"
    )
    holdout_test_ratio: float = Field(
        default=0.15,
        gt=0.0,
        lt=1.0,
        description="Proportion of records assigned to the untouched holdout test split"
    )
    estimator_class: str = Field(
        default=APPROVED_ESTIMATOR_CLASS,
        description="Fully qualified estimator class name; only EBM is approved"
    )
    max_bins: int = Field(
        default=128,
        ge=4,
        le=512,
        description="EBM histogram bins per feature"
    )
    interactions: int = Field(
        default=0,
        ge=0,
        description="EBM pairwise interactions (0 = purely additive, maximum transparency)"
    )
    outer_bags: int = Field(
        default=8,
        ge=1,
        description="EBM outer bagging rounds"
    )
    inner_bags: int = Field(
        default=0,
        ge=0,
        description="EBM inner bagging rounds"
    )
    cost_weights: Tuple[Tuple[int, float], ...] = Field(
        default=((1, 4.0), (2, 2.2), (3, 1.0), (4, 1.3), (5, 3.5)),
        description="Asymmetric cost weights per ESI class (under-triage penalty)"
    )
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 creation timestamp"
    )

    @field_validator("source_dataset_path")
    @classmethod
    def validate_source_is_authorized(cls, value: str) -> str:
        """Reject any source path that does not resolve to the authorized dataset."""
        resolved = str(Path(value).resolve())
        authorized = str(Path(AUTHORIZED_PHASE3_DATASET_PATH).resolve())
        if resolved != authorized:
            raise ValueError(
                f"Source dataset path '{value}' is not the authorized Phase 3 dataset. "
                f"Only '{AUTHORIZED_PHASE3_DATASET_PATH}' is permitted."
            )
        return value

    @field_validator("estimator_class")
    @classmethod
    def validate_estimator_is_ebm(cls, value: str) -> str:
        """Reject any estimator that is not the approved ExplainableBoostingClassifier."""
        if value != APPROVED_ESTIMATOR_CLASS:
            raise ValueError(
                f"Estimator '{value}' is not approved. "
                f"Only '{APPROVED_ESTIMATOR_CLASS}' is permitted for Phase 3 training."
            )
        return value

    @field_validator("approved_feature_columns")
    @classmethod
    def validate_feature_contract(cls, value: Tuple[str, ...]) -> Tuple[str, ...]:
        """Keep the immutable configuration aligned with the approved feature contract."""
        if tuple(sorted(value)) != tuple(sorted(APPROVED_FEATURE_COLUMNS)):
            raise ValueError("Training configuration feature columns must match the approved Phase 3 contract.")
        return value

    @field_validator("label_column")
    @classmethod
    def validate_label_contract(cls, value: str) -> str:
        """Reject substitute labels, including outcome or post-triage columns."""
        if value != APPROVED_LABEL_COLUMN:
            raise ValueError(f"Only approved label column '{APPROVED_LABEL_COLUMN}' is permitted.")
        return value

    @field_validator("record_id_column")
    @classmethod
    def validate_group_contract(cls, value: str) -> str:
        """Keep the synthetic grouping declaration distinct from model features."""
        if value != RECORD_ID_COLUMN:
            raise ValueError(f"Only declared synthetic group column '{RECORD_ID_COLUMN}' is permitted.")
        return value

    @model_validator(mode="after")
    def validate_split_ratios_sum_to_one(self) -> "TrainingConfiguration":
        total = self.train_ratio + self.validation_ratio + self.holdout_test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum exactly to 1.0 (got {total:.6f}). "
                f"Adjust train_ratio, validation_ratio, or holdout_test_ratio."
            )
        return self


# ---------------------------------------------------------------------------
# ArtifactOutputContract
# ---------------------------------------------------------------------------

class ArtifactOutputContract(BaseModel):
    """
    Typed contract governing where training artifacts may be written.

    Enforces that no artifact is placed inside data/ or at the source CSV path.
    Callers must supply an explicit output directory. Overwriting is rejected by default.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    output_directory: str = Field(
        ...,
        description="Caller-supplied directory for training artifacts; must not be inside data/"
    )
    allow_overwrite: bool = Field(
        default=False,
        description="If False, writing to an existing artifact path raises an error"
    )

    @field_validator("output_directory")
    @classmethod
    def validate_output_not_in_protected_paths(cls, value: str) -> str:
        resolved = Path(value).resolve()
        source_csv = Path(AUTHORIZED_PHASE3_DATASET_PATH).resolve()

        # Reject if the output directory is or is inside data/
        try:
            resolved.relative_to(source_csv.parent)
            raise ValueError(
                f"Output directory '{value}' is inside the protected data/ directory. "
                f"Training artifacts must never be written to data/."
            )
        except ValueError as exc:
            if "inside the protected data" in str(exc):
                raise
        # Also reject if output IS the source CSV itself
        if resolved == source_csv:
            raise ValueError(
                f"Output directory '{value}' resolves to the source CSV path. "
                f"Training artifacts must never overwrite the source dataset."
            )
        # Reject paths whose string representation contains the data/ segment
        parts = resolved.parts
        if PROTECTED_DATA_ROOT in parts:
            raise ValueError(
                f"Output directory '{value}' contains a 'data/' path segment. "
                f"Training artifacts must be written outside the data/ directory."
            )
        return value

    @model_validator(mode="after")
    def validate_existing_directory_is_opt_in(self) -> "ArtifactOutputContract":
        """Reject non-empty destinations unless overwriting was explicitly approved."""
        output_path = Path(self.output_directory)
        if output_path.exists() and not output_path.is_dir():
            raise ValueError("Artifact output path must be a directory.")
        if output_path.exists() and any(output_path.iterdir()) and not self.allow_overwrite:
            raise ValueError(
                "Artifact output directory is non-empty. Explicit allow_overwrite=True is required."
            )
        return self
