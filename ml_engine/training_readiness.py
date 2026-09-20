"""Readiness and split lineage contracts for Phase 3A."""
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml_engine.training_config import SplitStrategy


class TrainingReadinessStatus(str, Enum):
    """Pipeline readiness gate result."""

    READY = "READY"
    BLOCKED = "BLOCKED"


class DatasetTrainingReadiness(BaseModel):
    """Immutable result of Phase 3A source-data governance gates."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    status: TrainingReadinessStatus
    dataset_path: str
    sha256_fingerprint: Optional[str] = None
    manifest_name: Optional[str] = None
    manifest_version: Optional[str] = None
    synthetic_provenance_verified: bool = False
    training_use_authorized: bool = False
    group_identifier_verified: bool = False
    integrity_verified: bool = False
    approved_features_present: bool = False
    label_column_verified: bool = False
    forbidden_columns_absent: bool = False
    row_count: Optional[int] = Field(default=None, ge=0)
    blocking_reasons: Tuple[str, ...] = ()
    checked_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DatasetSplitManifest(BaseModel):
    """Immutable non-PHI lineage record for synthetic-group split assignments."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    split_strategy: SplitStrategy
    deterministic_seed: int = Field(ge=0)
    total_records: int = Field(ge=0)
    unique_record_ids: int = Field(ge=0, description="Unique declared synthetic group identifiers")
    train_record_count: int = Field(ge=0)
    validation_record_count: int = Field(ge=0)
    holdout_test_record_count: int = Field(ge=0)
    train_label_distribution: Tuple[Tuple[int, int], ...] = ()
    validation_label_distribution: Tuple[Tuple[int, int], ...] = ()
    holdout_label_distribution: Tuple[Tuple[int, int], ...] = ()
    patient_overlap_verified_absent: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def validate_split_totals_consistent(self) -> "DatasetSplitManifest":
        assigned = self.train_record_count + self.validation_record_count + self.holdout_test_record_count
        if assigned != self.total_records:
            raise ValueError(
                f"Split totals ({assigned}) do not match total_records ({self.total_records}). "
                "Every record must be assigned to exactly one split."
            )
        return self
