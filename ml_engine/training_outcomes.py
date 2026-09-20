"""Evaluation and preparation-result contracts for Phase 3A."""
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml_engine.training_config import ArtifactOutputContract, TrainingConfiguration
from ml_engine.training_readiness import DatasetSplitManifest, DatasetTrainingReadiness


class CalibrationStatus(str, Enum):
    """Conformal calibration readiness."""

    NOT_PERFORMED = "not_performed"
    READY_FOR_CALIBRATION = "ready_for_calibration"
    CALIBRATED = "calibrated"
    SKIPPED_INSUFFICIENT_DATA = "skipped_insufficient_data"


class EvaluationResult(BaseModel):
    """Immutable aggregate, non-PHI evaluation metrics contract."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    split_name: str
    n_samples: int = Field(ge=0)
    raw_accuracy: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    quadratic_weighted_kappa: Optional[float] = Field(default=None, ge=-1.0, le=1.0)
    macro_f1: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    under_triage_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    over_triage_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    confusion_matrix_rows: Tuple[Tuple[int, ...], ...] = ()
    calibration_status: CalibrationStatus = CalibrationStatus.NOT_PERFORMED
    explicit_limitations: Tuple[str, ...] = (
        "Synthetic dataset only. Not validated on real patients.",
        "Evaluation is not clinical approval.",
        "Conformal calibration has not been applied.",
        "Production deployment requires regulatory review.",
    )
    evaluated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TrainingResult(BaseModel):
    """Immutable result of a dry-run preparation; it contains no model artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    pipeline_version: str = "3a.1.0"
    configuration: TrainingConfiguration
    readiness: DatasetTrainingReadiness
    split_manifest: DatasetSplitManifest
    validation_metrics: Optional[EvaluationResult] = None
    artifact_output_contract: Optional[ArtifactOutputContract] = None
    artifact_written: bool = False
    explicit_limitations: Tuple[str, ...] = (
        "Model has not been validated on real emergency department patients.",
        "This result is not clinical approval, regulatory clearance, or deployment authorization.",
        "Conformal prediction calibration has not been performed.",
        "Fairness and bias audits have not been conducted.",
    )
    completed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def validate_no_artifact_without_contract(self) -> "TrainingResult":
        if self.artifact_written and self.artifact_output_contract is None:
            raise ValueError("artifact_written is True but no artifact_output_contract is present.")
        return self
