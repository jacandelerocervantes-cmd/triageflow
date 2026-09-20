"""
Phase 3A training pipeline contracts package.

Re-exports typed, immutable contracts for training configuration,
dataset readiness, split manifests, and evaluation results.
All models enforce zero-PHI, local execution, and fail-closed validation.
"""
from ml_engine.training_config import (
    ALLOWED_ARTIFACT_FILENAMES,
    APPROVED_ESTIMATOR_CLASS,
    APPROVED_FEATURE_COLUMNS,
    APPROVED_LABEL_COLUMN,
    AUTHORIZED_PHASE3_DATASET_PATH,
    EXCLUDED_CSV_COLUMNS,
    PERMITTED_NON_FEATURE_SOURCE_COLUMNS,
    PROTECTED_DATA_ROOT,
    RECORD_ID_COLUMN,
    VALID_ESI_LABEL_VALUES,
    ArtifactOutputContract,
    SplitStrategy,
    TrainingConfiguration,
)
from ml_engine.training_results import (
    CalibrationStatus,
    DatasetSplitManifest,
    DatasetTrainingReadiness,
    EvaluationResult,
    TrainingReadinessStatus,
    TrainingResult,
)

__all__ = [
    "ALLOWED_ARTIFACT_FILENAMES",
    "APPROVED_ESTIMATOR_CLASS",
    "APPROVED_FEATURE_COLUMNS",
    "APPROVED_LABEL_COLUMN",
    "AUTHORIZED_PHASE3_DATASET_PATH",
    "EXCLUDED_CSV_COLUMNS",
    "PERMITTED_NON_FEATURE_SOURCE_COLUMNS",
    "PROTECTED_DATA_ROOT",
    "RECORD_ID_COLUMN",
    "VALID_ESI_LABEL_VALUES",
    "ArtifactOutputContract",
    "CalibrationStatus",
    "DatasetSplitManifest",
    "DatasetTrainingReadiness",
    "EvaluationResult",
    "SplitStrategy",
    "TrainingConfiguration",
    "TrainingReadinessStatus",
    "TrainingResult",
]
