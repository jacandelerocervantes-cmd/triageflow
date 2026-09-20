"""Data governance package for clinical triage AI cohorts.

Implements versioned cohort manifests, fail-closed data validators,
and patient-grouped split isolation to ensure regulatory compliance with
EU AI Act Art. 10 and GDPR Art. 9.
"""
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
from core.data_governance.splits import (
    DataLeakageError,
    SplitValidationError,
    center_grouped_split,
    patient_grouped_split,
    temporal_split,
    validate_no_patient_leakage,
    verify_split_isolation,
)
from core.data_governance.validators import (
    FORBIDDEN_TRIAGE_COLUMNS,
    PHYSIOLOGICAL_RANGES,
    REQUIRED_TRIAGE_COLUMNS,
    SENTINEL_ZERO_COLUMNS,
    ClinicalDataValidationError,
    ValidationViolation,
    validate_triage_dataframe,
)

__all__ = [
    "PromotionZone",
    "DataType",
    "GroupIdentifierRole",
    "PHIAssessmentStatus",
    "PermittedUse",
    "CohortManifest",
    "compute_file_sha256",
    "verify_file_integrity",
    "REQUIRED_TRIAGE_COLUMNS",
    "PHYSIOLOGICAL_RANGES",
    "SENTINEL_ZERO_COLUMNS",
    "FORBIDDEN_TRIAGE_COLUMNS",
    "ValidationViolation",
    "ClinicalDataValidationError",
    "validate_triage_dataframe",
    "DataLeakageError",
    "SplitValidationError",
    "validate_no_patient_leakage",
    "verify_split_isolation",
    "patient_grouped_split",
    "center_grouped_split",
    "temporal_split",
]
