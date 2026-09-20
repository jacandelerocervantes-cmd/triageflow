"""Versioned cohort manifests and promotion lifecycle management.

Complies with AGENTS.md §1 (layer independence), EU AI Act Art. 10 (data governance),
and GDPR Art. 9 (special category health data protection).
"""
import hashlib
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field


class PromotionZone(str, Enum):
    """Data promotion zones across the clinical data governance lifecycle."""

    QUARANTINE = "quarantine"
    RAW = "raw"
    CURATED = "curated"
    TRAINING = "training"
    EVALUATION = "evaluation"


class DataType(str, Enum):
    """Classification of data origin and modality."""

    SYNTHETIC = "synthetic"
    ANONYMIZED_CLINICAL = "anonymized_clinical"
    BENCHMARK = "benchmark"
    ADVERSARIAL = "adversarial"
    CALIBRATION = "calibration"


class PHIAssessmentStatus(str, Enum):
    """Status of Protected Health Information (PHI) screening."""

    PASSED_NO_PHI = "passed_no_phi"
    PENDING_REVIEW = "pending_review"
    PHI_DETECTED = "phi_detected"
    PSEUDONYMIZED = "pseudonymized"


class PermittedUse(str, Enum):
    """Legally and clinically permitted use cases for the dataset."""

    MODEL_TRAINING = "model_training"
    MODEL_EVALUATION = "model_evaluation"
    SAFETY_CALIBRATION = "safety_calibration"
    CLINICAL_AUDITING = "clinical_auditing"
    ADVERSARIAL_TESTING = "adversarial_testing"


class GroupIdentifierRole(str, Enum):
    """Declared semantic role of a non-feature grouping identifier."""

    SYNTHETIC_SUBJECT_OR_GROUP = "synthetic_subject_or_group"


def compute_file_sha256(filepath: str | Path, block_size: int = 65536) -> str:
    """Computes the cryptographic SHA-256 digest of a target file."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Target dataset file does not exist: {filepath}")

    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            hasher.update(block)
    return hasher.hexdigest()


def verify_file_integrity(
    filepath: str | Path,
    expected_hash: str,
    expected_size_bytes: Optional[int] = None,
) -> bool:
    """Verifies that a file matches its declared SHA-256 hash and size."""
    path = Path(filepath)
    if not path.is_file():
        return False
    if expected_size_bytes is not None and path.stat().st_size != expected_size_bytes:
        return False
    return compute_file_sha256(path).lower() == expected_hash.lower()


class CohortManifest(BaseModel):
    """Immutable versioned manifest defining metadata, governance, and audit trails for clinical cohorts."""

    name: str = Field(description="Unique identifier name for the cohort")
    version: str = Field(description="Semantic version string, e.g. '1.0.0'")
    path: str = Field(description="Relative or canonical path to the dataset file")
    sha256_hash: str = Field(
        description="Cryptographic SHA-256 checksum (64 hex characters)",
        pattern=r"^[a-fA-F0-9]{64}$",
    )
    size_bytes: int = Field(ge=0, description="Exact file size in bytes")
    file_format: str = Field(description="Data serialization format, e.g. 'csv', 'parquet'")
    license: str = Field(description="Data usage license or institutional data use agreement")
    provenance: str = Field(description="Originating institution, hospital, or synthetic generator pipeline")
    data_type: DataType = Field(description="Category of data origin")
    phi_assessment_status: PHIAssessmentStatus = Field(description="Result of automated/manual PHI scan")
    permitted_uses: List[PermittedUse] = Field(
        default_factory=list,
        description="Authorized scopes of model operations",
    )
    responsible_steward: str = Field(description="Clinical or ML data steward accountable for dataset")
    promotion_zone: PromotionZone = Field(
        default=PromotionZone.QUARANTINE,
        description="Current promotion stage in the data lifecycle",
    )
    row_count: Optional[int] = Field(default=None, ge=0, description="Total verified patient observation rows")
    column_count: Optional[int] = Field(default=None, ge=1, description="Total number of attributes")
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO 8601 creation timestamp",
    )
    description: Optional[str] = Field(default=None, description="Clinical description of cohort inclusion criteria")
    group_identifier_column: Optional[str] = Field(
        default=None,
        description="Non-feature CSV column used only to keep declared synthetic groups together in splits",
    )
    group_identifier_role: Optional[GroupIdentifierRole] = Field(
        default=None,
        description="Explicit role of group_identifier_column; never inferred from its name",
    )

    def verify_integrity(self, base_dir: Optional[str | Path] = None) -> bool:
        """Verifies that the file at path matches sha256_hash and size_bytes."""
        target_path = Path(self.path)
        if base_dir and not target_path.is_absolute():
            target_path = Path(base_dir) / target_path
        return verify_file_integrity(target_path, self.sha256_hash, self.size_bytes)
