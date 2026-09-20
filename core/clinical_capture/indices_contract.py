"""
Clinical Risk Index Availability Contracts (NEWS2, qSOFA, ROX, PEWS).
Strictly implements availability contracts and pre-condition validation.
Does NOT compute scores, impute missing values, or apply clinical thresholds.
Enforces canonical value integrity checks against client manipulation.
"""
import math
from enum import Enum
from typing import List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from core.clinical_capture.models import (
    ClinicalCaptureMDS,
    SupplementalOxygenType,
    VitalObservation,
    VitalSignQuality,
)


def _is_observation_trusted(obs: VitalObservation) -> bool:
    """Verifies that an observation has not been tampered with and is clinically verified."""
    if obs.quality != VitalSignQuality.VERIFIED_CLINICAL:
        return False
    if obs.canonical_value is None or math.isnan(obs.canonical_value) or math.isinf(obs.canonical_value):
        return False
    if not obs.original_value or not obs.original_value.strip():
        return False
    if "," in obs.original_value:
        return False
    try:
        parsed = float(obs.original_value.strip())
    except (ValueError, TypeError):
        return False
    if math.isnan(parsed) or math.isinf(parsed):
        return False
    if abs(obs.canonical_value - parsed) > 1e-4:
        return False
    return True


class IndexAvailabilityStatus(str, Enum):
    """Availability status for clinical early warning and risk scores."""
    COMPUTABLE = "computable"
    NOT_COMPUTABLE = "not_computable"


class IndexAvailabilityResult(BaseModel):
    """Result of index availability evaluation without computing clinical score."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    index_name: str = Field(..., description="Name of clinical score (e.g. NEWS2, qSOFA, ROX, PEWS)")
    status: IndexAvailabilityStatus = Field(..., description="COMPUTABLE or NOT_COMPUTABLE")
    required_variables: Tuple[str, ...] = Field(..., description="Full tuple of required variables for index")
    missing_or_invalid_variables: Tuple[str, ...] = Field(
        default_factory=tuple,
        description="Variables that are absent, unverified, expired, or have uncertain units"
    )
    reason: Optional[str] = Field(
        default=None,
        description="Detailed explanation of availability evaluation"
    )

    @property
    def is_computable(self) -> bool:
        """True if and only if status is strictly COMPUTABLE."""
        return self.status == IndexAvailabilityStatus.COMPUTABLE


class ClinicalIndicesAvailabilityContract:
    """
    Formal availability contract engine for ED triage composite indices.
    Enforces strict zero-imputation policy:
    - Never imputes normal/median values for absent vitals.
    - NEWS2 strictly requires verified supplemental oxygen support metadata.
    - Strictly rejects untrusted or manipulated canonical_value inputs.
    """

    @staticmethod
    def evaluate_news2_availability(mds: ClinicalCaptureMDS) -> IndexAvailabilityResult:
        """
        Evaluates availability for NEWS2 (Adults >= 16y).
        Required: age >= 16, respiratory_rate, spo2, supplemental_oxygen (explicit),
                  systolic_bp, heart_rate, consciousness, temperature.
        """
        required = (
            "age >= 16",
            "respiratory_rate",
            "spo2",
            "supplemental_oxygen",
            "systolic_bp",
            "heart_rate",
            "consciousness",
            "temperature",
        )
        missing: List[str] = []

        if mds.age_years < 16.0:
            missing.append("age >= 16 (patient is pediatric, requires PEWS instead)")

        if not _is_observation_trusted(mds.respiratory_rate):
            missing.append("respiratory_rate")

        if not _is_observation_trusted(mds.spo2):
            missing.append("spo2")

        if (
            mds.supplemental_oxygen.quality != VitalSignQuality.VERIFIED_CLINICAL
            or mds.supplemental_oxygen.oxygen_therapy_type == SupplementalOxygenType.UNKNOWN
        ):
            missing.append("supplemental_oxygen (explicit respiratory support required)")

        if not _is_observation_trusted(mds.systolic_bp):
            missing.append("systolic_bp")

        if not _is_observation_trusted(mds.heart_rate):
            missing.append("heart_rate")

        if mds.consciousness.quality != VitalSignQuality.VERIFIED_CLINICAL:
            missing.append("consciousness")

        if not _is_observation_trusted(mds.temperature):
            missing.append("temperature")

        if missing:
            return IndexAvailabilityResult(
                index_name="NEWS2",
                status=IndexAvailabilityStatus.NOT_COMPUTABLE,
                required_variables=required,
                missing_or_invalid_variables=tuple(missing),
                reason=f"NEWS2 is not computable due to {len(missing)} missing or unverified parameter(s).",
            )

        return IndexAvailabilityResult(
            index_name="NEWS2",
            status=IndexAvailabilityStatus.COMPUTABLE,
            required_variables=required,
            missing_or_invalid_variables=(),
            reason="All required parameters and oxygen metadata are verified and valid.",
        )

    @staticmethod
    def evaluate_qsofa_availability(mds: ClinicalCaptureMDS) -> IndexAvailabilityResult:
        """
        Evaluates availability for qSOFA sepsis screening.
        Required: respiratory_rate, systolic_bp, consciousness.
        """
        required = ("respiratory_rate", "systolic_bp", "consciousness")
        missing: List[str] = []

        if not _is_observation_trusted(mds.respiratory_rate):
            missing.append("respiratory_rate")

        if not _is_observation_trusted(mds.systolic_bp):
            missing.append("systolic_bp")

        if mds.consciousness.quality != VitalSignQuality.VERIFIED_CLINICAL:
            missing.append("consciousness")

        if missing:
            return IndexAvailabilityResult(
                index_name="qSOFA",
                status=IndexAvailabilityStatus.NOT_COMPUTABLE,
                required_variables=required,
                missing_or_invalid_variables=tuple(missing),
                reason=f"qSOFA is not computable: missing {missing}.",
            )

        return IndexAvailabilityResult(
            index_name="qSOFA",
            status=IndexAvailabilityStatus.COMPUTABLE,
            required_variables=required,
            missing_or_invalid_variables=(),
            reason="All 3 qSOFA components are verified.",
        )

    @staticmethod
    def evaluate_rox_availability(mds: ClinicalCaptureMDS) -> IndexAvailabilityResult:
        """
        Evaluates availability for ROX Index (SpO2 / FiO2 / RR).
        Required: spo2, supplemental_oxygen (fio2_fraction), respiratory_rate.
        """
        required = ("spo2", "fio2_fraction", "respiratory_rate")
        missing: List[str] = []

        if not _is_observation_trusted(mds.spo2):
            missing.append("spo2")

        if not _is_observation_trusted(mds.respiratory_rate):
            missing.append("respiratory_rate")

        if (
            mds.supplemental_oxygen.quality != VitalSignQuality.VERIFIED_CLINICAL
            or (mds.supplemental_oxygen.is_on_supplemental_oxygen and mds.supplemental_oxygen.fio2_fraction is None)
        ):
            missing.append("fio2_fraction")

        if missing:
            return IndexAvailabilityResult(
                index_name="ROX",
                status=IndexAvailabilityStatus.NOT_COMPUTABLE,
                required_variables=required,
                missing_or_invalid_variables=tuple(missing),
                reason=f"ROX is not computable: missing {missing}.",
            )

        return IndexAvailabilityResult(
            index_name="ROX",
            status=IndexAvailabilityStatus.COMPUTABLE,
            required_variables=required,
            missing_or_invalid_variables=(),
            reason="All parameters for ROX calculation are verified.",
        )

    @staticmethod
    def evaluate_pews_availability(
        mds: ClinicalCaptureMDS,
        capillary_refill_seconds: Optional[float] = None,
        work_of_breathing: Optional[str] = None,
        behavior: Optional[str] = None,
    ) -> IndexAvailabilityResult:
        """
        Evaluates availability for Pediatric Early Warning Score (PEWS) (age < 16).
        Required: age < 16, heart_rate, respiratory_rate, capillary_refill, work_of_breathing, behavior.
        """
        required = (
            "age < 16",
            "heart_rate",
            "respiratory_rate",
            "capillary_refill_seconds",
            "work_of_breathing",
            "behavior",
        )
        missing: List[str] = []

        if mds.age_years >= 16.0:
            missing.append("age < 16 (patient is adult, requires NEWS2)")

        if not _is_observation_trusted(mds.heart_rate):
            missing.append("heart_rate")

        if not _is_observation_trusted(mds.respiratory_rate):
            missing.append("respiratory_rate")

        if capillary_refill_seconds is None or math.isnan(capillary_refill_seconds) or math.isinf(capillary_refill_seconds):
            missing.append("capillary_refill_seconds")

        if not work_of_breathing or not work_of_breathing.strip():
            missing.append("work_of_breathing")

        if not behavior or not behavior.strip():
            missing.append("behavior")

        if missing:
            return IndexAvailabilityResult(
                index_name="PEWS",
                status=IndexAvailabilityStatus.NOT_COMPUTABLE,
                required_variables=required,
                missing_or_invalid_variables=tuple(missing),
                reason=f"PEWS is not computable: missing {missing}.",
            )

        return IndexAvailabilityResult(
            index_name="PEWS",
            status=IndexAvailabilityStatus.COMPUTABLE,
            required_variables=required,
            missing_or_invalid_variables=(),
            reason="All pediatric parameters are verified.",
        )
