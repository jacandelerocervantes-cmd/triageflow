"""
Clinical Capture Minimum Data Set (MDS) and Vital Sign Observation Contracts.
Defines immutable, fail-closed contracts for physiological data capture,
metadata attribution, origin reliability, and quality flagging.
"""
import math
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def freeze_deep(obj: Any) -> Any:
    """Recursively converts dictionaries into MappingProxyType and collections into immutable tuples."""
    if isinstance(obj, dict):
        return MappingProxyType({k: freeze_deep(v) for k, v in obj.items()})
    elif isinstance(obj, MappingProxyType):
        return MappingProxyType({k: freeze_deep(v) for k, v in obj.items()})
    elif isinstance(obj, (list, tuple)):
        return tuple(freeze_deep(item) for item in obj)
    elif isinstance(obj, (set, frozenset)):
        return frozenset(freeze_deep(item) for item in obj)
    return obj


class VitalSignQuality(str, Enum):
    """Quality and verification classification for vital observations."""
    VERIFIED_CLINICAL = "verified_clinical"
    ARTIFACT_SUSPECTED = "artifact_suspected"
    PATIENT_REPORTED_UNVERIFIED = "patient_reported/unverified"
    INVALID_MEASUREMENT = "invalid_measurement"
    UNCERTAIN_UNITS = "uncertain_units"


class CaptureSource(str, Enum):
    """Clinical data capture sources."""
    MANUAL_NURSE_ENTRY = "manual_nurse_entry"
    BEDSIDE_MONITOR_PHILIPS = "bedside_monitor_philips"
    VITAL_SPOT_WELCH_ALLYN = "vital_spot_welch_allyn"
    PATIENT_KIOSK = "patient_kiosk"
    PATIENT_PORTAL = "patient_portal"
    TRIAGE_CLINICIAN = "triage_clinician"
    AMBULANCE_TELEMETRY = "ambulance_telemetry"
    OTHER = "other"


PATIENT_ORIGINATED_SOURCES = {
    CaptureSource.PATIENT_KIOSK.value,
    CaptureSource.PATIENT_PORTAL.value,
    "patient_kiosk",
    "patient_portal",
    "kiosk",
    "patient_self",
}


class AVPULevel(str, Enum):
    """Standardized AVPU Consciousness scale levels."""
    ALERT = "alert"
    VOICE = "voice"
    PAIN = "pain"
    UNRESPONSIVE = "unresponsive"


class SupplementalOxygenType(str, Enum):
    """Respiratory support and oxygen delivery classifications."""
    ROOM_AIR = "room_air"
    LOW_FLOW = "low_flow"
    HIGH_FLOW = "high_flow"
    VENTURI = "venturi"
    INVASIVE = "invasive"
    NON_INVASIVE = "non_invasive"
    UNKNOWN = "unknown"


class VitalObservation(BaseModel):
    """
    Immutable observation record for a single physiological measurement.
    Preserves exact raw inputs, unit declarations, and attribution metadata.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    original_value: str = Field(
        ...,
        description="Exact raw input string emitted by device or entered by operator"
    )
    original_unit: Optional[str] = Field(
        default=None,
        description="Explicit raw unit declared at capture time (e.g. mmHg, bpm, °C)"
    )
    canonical_value: Optional[float] = Field(
        default=None,
        description="Validated numerical value in canonical units; None if ambiguous or invalid"
    )
    timestamp: datetime = Field(
        ...,
        description="ISO-8601 timestamp with explicit timezone offset"
    )
    source: str = Field(
        ...,
        description="Capture channel (e.g. manual_nurse_entry, patient_kiosk)"
    )
    device_info: str = Field(
        ...,
        description="Device identifier, model, serial number, or 'unknown'"
    )
    quality: VitalSignQuality = Field(
        ...,
        description="Strict reliability and clinical verification flag"
    )
    operator_id: str = Field(
        ...,
        description="Identifier of authenticated clinician or capturing system"
    )
    measurement_sequence: int = Field(
        ...,
        ge=1,
        description="Monotonic sequence counter per encounter for out-of-order tracking"
    )

    @field_validator("timestamp")
    @classmethod
    def validate_timezone_presence(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError("Observation timestamp must contain an explicit timezone offset.")
        return v

    @model_validator(mode="after")
    def validate_source_and_canonical_integrity(self) -> "VitalObservation":
        clean_source = self.source.strip().lower()
        if clean_source in PATIENT_ORIGINATED_SOURCES or "patient" in clean_source or "kiosk" in clean_source:
            if self.quality != VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
                object.__setattr__(self, "quality", VitalSignQuality.PATIENT_REPORTED_UNVERIFIED)

        if self.canonical_value is not None:
            if math.isnan(self.canonical_value) or math.isinf(self.canonical_value):
                object.__setattr__(self, "canonical_value", None)
                object.__setattr__(self, "quality", VitalSignQuality.INVALID_MEASUREMENT)

        return self


class ConsciousnessObservation(BaseModel):
    """Consciousness evaluation observation (AVPU or GCS)."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    original_value: str = Field(..., description="Raw string of consciousness level")
    scale_type: str = Field(..., description="Scale used: 'avpu' or 'gcs'")
    avpu_value: Optional[AVPULevel] = Field(default=None, description="Standardized AVPU level")
    gcs_value: Optional[int] = Field(default=None, ge=3, le=15, description="Glasgow Coma Scale total (3-15)")
    timestamp: datetime = Field(..., description="ISO-8601 timestamp with timezone")
    source: str = Field(..., description="Capture channel")
    device_info: str = Field(default="clinical_assessment", description="Assessment method or device")
    quality: VitalSignQuality = Field(..., description="Quality verification flag")
    operator_id: str = Field(..., description="Clinician ID")
    measurement_sequence: int = Field(..., ge=1, description="Sequence counter")

    @field_validator("timestamp")
    @classmethod
    def validate_timezone_presence(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError("Consciousness timestamp must contain an explicit timezone offset.")
        return v

    @model_validator(mode="after")
    def validate_source_origin(self) -> "ConsciousnessObservation":
        clean_source = self.source.strip().lower()
        if clean_source in PATIENT_ORIGINATED_SOURCES or "patient" in clean_source or "kiosk" in clean_source:
            if self.quality != VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
                object.__setattr__(self, "quality", VitalSignQuality.PATIENT_REPORTED_UNVERIFIED)
        return self


class SupplementalOxygenObservation(BaseModel):
    """Oxygen delivery and respiratory support observation."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    oxygen_therapy_type: SupplementalOxygenType = Field(
        ...,
        description="Standardized classification of respiratory support"
    )
    is_on_supplemental_oxygen: bool = Field(
        ...,
        description="True if receiving any supplemental oxygen therapy, False if room air"
    )
    flow_rate_lpm: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Flow rate in Liters Per Minute if applicable"
    )
    fio2_fraction: Optional[float] = Field(
        default=None,
        ge=0.21,
        le=1.0,
        description="Fraction of inspired oxygen (0.21 to 1.0)"
    )
    original_value: str = Field(..., description="Raw text description or device setting")
    original_unit: Optional[str] = Field(default=None, description="Raw unit string")
    canonical_value: Optional[float] = Field(default=None, description="Validated numerical FiO2/flow rate")
    timestamp: datetime = Field(..., description="ISO-8601 timestamp with timezone")
    source: str = Field(..., description="Capture channel")
    device_info: str = Field(default="respiratory_circuit", description="Delivery device details")
    quality: VitalSignQuality = Field(..., description="Quality flag")
    operator_id: str = Field(..., description="Clinician ID")
    measurement_sequence: int = Field(..., ge=1, description="Sequence counter")

    @field_validator("timestamp")
    @classmethod
    def validate_timezone_presence(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError("Supplemental oxygen timestamp must contain an explicit timezone offset.")
        return v

    @model_validator(mode="after")
    def validate_source_origin(self) -> "SupplementalOxygenObservation":
        clean_source = self.source.strip().lower()
        if clean_source in PATIENT_ORIGINATED_SOURCES or "patient" in clean_source or "kiosk" in clean_source:
            if self.quality != VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
                object.__setattr__(self, "quality", VitalSignQuality.PATIENT_REPORTED_UNVERIFIED)
        return self


class PainScoreObservation(BaseModel):
    """
    Pain score observation contract.
    Enforces the explicit governance rule:
    - is_assessed == False: pain was NOT assessed (None / unknown).
    - is_assessed == True and canonical_value == 0.0: pain was explicitly evaluated and reported as ZERO.
    - NEVER substitute absence of assessment for 0.0.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    is_assessed: bool = Field(
        ...,
        description="Explicit flag indicating whether pain was assessed by clinician"
    )
    original_value: Optional[str] = Field(
        default=None,
        description="Exact raw input string; None if unassessed"
    )
    original_unit: Optional[str] = Field(
        default="VAS_0_10",
        description="Declared scale (VAS_0_10, NRS_0_10, FLACC)"
    )
    canonical_value: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Validated score 0.0-10.0; strictly None if unassessed or invalid"
    )
    timestamp: Optional[datetime] = Field(default=None, description="Timestamp with timezone")
    source: Optional[str] = Field(default=None, description="Capture channel")
    device_info: Optional[str] = Field(default="clinical_scale", description="Assessment tool")
    quality: Optional[VitalSignQuality] = Field(default=None, description="Quality flag")
    operator_id: Optional[str] = Field(default=None, description="Clinician ID")
    measurement_sequence: Optional[int] = Field(default=None, ge=1, description="Sequence counter")

    @field_validator("canonical_value")
    @classmethod
    def validate_pain_score_integrity(cls, v: Optional[float], info) -> Optional[float]:
        is_assessed = info.data.get("is_assessed", False)
        if not is_assessed and v is not None:
            raise ValueError("Unassessed pain score cannot have a canonical_value. Must be None.")
        return v


class ClinicalCaptureMDS(BaseModel):
    """
    Minimum Data Set (MDS) container for clinical triage encounter.
    Uses immutable tuples and recursively frozen mappings for deep immutability.
    """
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    patient_id: str = Field(..., min_length=1, description="Pseudonymized patient identifier")
    encounter_id: str = Field(..., min_length=1, description="Active unique encounter identifier")
    age_years: float = Field(..., ge=0.0, le=125.0, description="Patient age in decimal years")
    chief_complaint: str = Field(..., min_length=3, description="Structured chief complaint")
    consciousness: ConsciousnessObservation = Field(..., description="Consciousness observation")
    heart_rate: VitalObservation = Field(..., description="Heart rate observation")
    systolic_bp: VitalObservation = Field(..., description="Systolic blood pressure observation")
    diastolic_bp: VitalObservation = Field(..., description="Diastolic blood pressure observation")
    respiratory_rate: VitalObservation = Field(..., description="Respiratory rate observation")
    spo2: VitalObservation = Field(..., description="Oxygen saturation observation")
    temperature: VitalObservation = Field(..., description="Body temperature observation")
    supplemental_oxygen: SupplementalOxygenObservation = Field(
        ...,
        description="Supplemental oxygen / respiratory support observation"
    )
    pain_score: PainScoreObservation = Field(
        ...,
        description="Pain score observation (assessed 0.0-10.0 or unassessed)"
    )
    raw_audit_log: Tuple[Any, ...] = Field(
        default_factory=tuple,
        description="Immutable audit trail of raw inputs and validation records"
    )

    @model_validator(mode="after")
    def freeze_mds_deep(self) -> "ClinicalCaptureMDS":
        object.__setattr__(self, "raw_audit_log", freeze_deep(self.raw_audit_log))
        return self
