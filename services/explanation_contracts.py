"""Typed, zero-PHI explanation boundary contracts for the Featherless gateway."""
from enum import Enum
from typing import Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ExplanationAudience(str, Enum):
    """Approved professional explanation audience."""

    TRIAGE_CLINICIAN = "triage_clinician"


class ExplanationLanguage(str, Enum):
    """Approved explanation languages."""

    ENGLISH = "en"
    GERMAN = "de"


class RelativeContribution(str, Enum):
    """Relative local factor direction without raw clinical values."""

    INCREASES_PRIORITY = "increases_priority"
    DECREASES_PRIORITY = "decreases_priority"
    NEUTRAL = "neutral"


class ApprovedLocalFactor(BaseModel):
    """An allow-listed local model factor with no raw value or free text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=48)
    contribution: RelativeContribution

    @field_validator("name")
    @classmethod
    def validate_factor_name(cls, value: str) -> str:
        allowed = {"age", "consciousness", "diastolic_bp", "heart_rate", "pain_score", "respiratory_rate", "spo2", "systolic_bp", "temperature_c"}
        if value not in allowed:
            raise ValueError("Explanation factor is not approved.")
        return value


class StructuredExplanationInput(BaseModel):
    """Immutable explanation input that excludes identifiers, prompts, and raw clinical text."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    local_result_status: str = Field(pattern="^(available|manual_triage_required)$")
    factors: Tuple[ApprovedLocalFactor, ...] = Field(min_length=0, max_length=5)
    uncertainty_status: str = Field(pattern="^(available|unavailable)$")
    audience: ExplanationAudience
    language: ExplanationLanguage
    synthetic_demo: bool
