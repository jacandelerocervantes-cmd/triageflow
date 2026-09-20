"""
Explicit Eligibility State Machine for Clinical Triage.
Implements strictly the 4 mutually exclusive states from Clinical Safety Case MDS:
- eligible_for_automated_triage
- needs_measurement
- critical_measurement_recheck
- manual_triage_required

Guarantee: Never outputs ESI level, diagnosis, treatment, priority, or score.
Uses strictly immutable data types for reasons, blocked variables, and audit evidence.
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.clinical_capture.models import freeze_deep


class TriageEligibilityState(str, Enum):
    """Mutually exclusive eligibility states for emergency clinical triage."""
    ELIGIBLE_FOR_AUTOMATED_TRIAGE = "eligible_for_automated_triage"
    NEEDS_MEASUREMENT = "needs_measurement"
    CRITICAL_MEASUREMENT_RECHECK = "critical_measurement_recheck"
    MANUAL_TRIAGE_REQUIRED = "manual_triage_required"


class TriageEligibilityResult(BaseModel):
    """
    Result of fail-closed eligibility evaluation.
    Contains evaluation state, immutable reasons, and deeply frozen immutable audit evidence.
    Strictly forbids clinical decision fields (ESI, diagnosis, recommendation).
    """
    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    state: TriageEligibilityState = Field(
        ...,
        description="Current clinical eligibility state"
    )
    reasons: Tuple[str, ...] = Field(
        default_factory=tuple,
        description="Immutable structured tuple of blocking reasons or validations"
    )
    blocked_variables: Tuple[str, ...] = Field(
        default_factory=tuple,
        description="Immutable tuple of variable names that failed validation or are missing"
    )
    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Evaluation timestamp with UTC timezone"
    )
    audit_evidence: Any = Field(
        default_factory=dict,
        description="Deeply frozen immutable snapshot of raw values and metadata for audit trail"
    )

    @model_validator(mode="after")
    def freeze_result_deep(self) -> "TriageEligibilityResult":
        object.__setattr__(self, "audit_evidence", freeze_deep(self.audit_evidence))
        return self

    @property
    def is_eligible(self) -> bool:
        """True if and only if state is strictly ELIGIBLE_FOR_AUTOMATED_TRIAGE."""
        return self.state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE
