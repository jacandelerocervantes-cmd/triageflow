"""
Resilience Technical States and Immutable Evaluation Results.
Explicitly defines the 6 technical resilience states and encapsulates deeply immutable
evidence without exposing clinical scoring, diagnosis, treatment, or ESI levels.
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.clinical_capture.states import TriageEligibilityState
from core.clinical_resilience.events import TechnicalReasonCode


class ResilienceTechnicalState(str, Enum):
    """Mutually exclusive technical resilience states."""
    LOCAL_CORE_AVAILABLE = "local_core_available"
    EXTERNAL_DEPENDENCY_DEGRADED = "external_dependency_degraded"
    AUTHENTICATION_DEGRADED = "authentication_degraded"
    PERSISTENCE_DEGRADED = "persistence_degraded"
    MANUAL_TRIAGE_REQUIRED = "manual_triage_required"
    KILL_SWITCH_ACTIVE = "kill_switch_active"


class ResilienceTechnicalEvidence(BaseModel):
    """
    Immutable snapshot of technical subsystem health at the time of evaluation.
    Contains no patient identifiers, clinical variables, secrets, or raw payloads.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    persistence_health_state: str = Field(
        ...,
        description="Sanitized state name of local persistence subsystem"
    )
    authentication_health_state: str = Field(
        ...,
        description="Sanitized state name of local authentication subsystem"
    )
    kill_switch_status: str = Field(
        ...,
        description="Sanitized status of the technical kill switch"
    )
    degraded_external_dependencies: Tuple[str, ...] = Field(
        default_factory=tuple,
        description="Names of external optional dependencies currently degraded"
    )
    audit_correlation_id: str = Field(
        ...,
        description="Non-clinical tracking UUID for audit and log correlation"
    )


class ResilienceEvaluationResult(BaseModel):
    """
    Immutable evaluation result produced by the local resilience core.
    Preserves Phase 1 fail-closed guarantees and encapsulates technical availability.
    Strictly forbids clinical decision fields (ESI, diagnosis, treatment, score).
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    technical_state: ResilienceTechnicalState = Field(
        ...,
        description="Evaluated technical resilience state"
    )
    effective_triage_state: TriageEligibilityState = Field(
        ...,
        description="Effective clinical triage state after applying technical safety gates"
    )
    local_core_healthy: bool = Field(
        ...,
        description="True if local storage, local auth, and kill switch permit local processing"
    )
    reason_codes: Tuple[TechnicalReasonCode, ...] = Field(
        default_factory=tuple,
        description="Tuple of closed technical reason codes"
    )
    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC evaluation timestamp"
    )
    technical_evidence: ResilienceTechnicalEvidence = Field(
        ...,
        description="Immutable technical evidence snapshot"
    )

    @model_validator(mode="after")
    def validate_safety_invariants(self) -> "ResilienceEvaluationResult":
        """Enforces fail-closed hierarchy between technical state and clinical state."""
        mandatory_manual_states = {
            ResilienceTechnicalState.KILL_SWITCH_ACTIVE,
            ResilienceTechnicalState.PERSISTENCE_DEGRADED,
            ResilienceTechnicalState.AUTHENTICATION_DEGRADED,
            ResilienceTechnicalState.MANUAL_TRIAGE_REQUIRED,
        }
        if self.technical_state in mandatory_manual_states:
            if self.effective_triage_state != TriageEligibilityState.MANUAL_TRIAGE_REQUIRED:
                raise ValueError(
                    f"Technical state '{self.technical_state.value}' strictly requires "
                    f"effective_triage_state to be '{TriageEligibilityState.MANUAL_TRIAGE_REQUIRED.value}', "
                    f"got '{self.effective_triage_state.value}'."
                )
        return self

