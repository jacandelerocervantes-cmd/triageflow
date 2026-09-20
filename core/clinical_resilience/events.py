"""
Sanitized Technical Event Models and Closed Technical Reason Codes.
Enforces strict allowlisting, zero-PHI contracts, local static templating,
and local generation of correlation identifiers.
"""
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TechnicalSeverity(str, Enum):
    """Severity levels for sanitized technical events."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class DependencyType(str, Enum):
    """Closed classification of technical dependencies."""
    VOICE_TRANSCRIPTION = "voice_transcription"
    NARRATIVE_GENERATION = "narrative_generation"
    VOICE_SYNTHESIS = "voice_synthesis"
    LINGUISTIC_SERVICE = "linguistic_service"
    REMOTE_INTEGRATION = "remote_integration"
    LOCAL_PERSISTENCE = "local_persistence"
    LOCAL_AUTHENTICATION = "local_authentication"
    KILL_SWITCH = "kill_switch"


class TechnicalReasonCode(str, Enum):
    """Closed enumeration of sanitized technical reason codes."""
    LOCAL_CORE_HEALTHY = "LOCAL_CORE_HEALTHY"
    KILL_SWITCH_ACTIVE = "KILL_SWITCH_ACTIVE"
    KILL_SWITCH_AUTHORITY_UNAVAILABLE = "KILL_SWITCH_AUTHORITY_UNAVAILABLE"
    PERSISTENCE_LAYER_UNAVAILABLE = "PERSISTENCE_LAYER_UNAVAILABLE"
    PERSISTENCE_WRITE_DEGRADED = "PERSISTENCE_WRITE_DEGRADED"
    AUTHENTICATION_SERVICE_UNAVAILABLE = "AUTHENTICATION_SERVICE_UNAVAILABLE"
    AUTHENTICATION_TOKEN_EXPIRED = "AUTHENTICATION_TOKEN_EXPIRED"
    AUTHENTICATION_UNAUTHORIZED = "AUTHENTICATION_UNAUTHORIZED"
    EXTERNAL_DEPENDENCY_TIMEOUT = "EXTERNAL_DEPENDENCY_TIMEOUT"
    EXTERNAL_DEPENDENCY_ERROR = "EXTERNAL_DEPENDENCY_ERROR"
    EXTERNAL_DEPENDENCY_AUTH_ERROR = "EXTERNAL_DEPENDENCY_AUTH_ERROR"
    EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD = "EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD"
    EXTERNAL_DEPENDENCY_UNAVAILABLE = "EXTERNAL_DEPENDENCY_UNAVAILABLE"
    EXTERNAL_DEPENDENCY_DEGRADED = "EXTERNAL_DEPENDENCY_DEGRADED"
    PHASE1_RESTRICTIVE_STATE_PRESERVED = "PHASE1_RESTRICTIVE_STATE_PRESERVED"
    ENCOUNTER_VERIFICATION_DEGRADED = "ENCOUNTER_VERIFICATION_DEGRADED"
    DEDUPLICATION_STORAGE_DEGRADED = "DEDUPLICATION_STORAGE_DEGRADED"
    CLINICAL_POLICY_UNAPPROVED = "CLINICAL_POLICY_UNAPPROVED"


STATIC_TECHNICAL_MESSAGES: Dict[TechnicalReasonCode, str] = {
    TechnicalReasonCode.LOCAL_CORE_HEALTHY: (
        "Local resilience core and local infrastructure are fully operational."
    ),
    TechnicalReasonCode.KILL_SWITCH_ACTIVE: (
        "Technical kill switch is active. Automated execution is strictly disabled."
    ),
    TechnicalReasonCode.KILL_SWITCH_AUTHORITY_UNAVAILABLE: (
        "Kill switch authority is unreachable or unverified. Fail-closed policy engaged."
    ),
    TechnicalReasonCode.PERSISTENCE_LAYER_UNAVAILABLE: (
        "Local persistence layer is offline. Manual triage required."
    ),
    TechnicalReasonCode.PERSISTENCE_WRITE_DEGRADED: (
        "Local storage write degraded. Safe state preservation active."
    ),
    TechnicalReasonCode.AUTHENTICATION_SERVICE_UNAVAILABLE: (
        "Local authentication verification is unavailable. Manual triage required."
    ),
    TechnicalReasonCode.AUTHENTICATION_TOKEN_EXPIRED: (
        "Session authentication token expired. Re-authentication required."
    ),
    TechnicalReasonCode.AUTHENTICATION_UNAUTHORIZED: (
        "Operator authorization rejected by local security policy."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT: (
        "Optional external dependency timed out. Local deterministic fallback active."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_ERROR: (
        "Optional external dependency returned an error. Local fallback active."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_AUTH_ERROR: (
        "Optional external dependency authentication failure. Local fallback active."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD: (
        "Optional external dependency returned invalid payload format. Fallback active."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE: (
        "Optional external dependency is offline or unreachable. Fallback active."
    ),
    TechnicalReasonCode.EXTERNAL_DEPENDENCY_DEGRADED: (
        "One or more optional external dependencies are degraded. Local fallback active."
    ),
    TechnicalReasonCode.PHASE1_RESTRICTIVE_STATE_PRESERVED: (
        "Phase 1 non-eligible safety gate preserved. Automation prevented."
    ),
    TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED: (
        "Patient-encounter verification failed or missing. Manual triage required."
    ),
    TechnicalReasonCode.DEDUPLICATION_STORAGE_DEGRADED: (
        "Observation deduplication storage unavailable. Manual triage required."
    ),
    TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED: (
        "Clinical safety parameter policy is pending approval. Automation prevented."
    ),
}


class AllowlistedEventMetadata(BaseModel):
    """
    Strict allowlisted metadata model.
    Prohibits arbitrary free text, clinical data, tokens, and client payloads.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    dependency_type: Optional[DependencyType] = None
    http_status_category: Optional[int] = Field(
        default=None,
        ge=100,
        le=599,
        description="Standard HTTP status code category without payload bodies"
    )
    retry_count: Optional[int] = Field(
        default=None,
        ge=0,
        le=10,
        description="Sanitized retry attempt count"
    )
    is_timeout: Optional[bool] = None
    latency_bucket_ms: Optional[int] = Field(
        default=None,
        ge=0,
        le=60000,
        description="Sanitized latency duration bucket in milliseconds"
    )
    circuit_breaker_open: Optional[bool] = None
    local_fallback_engaged: Optional[bool] = None


class SanitizedTechnicalEvent(BaseModel):
    """
    Sanitized technical event contract for observability and resilience tracking.

    ``event_id`` and ``correlation_id`` are always generated internally by the
    system using UUID v4.  Any attempt to supply these fields from outside
    (via the constructor, keyword arguments, or ``model_validate``) raises a
    ``ValidationError`` immediately.  The values are never silently replaced
    or overwritten; the construction fails outright.

    Use the ``create`` classmethod or the zero-argument defaults to construct
    instances safely.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Locally generated unique event identifier; caller-supplied values are rejected"
    )
    correlation_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Locally generated non-clinical correlation identifier; caller-supplied values are rejected"
    )
    component_name: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Sanitized name of the technical component"
    )
    reason_code: TechnicalReasonCode = Field(
        ...,
        description="Closed technical reason code"
    )
    severity: TechnicalSeverity = Field(
        ...,
        description="Event severity level"
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC event creation timestamp"
    )
    metadata: AllowlistedEventMetadata = Field(
        default_factory=AllowlistedEventMetadata,
        description="Strictly allowlisted non-clinical metadata"
    )

    @model_validator(mode="before")
    @classmethod
    def reject_caller_supplied_ids(cls, data: Any) -> Any:
        """
        Rejects any input that contains ``event_id`` or ``correlation_id``.
        Applies to both direct construction and ``model_validate``.
        Raises ``ValueError`` (surfaced as ``ValidationError``) immediately.
        The fields must never carry externally-originated values such as
        patient IDs, encounter IDs, session tokens, or arbitrary text.
        """
        if isinstance(data, dict):
            forbidden_present = {"event_id", "correlation_id"} & data.keys()
            if forbidden_present:
                raise ValueError(
                    f"Caller-supplied fields are not permitted: {sorted(forbidden_present)}. "
                    f"'event_id' and 'correlation_id' are generated exclusively by the system."
                )
        return data

    @field_validator("component_name")
    @classmethod
    def validate_component_name_characters(cls, value: str) -> str:
        clean = value.strip().lower()
        if not clean.replace("_", "").replace("-", "").replace(".", "").isalnum():
            raise ValueError(
                f"Component name '{value}' contains invalid characters. "
                f"Only alphanumeric, underscore, hyphen, and dot are allowed."
            )
        # These substrings are forbidden anywhere in the component name.
        # "esi" is checked as a whole token (delimited by _ - or .) to avoid
        # false-positives on legitimate technical words such as "resilience".
        substring_forbidden = (
            "patient", "encounter", "token", "secret", "password",
            "vital", "symptom", "diag", "auth_bearer",
        )
        for forbidden in substring_forbidden:
            if forbidden in clean:
                raise ValueError(
                    f"Component name '{value}' contains forbidden substring '{forbidden}'."
                )
        # "esi" and "key" are checked as standalone tokens only.
        tokens = clean.replace("-", "_").replace(".", "_").split("_")
        for whole_word_forbidden in ("esi", "key"):
            if whole_word_forbidden in tokens:
                raise ValueError(
                    f"Component name '{value}' contains forbidden token '{whole_word_forbidden}'."
                )
        return clean

    @classmethod
    def create(
        cls,
        component_name: str,
        reason_code: TechnicalReasonCode,
        severity: TechnicalSeverity,
        metadata: Optional[AllowlistedEventMetadata] = None,
        timestamp: Optional[datetime] = None,
    ) -> "SanitizedTechnicalEvent":
        """
        Safe factory for constructing SanitizedTechnicalEvent.
        Does not accept ``event_id`` or ``correlation_id``; they are always
        generated internally by ``default_factory``.
        """
        kwargs: Dict[str, Any] = {
            "component_name": component_name,
            "reason_code": reason_code,
            "severity": severity,
        }
        if metadata is not None:
            kwargs["metadata"] = metadata
        if timestamp is not None:
            kwargs["timestamp"] = timestamp
        return cls(**kwargs)

    def render_message(self) -> str:
        """Renders static human-readable message from safe pre-compiled template."""
        return STATIC_TECHNICAL_MESSAGES.get(
            self.reason_code,
            "Sanitized technical event recorded."
        )
