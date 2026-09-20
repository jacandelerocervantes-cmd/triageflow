"""
Local Technical Kill Switch Contracts and Fail-Closed Authority.
Provides interfaces and immutable audit metadata models for emergency stop
and automated execution prohibition.
"""
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class KillSwitchStatus(str, Enum):
    """Operational status of the technical kill switch."""
    ACTIVE = "active"
    INACTIVE = "inactive"
    UNAVAILABLE_FAIL_CLOSED = "unavailable_fail_closed"


class KillSwitchAuditMetadata(BaseModel):
    """
    Immutable, typed, and sanitized audit snapshot for kill switch state evaluation.
    Contains no credentials, secrets, or protected health information.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: KillSwitchStatus = Field(
        ...,
        description="Evaluated kill switch status"
    )
    authority_identifier: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Sanitized identifier of the authorizing authority contract"
    )
    evaluation_timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when kill switch status was queried"
    )
    is_fail_closed_fallback: bool = Field(
        ...,
        description="True if evaluation resulted from unconfigured/unreachable authority"
    )


class IKillSwitchAuthority(ABC):
    """Abstract interface for checking technical kill switch status."""

    @abstractmethod
    def get_status(self) -> KillSwitchStatus:
        """Returns the current operational status of the kill switch."""
        pass

    @abstractmethod
    def is_automation_prohibited(self) -> bool:
        """Returns True if automation is disabled or authority is unreachable."""
        pass

    @abstractmethod
    def get_audit_metadata(self) -> KillSwitchAuditMetadata:
        """Returns immutable, sanitized audit snapshot of the evaluation."""
        pass


class FailClosedKillSwitchAuthority(IKillSwitchAuthority):
    """
    Production default fail-closed kill switch authority.
    When no authorized, cryptographically verified kill switch backend is wired,
    defaults to UNAVAILABLE_FAIL_CLOSED and strictly prohibits automated execution.
    """

    def get_status(self) -> KillSwitchStatus:
        return KillSwitchStatus.UNAVAILABLE_FAIL_CLOSED

    def is_automation_prohibited(self) -> bool:
        return True

    def get_audit_metadata(self) -> KillSwitchAuditMetadata:
        return KillSwitchAuditMetadata(
            status=KillSwitchStatus.UNAVAILABLE_FAIL_CLOSED,
            authority_identifier="FAIL_CLOSED_DEFAULT_AUTHORITY",
            is_fail_closed_fallback=True,
        )

