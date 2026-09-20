"""
Local Infrastructure Health Interfaces and Fail-Closed Production Defaults.
Defines contracts for evaluating the operational status of local persistence
and local authentication subsystems without connecting to real infrastructure.
"""
from abc import ABC, abstractmethod
from enum import Enum


class InfrastructureHealthState(str, Enum):
    """Operational states for local infrastructure components."""
    OPERATIONAL = "operational"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNAVAILABLE_FAIL_CLOSED = "unavailable_fail_closed"


class ILocalPersistenceHealth(ABC):
    """Abstract interface for local storage and persistence health checks."""

    @abstractmethod
    def is_persistence_available(self) -> bool:
        """Returns True only if local storage is available and write-capable."""
        pass

    @abstractmethod
    def get_persistence_health_state(self) -> InfrastructureHealthState:
        """Returns detailed infrastructure health state."""
        pass


class FailClosedLocalPersistenceHealth(ILocalPersistenceHealth):
    """
    Production default fail-closed implementation.
    When no operational local persistence subsystem is explicitly wired,
    returns UNAVAILABLE_FAIL_CLOSED to enforce safe manual fallback.
    """

    def is_persistence_available(self) -> bool:
        return False

    def get_persistence_health_state(self) -> InfrastructureHealthState:
        return InfrastructureHealthState.UNAVAILABLE_FAIL_CLOSED


class ILocalAuthenticationHealth(ABC):
    """Abstract interface for local operator/session authentication health checks."""

    @abstractmethod
    def is_authentication_available(self) -> bool:
        """Returns True only if local authentication service can verify credentials."""
        pass

    @abstractmethod
    def get_authentication_health_state(self) -> InfrastructureHealthState:
        """Returns detailed authentication health state."""
        pass


class FailClosedLocalAuthenticationHealth(ILocalAuthenticationHealth):
    """
    Production default fail-closed implementation.
    When no operational local authentication subsystem is explicitly wired,
    returns UNAVAILABLE_FAIL_CLOSED to enforce safe manual fallback.
    """

    def is_authentication_available(self) -> bool:
        return False

    def get_authentication_health_state(self) -> InfrastructureHealthState:
        return InfrastructureHealthState.UNAVAILABLE_FAIL_CLOSED

