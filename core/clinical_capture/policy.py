"""
Clinical Safety Policy Interfaces and Draft Governance Specifications.
Enforces that physiological bounds, time-to-live windows, and clock skew tolerances
must come from an explicitly approved policy. Without an approved policy,
the system operates fail-closed and prohibits automated triage eligibility.
"""
from abc import ABC, abstractmethod
from enum import Enum
from typing import Dict, FrozenSet, Tuple


class PolicyApprovalStatus(str, Enum):
    """Approval status for clinical safety parameter sets."""
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"


class IClinicalSafetyPolicy(ABC):
    """Interface for clinical safety limits and operational tolerances."""

    @property
    @abstractmethod
    def is_approved(self) -> bool:
        """True ONLY if formally approved by Medical Direction and DPO."""
        pass

    @property
    @abstractmethod
    def status(self) -> PolicyApprovalStatus:
        """Approval status."""
        pass

    @abstractmethod
    def get_physiological_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Returns plausible physiological boundaries per variable."""
        pass

    @abstractmethod
    def get_accepted_units(self) -> Dict[str, FrozenSet[str]]:
        """Returns accepted canonical units per variable."""
        pass

    @property
    @abstractmethod
    def max_clock_skew_seconds(self) -> float:
        """Maximum allowed client-server clock skew in seconds."""
        pass

    @property
    @abstractmethod
    def vital_ttl_minutes(self) -> float:
        """Vital signs time-to-live freshness window in minutes."""
        pass


class UnapprovedDraftSafetyPolicy(IClinicalSafetyPolicy):
    """
    Default safety policy containing draft proposals.
    Status is strictly PENDING_APPROVAL and is_approved=False.
    Evaluators using this policy must refuse automated triage eligibility.
    """

    @property
    def is_approved(self) -> bool:
        return False

    @property
    def status(self) -> PolicyApprovalStatus:
        return PolicyApprovalStatus.PENDING_APPROVAL

    def get_physiological_bounds(self) -> Dict[str, Tuple[float, float]]:
        return {
            "heart_rate": (20.0, 300.0),
            "systolic_bp": (40.0, 280.0),
            "diastolic_bp": (20.0, 180.0),
            "respiratory_rate": (4.0, 80.0),
            "spo2": (40.0, 100.0),
            "temperature": (28.0, 45.0),
            "age": (0.0, 125.0),
        }

    def get_accepted_units(self) -> Dict[str, FrozenSet[str]]:
        return {
            "temperature": frozenset({"°c", "c", "celsius", "cel", "deg c", "degrees c"}),
            "systolic_bp": frozenset({"mmhg", "mm hg", "torr"}),
            "diastolic_bp": frozenset({"mmhg", "mm hg", "torr"}),
            "heart_rate": frozenset({"bpm", "/min", "beats/min", "1/min", "beats per minute"}),
            "respiratory_rate": frozenset({"rpm", "/min", "breaths/min", "1/min", "breaths per minute"}),
            "spo2": frozenset({"%", "percent", "pct"}),
        }

    @property
    def max_clock_skew_seconds(self) -> float:
        return 2.0

    @property
    def vital_ttl_minutes(self) -> float:
        return 30.0
