"""
Clinical Observation Deduplication Interfaces and Repositories.
Provides fail-closed deduplication tracking across clinical encounters and evaluations.
"""
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional, Tuple


class IDeduplicationRepository(ABC):
    """Abstract interface for clinical observation deduplication."""

    @abstractmethod
    def is_operational(self) -> bool:
        """True if deduplication storage is healthy and active."""
        pass

    @abstractmethod
    def check_and_record(
        self,
        patient_id: str,
        encounter_id: str,
        variable_name: str,
        source: str,
        device_info: str,
        timestamp: datetime,
        original_value: str,
        measurement_sequence: int,
    ) -> Tuple[bool, Optional[str]]:
        """
        Checks if observation was already recorded and records it if new.
        Returns (is_duplicate: bool, detail_message: Optional[str]).
        """
        pass


class FailClosedDeduplicationRepository(IDeduplicationRepository):
    """
    Default fail-closed deduplication repository for production.
    When no operational deduplication infrastructure is configured,
    flags the repository as non-operational to block automated triage.
    """

    def is_operational(self) -> bool:
        return False

    def check_and_record(
        self,
        patient_id: str,
        encounter_id: str,
        variable_name: str,
        source: str,
        device_info: str,
        timestamp: datetime,
        original_value: str,
        measurement_sequence: int,
    ) -> Tuple[bool, Optional[str]]:
        return (
            True,
            "Deduplication repository is not operational. Fail-closed policy blocks automation.",
        )
