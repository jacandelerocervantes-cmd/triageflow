"""
Patient-Encounter Verification Interfaces and Fail-Closed Contracts.
Enforces explicit verification of active clinical encounters and patient identity linkage.
If no real external directory or KMS/HIS verification service is configured,
the system operates fail-closed and returns manual_triage_required.
"""
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class EncounterVerificationStatus(str, Enum):
    """Status codes for patient-encounter linkage verification."""
    VERIFIED_ACTIVE = "verified_active"
    ENCOUNTER_NOT_FOUND = "encounter_not_found"
    PATIENT_MISMATCH = "patient_mismatch"
    ENCOUNTER_CLOSED = "encounter_closed"
    OPERATOR_UNAUTHORIZED = "operator_unauthorized"
    NO_VERIFICATION_SERVICE_AVAILABLE = "no_verification_service_available"
    SECURITY_TOKEN_INVALID = "security_token_invalid"


class EncounterVerificationResult(BaseModel):
    """Result of patient-encounter verification."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    is_verified: bool = Field(
        ...,
        description="True ONLY if cryptographically or directory-verified as active and linked"
    )
    status: EncounterVerificationStatus = Field(
        ...,
        description="Detailed verification status"
    )
    patient_id: str = Field(..., description="Target patient ID")
    encounter_id: str = Field(..., description="Target encounter ID")
    operator_id: Optional[str] = Field(default=None, description="Operator ID")
    verified_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of verification evaluation"
    )
    failure_reason: Optional[str] = Field(
        default=None,
        description="Detailed clinical/technical failure reason if unverified"
    )


class IEncounterVerifier(ABC):
    """Abstract interface for Patient-Encounter Verification."""

    @abstractmethod
    def verify_encounter(
        self,
        patient_id: str,
        encounter_id: str,
        operator_id: str,
    ) -> EncounterVerificationResult:
        """Verifies that the encounter is active and linked to the patient."""
        pass


class FailClosedEncounterVerifier(IEncounterVerifier):
    """
    Default production fail-closed implementation.
    When no live hospital HIS/KMS directory infrastructure is connected,
    refuses automated verification and forces manual triage.
    """

    def verify_encounter(
        self,
        patient_id: str,
        encounter_id: str,
        operator_id: str,
    ) -> EncounterVerificationResult:
        return EncounterVerificationResult(
            is_verified=False,
            status=EncounterVerificationStatus.NO_VERIFICATION_SERVICE_AVAILABLE,
            patient_id=patient_id,
            encounter_id=encounter_id,
            operator_id=operator_id,
            failure_reason=(
                "No live HIS/KMS encounter verification service configured. "
                "Fail-closed policy requires manual_triage_required."
            ),
        )
