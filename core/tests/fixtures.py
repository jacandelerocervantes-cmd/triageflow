"""
Test Fixtures and Testing Doubles for Clinical Capture and Clinical Resilience Test Suites.
Strictly isolated within core/tests/ to prevent test bypass exposure in production.
"""
from datetime import datetime, timezone
from typing import Dict, FrozenSet, Optional, Set, Tuple

from pydantic import BaseModel, ConfigDict, Field

from core.clinical_capture.deduplication import IDeduplicationRepository
from core.clinical_capture.encounter_verifier import (
    EncounterVerificationResult,
    EncounterVerificationStatus,
    IEncounterVerifier,
)
from core.clinical_capture.policy import (
    IClinicalSafetyPolicy,
    PolicyApprovalStatus,
)
from core.clinical_resilience.dependencies import (
    DependencyHealthStatus,
    ILinguisticServiceAdapter,
    INarrativeGenerationAdapter,
    IOptionalExternalDependency,
    IRemoteIntegrationAdapter,
    IVoiceSynthesisAdapter,
    IVoiceTranscriptionAdapter,
)
from core.clinical_resilience.events import DependencyType, TechnicalReasonCode
from core.clinical_resilience.infrastructure import (
    ILocalAuthenticationHealth,
    ILocalPersistenceHealth,
    InfrastructureHealthState,
)
from core.clinical_resilience.kill_switch import (
    IKillSwitchAuthority,
    KillSwitchAuditMetadata,
    KillSwitchStatus,
)


class InMemoryDirectoryEncounterVerifier(IEncounterVerifier):
    """
    In-memory encounter directory test double.
    Validates explicit active (patient_id, encounter_id, authorized_operators) tuples
    within automated test scenarios.
    """

    def __init__(self) -> None:
        self._active_encounters: Dict[str, Dict[str, object]] = {}

    def register_active_encounter(
        self,
        patient_id: str,
        encounter_id: str,
        authorized_operators: Set[str],
        is_active: bool = True,
    ) -> None:
        self._active_encounters[encounter_id] = {
            "patient_id": patient_id,
            "is_active": is_active,
            "operators": authorized_operators,
        }

    def verify_encounter(
        self,
        patient_id: str,
        encounter_id: str,
        operator_id: Optional[str] = None,
    ) -> EncounterVerificationResult:
        effective_op = operator_id or "UNKNOWN"
        if encounter_id not in self._active_encounters:
            return EncounterVerificationResult(
                is_verified=False,
                status=EncounterVerificationStatus.ENCOUNTER_NOT_FOUND,
                patient_id=patient_id,
                encounter_id=encounter_id,
                operator_id=effective_op,
                failure_reason=f"Encounter ID '{encounter_id}' not found in test directory registry.",
            )

        record = self._active_encounters[encounter_id]
        expected_patient = record["patient_id"]
        is_active = bool(record["is_active"])
        allowed_operators: Set[str] = record["operators"]  # type: ignore

        if expected_patient != patient_id:
            return EncounterVerificationResult(
                is_verified=False,
                status=EncounterVerificationStatus.PATIENT_MISMATCH,
                patient_id=patient_id,
                encounter_id=encounter_id,
                operator_id=effective_op,
                failure_reason=(
                    f"Patient mismatch: encounter '{encounter_id}' belongs to patient "
                    f"'{expected_patient}', not '{patient_id}'."
                ),
            )

        if not is_active:
            return EncounterVerificationResult(
                is_verified=False,
                status=EncounterVerificationStatus.ENCOUNTER_CLOSED,
                patient_id=patient_id,
                encounter_id=encounter_id,
                operator_id=effective_op,
                failure_reason=f"Encounter '{encounter_id}' is marked closed/inactive.",
            )

        if allowed_operators and effective_op not in allowed_operators:
            return EncounterVerificationResult(
                is_verified=False,
                status=EncounterVerificationStatus.OPERATOR_UNAUTHORIZED,
                patient_id=patient_id,
                encounter_id=encounter_id,
                operator_id=effective_op,
                failure_reason=f"Operator '{effective_op}' is not authorized for encounter '{encounter_id}'.",
            )

        return EncounterVerificationResult(
            is_verified=True,
            status=EncounterVerificationStatus.VERIFIED_ACTIVE,
            patient_id=patient_id,
            encounter_id=encounter_id,
            operator_id=effective_op,
            failure_reason=None,
        )


class InMemoryDeduplicationRepository(IDeduplicationRepository):
    """
    In-memory stateful deduplication repository for testing.
    Retains observation fingerprints across multiple distinct evaluations.
    """

    def __init__(self) -> None:
        self._seen_observations: Set[Tuple[str, str, str, str, str, str, str, int]] = set()

    def is_operational(self) -> bool:
        return True

    def check_and_record(
        self,
        patient_id: str,
        encounter_id: str,
        variable_name: str,
        source: str,
        device_info: str,
        timestamp,
        original_value: str,
        measurement_sequence: int,
    ) -> Tuple[bool, Optional[str]]:
        iso_ts = timestamp.isoformat()
        key = (
            patient_id,
            encounter_id,
            variable_name,
            source,
            device_info,
            iso_ts,
            original_value,
            measurement_sequence,
        )
        if key in self._seen_observations:
            return (
                True,
                f"Duplicate observation detected for '{variable_name}' in encounter '{encounter_id}' "
                f"(sequence: {measurement_sequence}, timestamp: {iso_ts}).",
            )
        self._seen_observations.add(key)
        return False, None


class ExplicitTestingSafetyPolicy(BaseModel, IClinicalSafetyPolicy):
    """
    Explicit safety policy for controlled test suites.
    Requires explicit authorization flag to mark as approved.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    approved_by_test_harness: bool = Field(
        default=False,
        description="Explicit flag set by test fixture to simulate approved status"
    )
    custom_bounds: Dict[str, Tuple[float, float]] = Field(
        default_factory=lambda: {
            "heart_rate": (20.0, 300.0),
            "systolic_bp": (40.0, 280.0),
            "diastolic_bp": (20.0, 180.0),
            "respiratory_rate": (4.0, 80.0),
            "spo2": (40.0, 100.0),
            "temperature": (28.0, 45.0),
            "age": (0.0, 125.0),
        }
    )
    custom_clock_skew_seconds: float = Field(default=2.0)
    custom_ttl_minutes: float = Field(default=30.0)

    @property
    def is_approved(self) -> bool:
        return self.approved_by_test_harness

    @property
    def status(self) -> PolicyApprovalStatus:
        return (
            PolicyApprovalStatus.APPROVED
            if self.approved_by_test_harness
            else PolicyApprovalStatus.PENDING_APPROVAL
        )

    def get_physiological_bounds(self) -> Dict[str, Tuple[float, float]]:
        return self.custom_bounds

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
        return self.custom_clock_skew_seconds

    @property
    def vital_ttl_minutes(self) -> float:
        return self.custom_ttl_minutes


class InMemoryKillSwitchAuthority(IKillSwitchAuthority):
    """
    Test double for Kill Switch authority.
    Allows simulating ACTIVE, INACTIVE, and UNAVAILABLE_FAIL_CLOSED states.
    """

    def __init__(
        self,
        status: KillSwitchStatus = KillSwitchStatus.INACTIVE,
        authority_id: str = "TEST_HARNESS_KILL_SWITCH_AUTHORITY",
    ) -> None:
        self._status = status
        self._authority_id = authority_id

    def set_status(self, status: KillSwitchStatus) -> None:
        self._status = status

    def get_status(self) -> KillSwitchStatus:
        return self._status

    def is_automation_prohibited(self) -> bool:
        return self._status != KillSwitchStatus.INACTIVE

    def get_audit_metadata(self) -> KillSwitchAuditMetadata:
        return KillSwitchAuditMetadata(
            status=self._status,
            authority_identifier=self._authority_id,
            evaluation_timestamp=datetime.now(timezone.utc),
            is_fail_closed_fallback=(self._status == KillSwitchStatus.UNAVAILABLE_FAIL_CLOSED),
        )


class InMemoryLocalPersistenceHealth(ILocalPersistenceHealth):
    """
    Test double for local persistence health status.
    Allows simulating operational, degraded, and offline storage.
    """

    def __init__(self, is_available: bool = True) -> None:
        self._is_available = is_available

    def set_available(self, is_available: bool) -> None:
        self._is_available = is_available

    def is_persistence_available(self) -> bool:
        return self._is_available

    def get_persistence_health_state(self) -> InfrastructureHealthState:
        return (
            InfrastructureHealthState.OPERATIONAL
            if self._is_available
            else InfrastructureHealthState.UNAVAILABLE
        )


class InMemoryLocalAuthenticationHealth(ILocalAuthenticationHealth):
    """
    Test double for local authentication service health.
    Allows simulating active, expired, or degraded authentication.
    """

    def __init__(self, is_available: bool = True) -> None:
        self._is_available = is_available

    def set_available(self, is_available: bool) -> None:
        self._is_available = is_available

    def is_authentication_available(self) -> bool:
        return self._is_available

    def get_authentication_health_state(self) -> InfrastructureHealthState:
        return (
            InfrastructureHealthState.OPERATIONAL
            if self._is_available
            else InfrastructureHealthState.UNAVAILABLE
        )


class MockOptionalExternalDependency(IOptionalExternalDependency):
    """
    Configurable test double for any optional external dependency.
    Simulates timeouts, errors, auth failures, malformed payloads, and latency deterministically.
    """

    def __init__(
        self,
        name: str = "mock_external_dependency",
        dep_type: DependencyType = DependencyType.VOICE_TRANSCRIPTION,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        allows_continuation: bool = True,
        timeout_seconds: Optional[float] = 5.0,
    ) -> None:
        self._name = name
        self._dep_type = dep_type
        self._health_status = health_status
        self._reason_code = reason_code
        self._allows_continuation = allows_continuation
        self._timeout_seconds = timeout_seconds

    @property
    def dependency_name(self) -> str:
        return self._name

    @property
    def dependency_type(self) -> DependencyType:
        return self._dep_type

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return self._allows_continuation

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return self._timeout_seconds

    def simulate_failure(
        self,
        status: DependencyHealthStatus,
        reason_code: TechnicalReasonCode,
    ) -> None:
        self._health_status = status
        self._reason_code = reason_code


class MockVoiceTranscriptionAdapter(IVoiceTranscriptionAdapter):
    """Test double for Voice Transcription."""

    def __init__(
        self,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
    ) -> None:
        self._health_status = health_status
        self._reason_code = reason_code

    @property
    def dependency_name(self) -> str:
        return "mock_voice_transcription"

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return 3.0


class MockNarrativeGenerationAdapter(INarrativeGenerationAdapter):
    """Test double for Narrative Generation."""

    def __init__(
        self,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
    ) -> None:
        self._health_status = health_status
        self._reason_code = reason_code

    @property
    def dependency_name(self) -> str:
        return "mock_narrative_generation"

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return 4.0


class MockVoiceSynthesisAdapter(IVoiceSynthesisAdapter):
    """Test double for Voice Synthesis."""

    def __init__(
        self,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
    ) -> None:
        self._health_status = health_status
        self._reason_code = reason_code

    @property
    def dependency_name(self) -> str:
        return "mock_voice_synthesis"

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return 2.5


class MockLinguisticServiceAdapter(ILinguisticServiceAdapter):
    """Test double for Linguistic Services."""

    def __init__(
        self,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
    ) -> None:
        self._health_status = health_status
        self._reason_code = reason_code

    @property
    def dependency_name(self) -> str:
        return "mock_linguistic_service"

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return 2.0


class MockRemoteIntegrationAdapter(IRemoteIntegrationAdapter):
    """Test double for Remote Integrations."""

    def __init__(
        self,
        health_status: DependencyHealthStatus = DependencyHealthStatus.HEALTHY,
        reason_code: TechnicalReasonCode = TechnicalReasonCode.LOCAL_CORE_HEALTHY,
    ) -> None:
        self._health_status = health_status
        self._reason_code = reason_code

    @property
    def dependency_name(self) -> str:
        return "mock_remote_integration"

    def check_health(self) -> DependencyHealthStatus:
        return self._health_status

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return self._reason_code

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return 5.0
