"""
Comprehensive Unit, Contract, Safety Invariant, and Structural Import Tests
for Phase 2 Clinical Resilience, External Dependency Isolation, and Kill Switch.
Conforms strictly to Clinical Safety Case MDS and zero-PHI governance.
"""
import ast
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.clinical_capture.deduplication import FailClosedDeduplicationRepository
from core.clinical_capture.encounter_verifier import FailClosedEncounterVerifier
from core.clinical_capture.models import (
    AVPULevel,
    CaptureSource,
    ClinicalCaptureMDS,
    ConsciousnessObservation,
    PainScoreObservation,
    SupplementalOxygenObservation,
    SupplementalOxygenType,
    VitalObservation,
    VitalSignQuality,
)
from core.clinical_capture.policy import UnapprovedDraftSafetyPolicy
from core.clinical_capture.states import (
    TriageEligibilityResult,
    TriageEligibilityState,
)
from core.clinical_capture.validators import evaluate_clinical_capture_mds
from core.clinical_resilience.dependencies import (
    DependencyClassification,
    DependencyHealthStatus,
    DisabledLinguisticServiceAdapter,
    DisabledNarrativeGenerationAdapter,
    DisabledRemoteIntegrationAdapter,
    DisabledVoiceSynthesisAdapter,
    DisabledVoiceTranscriptionAdapter,
)
from core.clinical_resilience.engine import LocalResilienceEvaluator
from core.clinical_resilience.events import (
    AllowlistedEventMetadata,
    DependencyType,
    SanitizedTechnicalEvent,
    TechnicalReasonCode,
    TechnicalSeverity,
)
from core.clinical_resilience.infrastructure import (
    FailClosedLocalAuthenticationHealth,
    FailClosedLocalPersistenceHealth,
    InfrastructureHealthState,
)
from core.clinical_resilience.kill_switch import (
    FailClosedKillSwitchAuthority,
    KillSwitchAuditMetadata,
    KillSwitchStatus,
)
from core.clinical_resilience.states import (
    ResilienceEvaluationResult,
    ResilienceTechnicalEvidence,
    ResilienceTechnicalState,
)
from core.tests.fixtures import (
    ExplicitTestingSafetyPolicy,
    InMemoryDeduplicationRepository,
    InMemoryDirectoryEncounterVerifier,
    InMemoryKillSwitchAuthority,
    InMemoryLocalAuthenticationHealth,
    InMemoryLocalPersistenceHealth,
    MockLinguisticServiceAdapter,
    MockNarrativeGenerationAdapter,
    MockOptionalExternalDependency,
    MockRemoteIntegrationAdapter,
    MockVoiceSynthesisAdapter,
    MockVoiceTranscriptionAdapter,
)

# ==============================================================================
# Shared constants for test data (technical, non-clinical identifiers)
# ==============================================================================

_OPERATOR = "NURSE-TECH-01"
_PATIENT = "PAT-9901"
_ENCOUNTER = "ENC-7701"
_DEVICE = "monitor_unit_a"
_SOURCE = CaptureSource.MANUAL_NURSE_ENTRY.value


def _build_vital(
    value: str,
    unit: str,
    canonical: float,
    ref: datetime,
    seq: int = 1,
) -> VitalObservation:
    """Construct a valid VitalObservation with all required Phase 1 fields."""
    return VitalObservation(
        original_value=value,
        original_unit=unit,
        canonical_value=canonical,
        timestamp=ref,
        source=_SOURCE,
        device_info=_DEVICE,
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id=_OPERATOR,
        measurement_sequence=seq,
    )


def _build_valid_eligible_phase1_mds(reference_time: datetime) -> ClinicalCaptureMDS:
    """
    Build a complete, valid ClinicalCaptureMDS using real Phase 1 field names.
    All required sub-model fields are explicitly supplied.
    """
    return ClinicalCaptureMDS(
        patient_id=_PATIENT,
        encounter_id=_ENCOUNTER,
        age_years=45.0,
        chief_complaint="Chest pain and shortness of breath",
        heart_rate=_build_vital("76", "bpm", 76.0, reference_time, seq=1),
        systolic_bp=_build_vital("120", "mmHg", 120.0, reference_time, seq=2),
        diastolic_bp=_build_vital("80", "mmHg", 80.0, reference_time, seq=3),
        respiratory_rate=_build_vital("16", "rpm", 16.0, reference_time, seq=4),
        spo2=_build_vital("98", "%", 98.0, reference_time, seq=5),
        temperature=_build_vital("36.8", "°C", 36.8, reference_time, seq=6),
        consciousness=ConsciousnessObservation(
            original_value="alert",
            scale_type="avpu",
            avpu_value=AVPULevel.ALERT,
            timestamp=reference_time,
            source=_SOURCE,
            device_info="clinical_assessment",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id=_OPERATOR,
            measurement_sequence=7,
        ),
        supplemental_oxygen=SupplementalOxygenObservation(
            oxygen_therapy_type=SupplementalOxygenType.ROOM_AIR,
            is_on_supplemental_oxygen=False,
            original_value="room_air",
            timestamp=reference_time,
            source=_SOURCE,
            device_info="respiratory_circuit",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id=_OPERATOR,
            measurement_sequence=8,
        ),
        pain_score=PainScoreObservation(
            is_assessed=True,
            original_value="2",
            canonical_value=2.0,
            timestamp=reference_time,
            source=_SOURCE,
            device_info="clinical_scale",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id=_OPERATOR,
            measurement_sequence=9,
        ),
    )


def _create_eligible_phase1_result(now: datetime) -> TriageEligibilityResult:
    """
    Produce an ELIGIBLE Phase 1 result using an approved test harness policy,
    an in-memory encounter verifier, and an in-memory deduplication repository.
    The deduplication repo is injected explicitly so that the eligible path is
    exercised (FailClosedDeduplicationRepository would force MANUAL_TRIAGE_REQUIRED).
    """
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter(_PATIENT, _ENCOUNTER, {_OPERATOR})
    dedup = InMemoryDeduplicationRepository()
    mds = _build_valid_eligible_phase1_mds(now)
    result = evaluate_clinical_capture_mds(
        mds=mds,
        safety_policy=policy,
        encounter_verifier=verifier,
        deduplication_repo=dedup,
        reference_time=now,
    )
    assert result.state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE, (
        f"Expected ELIGIBLE but got {result.state.value}. Reasons: {result.reasons}"
    )
    return result


# ==============================================================================
# 1. Local Core Operational Offline Tests
# ==============================================================================

def test_local_core_operational_without_external_dependencies() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    resilience_result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert resilience_result.technical_state == ResilienceTechnicalState.LOCAL_CORE_AVAILABLE
    assert resilience_result.effective_triage_state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE
    assert resilience_result.local_core_healthy is True
    assert TechnicalReasonCode.LOCAL_CORE_HEALTHY in resilience_result.reason_codes
    assert resilience_result.technical_evidence.persistence_health_state == InfrastructureHealthState.OPERATIONAL.value
    assert resilience_result.technical_evidence.authentication_health_state == InfrastructureHealthState.OPERATIONAL.value
    assert resilience_result.technical_evidence.kill_switch_status == KillSwitchStatus.INACTIVE.value
    assert len(resilience_result.technical_evidence.degraded_external_dependencies) == 0


def test_production_offline_disabled_adapters_operate_safely() -> None:
    transcription = DisabledVoiceTranscriptionAdapter()
    narrative = DisabledNarrativeGenerationAdapter()
    synthesis = DisabledVoiceSynthesisAdapter()
    linguistic = DisabledLinguisticServiceAdapter()
    remote = DisabledRemoteIntegrationAdapter()

    assert transcription.classification == DependencyClassification.OPTIONAL_EXTERNAL
    assert transcription.check_health() == DependencyHealthStatus.UNAVAILABLE
    assert transcription.allows_local_continuation is True
    assert transcription.timeout_policy_seconds is None

    assert narrative.check_health() == DependencyHealthStatus.UNAVAILABLE
    assert synthesis.check_health() == DependencyHealthStatus.UNAVAILABLE
    assert linguistic.check_health() == DependencyHealthStatus.UNAVAILABLE
    assert remote.check_health() == DependencyHealthStatus.UNAVAILABLE


# ==============================================================================
# 2. Optional External Dependency Degradation Tests
# ==============================================================================

def test_voice_transcription_timeout_triggers_external_degraded() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_voice = MockVoiceTranscriptionAdapter(
        health_status=DependencyHealthStatus.TIMEOUT,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_voice,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED
    assert result.effective_triage_state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE
    assert result.local_core_healthy is True
    assert "mock_voice_transcription" in result.technical_evidence.degraded_external_dependencies
    assert TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT in result.reason_codes


def test_narrative_generation_error_triggers_external_degraded() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_narrative = MockNarrativeGenerationAdapter(
        health_status=DependencyHealthStatus.DEGRADED,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_ERROR,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_narrative,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED
    assert result.effective_triage_state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE
    assert "mock_narrative_generation" in result.technical_evidence.degraded_external_dependencies
    assert TechnicalReasonCode.EXTERNAL_DEPENDENCY_ERROR in result.reason_codes


def test_voice_synthesis_auth_failure_triggers_external_degraded() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_synth = MockVoiceSynthesisAdapter(
        health_status=DependencyHealthStatus.AUTH_ERROR,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_AUTH_ERROR,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_synth,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED
    assert TechnicalReasonCode.EXTERNAL_DEPENDENCY_AUTH_ERROR in result.reason_codes


def test_linguistic_service_malformed_response_triggers_external_degraded() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_ling = MockLinguisticServiceAdapter(
        health_status=DependencyHealthStatus.MALFORMED_RESPONSE,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_ling,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED
    assert TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD in result.reason_codes


def test_remote_integration_unavailable_triggers_external_degraded() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_remote = MockRemoteIntegrationAdapter(
        health_status=DependencyHealthStatus.UNAVAILABLE,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_remote,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.EXTERNAL_DEPENDENCY_DEGRADED
    assert "mock_remote_integration" in result.technical_evidence.degraded_external_dependencies


# ==============================================================================
# 3. Phase 1 Preservation & Escalation Invariants
# ==============================================================================

def test_external_failure_never_relaxes_phase1_needs_measurement() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_failing_dep = MockOptionalExternalDependency(
        name="voice_transcription",
        dep_type=DependencyType.VOICE_TRANSCRIPTION,
        health_status=DependencyHealthStatus.TIMEOUT,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
    )

    phase1_needs = TriageEligibilityResult(
        state=TriageEligibilityState.NEEDS_MEASUREMENT,
        reasons=("Missing vital sign",),
        blocked_variables=("spo2",),
        evaluated_at=now,
    )
    result = evaluator.evaluate(
        phase1_result=phase1_needs,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_failing_dep,),
        reference_time=now,
    )
    assert result.effective_triage_state == TriageEligibilityState.NEEDS_MEASUREMENT


def test_external_failure_never_relaxes_phase1_critical_recheck() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_failing_dep = MockOptionalExternalDependency(
        name="voice_transcription",
        dep_type=DependencyType.VOICE_TRANSCRIPTION,
        health_status=DependencyHealthStatus.TIMEOUT,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
    )

    phase1_recheck = TriageEligibilityResult(
        state=TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK,
        reasons=("Out of plausible bounds",),
        blocked_variables=("heart_rate",),
        evaluated_at=now,
    )
    result = evaluator.evaluate(
        phase1_result=phase1_recheck,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_failing_dep,),
        reference_time=now,
    )
    assert result.effective_triage_state == TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK


def test_external_failure_never_relaxes_phase1_manual_triage_required() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)
    mock_failing_dep = MockOptionalExternalDependency(
        name="voice_transcription",
        dep_type=DependencyType.VOICE_TRANSCRIPTION,
        health_status=DependencyHealthStatus.TIMEOUT,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
    )

    phase1_manual = TriageEligibilityResult(
        state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
        reasons=("Hemodynamic inversion detected",),
        blocked_variables=("systolic_bp", "diastolic_bp"),
        evaluated_at=now,
    )
    result = evaluator.evaluate(
        phase1_result=phase1_manual,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_failing_dep,),
        reference_time=now,
    )
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.technical_state == ResilienceTechnicalState.MANUAL_TRIAGE_REQUIRED


# ==============================================================================
# 4. Local Infrastructure Degradation & Fail-Closed Gating
# ==============================================================================

def test_degraded_persistence_forces_manual_triage_required() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=False)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.PERSISTENCE_DEGRADED
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.local_core_healthy is False
    assert TechnicalReasonCode.PERSISTENCE_LAYER_UNAVAILABLE in result.reason_codes


def test_degraded_authentication_forces_manual_triage_required() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=False)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.AUTHENTICATION_DEGRADED
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.local_core_healthy is False
    assert TechnicalReasonCode.AUTHENTICATION_SERVICE_UNAVAILABLE in result.reason_codes


def test_default_production_infrastructure_is_fail_closed() -> None:
    persistence = FailClosedLocalPersistenceHealth()
    auth = FailClosedLocalAuthenticationHealth()

    assert persistence.is_persistence_available() is False
    assert persistence.get_persistence_health_state() == InfrastructureHealthState.UNAVAILABLE_FAIL_CLOSED

    assert auth.is_authentication_available() is False
    assert auth.get_authentication_health_state() == InfrastructureHealthState.UNAVAILABLE_FAIL_CLOSED


def test_phase1_encounter_verifier_unavailable_propagates_manual_triage() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    verifier = FailClosedEncounterVerifier()
    dedup = InMemoryDeduplicationRepository()
    mds = _build_valid_eligible_phase1_mds(now)

    phase1_result = evaluate_clinical_capture_mds(
        mds=mds,
        safety_policy=policy,
        encounter_verifier=verifier,
        deduplication_repo=dedup,
        reference_time=now,
    )
    assert phase1_result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED

    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.technical_state == ResilienceTechnicalState.MANUAL_TRIAGE_REQUIRED


def test_phase1_deduplication_unavailable_propagates_manual_triage() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter(_PATIENT, _ENCOUNTER, {_OPERATOR})
    dedup = FailClosedDeduplicationRepository()
    mds = _build_valid_eligible_phase1_mds(now)

    phase1_result = evaluate_clinical_capture_mds(
        mds=mds,
        safety_policy=policy,
        encounter_verifier=verifier,
        deduplication_repo=dedup,
        reference_time=now,
    )
    assert phase1_result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED

    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED


def test_phase1_unapproved_clinical_policy_blocks_automation() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    policy = UnapprovedDraftSafetyPolicy()
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter(_PATIENT, _ENCOUNTER, {_OPERATOR})
    dedup = InMemoryDeduplicationRepository()
    mds = _build_valid_eligible_phase1_mds(now)

    phase1_result = evaluate_clinical_capture_mds(
        mds=mds,
        safety_policy=policy,
        encounter_verifier=verifier,
        deduplication_repo=dedup,
        reference_time=now,
    )
    assert phase1_result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED

    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED


# ==============================================================================
# 5. Technical Kill Switch Invariant Tests
# ==============================================================================

def test_kill_switch_active_forces_manual_triage_required() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.ACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.KILL_SWITCH_ACTIVE
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.local_core_healthy is False
    assert TechnicalReasonCode.KILL_SWITCH_ACTIVE in result.reason_codes


def test_kill_switch_authority_unavailable_forces_manual_triage_required() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = FailClosedKillSwitchAuthority()

    assert kill_switch.get_status() == KillSwitchStatus.UNAVAILABLE_FAIL_CLOSED
    assert kill_switch.is_automation_prohibited() is True

    audit_meta: KillSwitchAuditMetadata = kill_switch.get_audit_metadata()
    assert audit_meta.is_fail_closed_fallback is True
    assert audit_meta.authority_identifier == "FAIL_CLOSED_DEFAULT_AUTHORITY"

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.KILL_SWITCH_ACTIVE
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.local_core_healthy is False
    assert TechnicalReasonCode.KILL_SWITCH_AUTHORITY_UNAVAILABLE in result.reason_codes


# ==============================================================================
# 6. Safety Invariants, Anti-PHI, and Immutability Tests
# ==============================================================================

def test_result_evidence_forbids_extra_clinical_fields() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)

    with pytest.raises(ValidationError):
        ResilienceTechnicalEvidence(
            persistence_health_state="operational",
            authentication_health_state="operational",
            kill_switch_status="inactive",
            degraded_external_dependencies=(),
            audit_correlation_id=str(uuid.uuid4()),
            esi_level=2,  # type: ignore
        )

    with pytest.raises(ValidationError):
        evidence = ResilienceTechnicalEvidence(
            persistence_health_state="operational",
            authentication_health_state="operational",
            kill_switch_status="inactive",
            degraded_external_dependencies=(),
            audit_correlation_id=str(uuid.uuid4()),
        )
        ResilienceEvaluationResult(
            technical_state=ResilienceTechnicalState.LOCAL_CORE_AVAILABLE,
            effective_triage_state=TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE,
            local_core_healthy=True,
            reason_codes=(TechnicalReasonCode.LOCAL_CORE_HEALTHY,),
            evaluated_at=now,
            technical_evidence=evidence,
            diagnosis="Pneumonia",  # type: ignore
        )


def test_sanitized_technical_event_rejects_free_text_reason_code() -> None:
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            component_name="clinical_resilience",
            reason_code="PATIENT_CHEST_PAIN_DETECTED",  # type: ignore
            severity=TechnicalSeverity.ERROR,
        )


def test_sanitized_technical_event_rejects_phi_component_name() -> None:
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            component_name="patient_vitals_logger",
            reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            severity=TechnicalSeverity.INFO,
        )

    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            component_name="secret_token_manager",
            reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            severity=TechnicalSeverity.INFO,
        )


def test_allowlisted_metadata_rejects_arbitrary_keys() -> None:
    with pytest.raises(ValidationError):
        AllowlistedEventMetadata(
            raw_patient_id="12345",  # type: ignore
        )


def test_valid_sanitized_event_renders_static_template() -> None:
    meta = AllowlistedEventMetadata(
        dependency_type=DependencyType.VOICE_TRANSCRIPTION,
        http_status_category=503,
        retry_count=2,
        is_timeout=True,
        latency_bucket_ms=3000,
        circuit_breaker_open=True,
        local_fallback_engaged=True,
    )
    event = SanitizedTechnicalEvent.create(
        component_name="voice_adapter",
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
        severity=TechnicalSeverity.WARNING,
        metadata=meta,
    )
    message = event.render_message()
    assert "Optional external dependency timed out." in message
    assert "patient" not in message.lower()
    assert "encounter" not in message.lower()


def test_correlation_id_is_system_generated_and_unique() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    res1 = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )
    res2 = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    id1 = res1.technical_evidence.audit_correlation_id
    id2 = res2.technical_evidence.audit_correlation_id
    assert id1 != id2
    uuid.UUID(id1)
    uuid.UUID(id2)


def test_caller_cannot_inject_event_id_raises_validation_error() -> None:
    """
    Contract: supplying event_id directly to the constructor must raise ValidationError.
    """
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            event_id="patient-linked-id-attempt",
            component_name="resilience_core",
            reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            severity=TechnicalSeverity.INFO,
        )


def test_caller_cannot_inject_correlation_id_raises_validation_error() -> None:
    """
    Contract: supplying correlation_id directly to the constructor must raise ValidationError.
    """
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            correlation_id="encounter-linked-id-attempt",
            component_name="resilience_core",
            reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            severity=TechnicalSeverity.INFO,
        )


def test_caller_cannot_inject_both_ids_raises_validation_error() -> None:
    """
    Contract: supplying both event_id and correlation_id must raise ValidationError.
    """
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent(
            event_id="patient-123",
            correlation_id="encounter-456",
            component_name="resilience_core",
            reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            severity=TechnicalSeverity.INFO,
        )


def test_model_validate_with_injected_ids_raises_validation_error() -> None:
    """
    Contract: model_validate with caller-supplied event_id or correlation_id
    must also raise ValidationError, not silently accept or replace.
    """
    with pytest.raises(ValidationError):
        SanitizedTechnicalEvent.model_validate({
            "event_id": "patient-123",
            "correlation_id": "encounter-456",
            "component_name": "resilience_core",
            "reason_code": TechnicalReasonCode.LOCAL_CORE_HEALTHY,
            "severity": TechnicalSeverity.INFO,
        })


def test_system_generated_ids_are_valid_uuid4() -> None:
    """
    Contract: SanitizedTechnicalEvent.create() produces valid UUID v4 values
    for event_id and correlation_id without any caller input.
    """
    event = SanitizedTechnicalEvent.create(
        component_name="resilience_core",
        reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        severity=TechnicalSeverity.INFO,
    )
    uuid.UUID(event.event_id, version=4)
    uuid.UUID(event.correlation_id, version=4)


def test_two_system_generated_events_have_distinct_event_ids() -> None:
    """
    Contract: every SanitizedTechnicalEvent produced by the system has a unique event_id.
    """
    event_a = SanitizedTechnicalEvent.create(
        component_name="resilience_core",
        reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        severity=TechnicalSeverity.INFO,
    )
    event_b = SanitizedTechnicalEvent.create(
        component_name="resilience_core",
        reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        severity=TechnicalSeverity.INFO,
    )
    assert event_a.event_id != event_b.event_id


def test_two_system_generated_events_have_distinct_correlation_ids() -> None:
    """
    Contract: every SanitizedTechnicalEvent produced by the system has a unique correlation_id.
    """
    event_a = SanitizedTechnicalEvent.create(
        component_name="resilience_core",
        reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        severity=TechnicalSeverity.INFO,
    )
    event_b = SanitizedTechnicalEvent.create(
        component_name="resilience_core",
        reason_code=TechnicalReasonCode.LOCAL_CORE_HEALTHY,
        severity=TechnicalSeverity.INFO,
    )
    assert event_a.correlation_id != event_b.correlation_id


def test_valid_event_preserves_anti_phi_controls_and_static_template() -> None:
    """
    Contract: a valid SanitizedTechnicalEvent created via create() preserves
    all anti-PHI controls and renders from the static template only.
    """
    meta = AllowlistedEventMetadata(
        dependency_type=DependencyType.VOICE_TRANSCRIPTION,
        http_status_category=503,
        is_timeout=True,
        local_fallback_engaged=True,
    )
    event = SanitizedTechnicalEvent.create(
        component_name="voice_adapter",
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
        severity=TechnicalSeverity.WARNING,
        metadata=meta,
    )
    message = event.render_message()
    assert "Optional external dependency timed out." in message
    assert "patient" not in message.lower()
    assert "encounter" not in message.lower()
    uuid.UUID(event.event_id, version=4)
    uuid.UUID(event.correlation_id, version=4)


def test_resilience_evaluation_result_and_evidence_are_deeply_immutable() -> None:
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_result = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.INACTIVE)

    result = evaluator.evaluate(
        phase1_result=phase1_result,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    with pytest.raises((ValidationError, TypeError)):
        result.local_core_healthy = False  # type: ignore

    with pytest.raises((ValidationError, TypeError)):
        result.technical_evidence.persistence_health_state = "offline"  # type: ignore


# ==============================================================================
# 7. Structural Imports & Dependency Isolation Tests
# ==============================================================================

def test_production_code_does_not_import_test_fixtures() -> None:
    """Ensures production packages never import from core.tests."""
    root = Path(__file__).resolve().parent.parent
    production_dirs = [root / "clinical_capture", root / "clinical_resilience"]

    for pdir in production_dirs:
        for py_file in pdir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "core.tests" not in alias.name, (
                            f"Illegal test import '{alias.name}' in production file {py_file.name}"
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "core.tests" not in mod, (
                        f"Illegal test import from '{mod}' in production file {py_file.name}"
                    )


def test_production_resilience_code_has_no_http_network_or_provider_sdk_imports() -> None:
    """Ensures the resilience core contains no network/HTTP or provider SDK imports."""
    root = Path(__file__).resolve().parent.parent / "clinical_resilience"
    forbidden_modules = {
        "requests", "httpx", "aiohttp", "urllib.request", "socket",
        "http.client", "openai", "anthropic", "google", "azure", "boto3",
    }

    for py_file in root.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_mod = alias.name.split(".")[0]
                    assert top_mod not in forbidden_modules, (
                        f"Forbidden network/SDK import '{alias.name}' found in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top_mod = mod.split(".")[0]
                assert top_mod not in forbidden_modules, (
                    f"Forbidden network/SDK import from '{mod}' found in {py_file.name}"
                )


# ==============================================================================
# 8. Adversarial Combinations & Priority Hierarchy Tests
# ==============================================================================

def test_simultaneous_adversarial_failures_kill_switch_dominates_all() -> None:
    """
    Adversarial scenario: kill switch ACTIVE + persistence DOWN + auth DOWN +
    external dependency TIMED OUT + Phase 1 already MANUAL_TRIAGE_REQUIRED.
    Kill switch gate must fire first and return KILL_SWITCH_ACTIVE.
    """
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=False)
    auth = InMemoryLocalAuthenticationHealth(is_available=False)
    kill_switch = InMemoryKillSwitchAuthority(status=KillSwitchStatus.ACTIVE)
    mock_failing_dep = MockOptionalExternalDependency(
        name="voice_transcription",
        dep_type=DependencyType.VOICE_TRANSCRIPTION,
        health_status=DependencyHealthStatus.TIMEOUT,
        reason_code=TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT,
    )

    phase1_manual = TriageEligibilityResult(
        state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
        reasons=("Clinical policy pending approval",),
        blocked_variables=(),
        evaluated_at=now,
    )

    result = evaluator.evaluate(
        phase1_result=phase1_manual,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(mock_failing_dep,),
        reference_time=now,
    )

    assert result.technical_state == ResilienceTechnicalState.KILL_SWITCH_ACTIVE
    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.local_core_healthy is False
    assert TechnicalReasonCode.KILL_SWITCH_ACTIVE in result.reason_codes


def test_manual_triage_required_prevails_over_all_less_restrictive_states() -> None:
    """
    Safety priority test: MANUAL_TRIAGE_REQUIRED must dominate when kill switch
    authority is unavailable, even when Phase 1 appears eligible.
    """
    now = datetime(2026, 9, 19, 10, 0, 0, tzinfo=timezone.utc)
    phase1_eligible = _create_eligible_phase1_result(now)
    evaluator = LocalResilienceEvaluator()
    persistence = InMemoryLocalPersistenceHealth(is_available=True)
    auth = InMemoryLocalAuthenticationHealth(is_available=True)
    # FailClosedKillSwitchAuthority always prohibits automation
    kill_switch = FailClosedKillSwitchAuthority()

    result = evaluator.evaluate(
        phase1_result=phase1_eligible,
        persistence_health=persistence,
        auth_health=auth,
        kill_switch_authority=kill_switch,
        external_dependencies=(),
        reference_time=now,
    )

    assert result.effective_triage_state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.technical_state == ResilienceTechnicalState.KILL_SWITCH_ACTIVE
