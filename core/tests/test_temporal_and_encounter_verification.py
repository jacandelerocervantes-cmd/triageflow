"""
Unit tests for Temporal Integrity, Multidimensional Deduplication, and Encounter Verification.
Verifies fail-closed behavior on future timestamps, expired vitals, missing timezones,
stateful deduplication across distinct evaluation passes, and encounter directory verification.
"""
from datetime import datetime, timedelta, timezone

from core.clinical_capture.deduplication import (
    FailClosedDeduplicationRepository,
)
from core.clinical_capture.encounter_verifier import (
    FailClosedEncounterVerifier,
)
from core.clinical_capture.models import (
    AVPULevel,
    ClinicalCaptureMDS,
    ConsciousnessObservation,
    PainScoreObservation,
    SupplementalOxygenObservation,
    SupplementalOxygenType,
    VitalObservation,
    VitalSignQuality,
)
from core.clinical_capture.states import TriageEligibilityState
from core.clinical_capture.validators import (
    evaluate_clinical_capture_mds,
    validate_timestamp_temporal,
)
from core.tests.fixtures import (
    ExplicitTestingSafetyPolicy,
    InMemoryDeduplicationRepository,
    InMemoryDirectoryEncounterVerifier,
)


def _build_valid_mds(now: datetime, patient_id: str = "PAT-200", encounter_id: str = "ENC-200") -> ClinicalCaptureMDS:
    return ClinicalCaptureMDS(
        patient_id=patient_id,
        encounter_id=encounter_id,
        age_years=35.0,
        chief_complaint="Severe right lower quadrant abdominal pain",
        consciousness=ConsciousnessObservation(
            scale_type="avpu",
            original_value="Alert",
            avpu_value=AVPULevel.ALERT,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        heart_rate=VitalObservation(
            original_value="95",
            original_unit="bpm",
            canonical_value=95.0,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="125",
            original_unit="mmHg",
            canonical_value=125.0,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        diastolic_bp=VitalObservation(
            original_value="80",
            original_unit="mmHg",
            canonical_value=80.0,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="18",
            original_unit="rpm",
            canonical_value=18.0,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        spo2=VitalObservation(
            original_value="99",
            original_unit="%",
            canonical_value=99.0,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="37.5",
            original_unit="°C",
            canonical_value=37.5,
            timestamp=now,
            source="manual",
            device_info="Philips_IntelliVue",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        supplemental_oxygen=SupplementalOxygenObservation(
            oxygen_therapy_type=SupplementalOxygenType.ROOM_AIR,
            is_on_supplemental_oxygen=False,
            original_value="Room Air",
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        pain_score=PainScoreObservation(
            is_assessed=True,
            original_value="7",
            canonical_value=7.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
    )


def _get_testing_policy() -> ExplicitTestingSafetyPolicy:
    return ExplicitTestingSafetyPolicy(approved_by_test_harness=True)


# ─────────────────────────────────────────────────────────────
# 1. Temporal Validity (Future and Expired Timestamps)
# ─────────────────────────────────────────────────────────────

def test_future_timestamp_rejected():
    ref_time = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    future_ts = ref_time + timedelta(seconds=10)
    valid, err_type, err_msg = validate_timestamp_temporal(
        future_ts, ref_time, max_clock_skew_seconds=2.0, ttl_minutes=30.0
    )
    assert not valid
    assert err_type == "FUTURE_TIMESTAMP"
    assert "in the future" in err_msg


def test_expired_timestamp_rejected():
    ref_time = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    expired_ts = ref_time - timedelta(minutes=45)
    valid, err_type, err_msg = validate_timestamp_temporal(
        expired_ts, ref_time, max_clock_skew_seconds=2.0, ttl_minutes=30.0
    )
    assert not valid
    assert err_type == "EXPIRED"
    assert "exceeds TTL" in err_msg


def test_expired_vital_triggers_needs_measurement():
    ref_time = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    old_time = ref_time - timedelta(minutes=35)
    mds = _build_valid_mds(now=ref_time)
    mds_expired = mds.model_copy(
        update={
            "temperature": VitalObservation(
                original_value="37.5",
                original_unit="°C",
                canonical_value=37.5,
                timestamp=old_time,
                source="manual",
                device_info="Philips",
                quality=VitalSignQuality.VERIFIED_CLINICAL,
                operator_id="NURSE-1",
                measurement_sequence=1,
            )
        }
    )
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-200", "ENC-200", {"NURSE-1"})
    dedup = InMemoryDeduplicationRepository()
    policy = _get_testing_policy()
    result = evaluate_clinical_capture_mds(
        mds_expired, verifier, dedup, policy, reference_time=ref_time
    )
    assert result.state == TriageEligibilityState.NEEDS_MEASUREMENT
    assert any("temperature" in var for var in result.blocked_variables)


# ─────────────────────────────────────────────────────────────
# 2. Stateful Deduplication Across Separate Evaluations
# ─────────────────────────────────────────────────────────────

def test_stateful_deduplication_detects_duplicates_across_evaluations():
    now = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-200", "ENC-200", {"NURSE-1"})
    shared_dedup = InMemoryDeduplicationRepository()
    policy = _get_testing_policy()

    res1 = evaluate_clinical_capture_mds(mds, verifier, shared_dedup, policy, reference_time=now)
    assert res1.state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE

    res2 = evaluate_clinical_capture_mds(mds, verifier, shared_dedup, policy, reference_time=now)
    assert res2.state == TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK
    assert any("Duplicate observation detected" in r for r in res2.reasons)


def test_non_operational_deduplication_repo_forces_manual_triage():
    now = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-200", "ENC-200", {"NURSE-1"})
    fail_closed_dedup = FailClosedDeduplicationRepository()
    policy = _get_testing_policy()

    res = evaluate_clinical_capture_mds(mds, verifier, fail_closed_dedup, policy, reference_time=now)
    assert res.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert any("Deduplication repository is non-operational" in r for r in res.reasons)


# ─────────────────────────────────────────────────────────────
# 3. Patient-Encounter Verification Fail-Closed Behavior
# ─────────────────────────────────────────────────────────────

def test_production_default_verifier_is_fail_closed():
    now = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    dedup = InMemoryDeduplicationRepository()
    policy = _get_testing_policy()

    result = evaluate_clinical_capture_mds(
        mds, encounter_verifier=None, deduplication_repo=dedup, safety_policy=policy, reference_time=now
    )
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert any("Encounter verification failed" in r for r in result.reasons)
    assert not result.is_eligible


def test_fail_closed_verifier_explicit_call():
    now = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    fail_closed_verifier = FailClosedEncounterVerifier()
    dedup = InMemoryDeduplicationRepository()
    policy = _get_testing_policy()

    result = evaluate_clinical_capture_mds(
        mds, fail_closed_verifier, dedup, policy, reference_time=now
    )
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert any("Encounter verification failed" in r for r in result.reasons)


def test_encounter_verifier_patient_mismatch():
    now = datetime(2026, 9, 20, 12, 0, 0, tzinfo=timezone.utc)
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-999", "ENC-200", {"NURSE-1"})
    mds = _build_valid_mds(now, patient_id="PAT-200", encounter_id="ENC-200")
    dedup = InMemoryDeduplicationRepository()
    policy = _get_testing_policy()

    result = evaluate_clinical_capture_mds(mds, verifier, dedup, policy, reference_time=now)
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert any("Patient mismatch" in r for r in result.reasons)
