"""
Unit tests for Triage Eligibility State Machine and State Transitions.
Tests deterministic state transitions, failure escalation hierarchy,
immutable result structures, and strictly guarantees absence of ESI, diagnoses, or predictive outputs.
"""
from datetime import datetime, timedelta, timezone

import pytest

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
from core.clinical_capture.states import (
    TriageEligibilityState,
)
from core.clinical_capture.validators import evaluate_clinical_capture_mds
from core.tests.fixtures import (
    ExplicitTestingSafetyPolicy,
    InMemoryDeduplicationRepository,
    InMemoryDirectoryEncounterVerifier,
)


def _make_base_mds(now: datetime) -> ClinicalCaptureMDS:
    return ClinicalCaptureMDS(
        patient_id="PAT-STATE-01",
        encounter_id="ENC-STATE-01",
        age_years=50.0,
        chief_complaint="Severe central chest tightness",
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
            original_value="78",
            original_unit="bpm",
            canonical_value=78.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="130",
            original_unit="mmHg",
            canonical_value=130.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        diastolic_bp=VitalObservation(
            original_value="82",
            original_unit="mmHg",
            canonical_value=82.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="16",
            original_unit="rpm",
            canonical_value=16.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        spo2=VitalObservation(
            original_value="98",
            original_unit="%",
            canonical_value=98.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="36.9",
            original_unit="°C",
            canonical_value=36.9,
            timestamp=now,
            source="manual",
            device_info="Philips",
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
            original_value="6",
            canonical_value=6.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
    )


def _get_harness():
    v = InMemoryDirectoryEncounterVerifier()
    v.register_active_encounter("PAT-STATE-01", "ENC-STATE-01", {"NURSE-1"})
    d = InMemoryDeduplicationRepository()
    p = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    return v, d, p


# ─────────────────────────────────────────────────────────────
# 1. Successful Transition to ELIGIBLE_FOR_AUTOMATED_TRIAGE
# ─────────────────────────────────────────────────────────────

def test_transition_to_eligible():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds, v, d, p, reference_time=now)
    assert result.state == TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE
    assert result.is_eligible is True
    assert len(result.blocked_variables) == 0
    assert isinstance(result.reasons, tuple)
    assert isinstance(result.blocked_variables, tuple)


# ─────────────────────────────────────────────────────────────
# 2. Transition to NEEDS_MEASUREMENT (Expired Vital)
# ─────────────────────────────────────────────────────────────

def test_transition_to_needs_measurement_on_expired_vital():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    expired_hr = mds.heart_rate.model_copy(
        update={"timestamp": now - timedelta(minutes=40)}
    )
    mds_expired = mds.model_copy(update={"heart_rate": expired_hr})
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds_expired, v, d, p, reference_time=now)
    assert result.state == TriageEligibilityState.NEEDS_MEASUREMENT
    assert result.is_eligible is False
    assert "heart_rate" in result.blocked_variables


# ─────────────────────────────────────────────────────────────
# 3. Transition to CRITICAL_MEASUREMENT_RECHECK (Ambiguous Unit/Artifact)
# ─────────────────────────────────────────────────────────────

def test_transition_to_critical_measurement_recheck():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    ambiguous_temp = mds.temperature.model_copy(
        update={"original_unit": None, "canonical_value": None}
    )
    mds_ambiguous = mds.model_copy(update={"temperature": ambiguous_temp})
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds_ambiguous, v, d, p, reference_time=now)
    assert result.state == TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK
    assert result.is_eligible is False
    assert "temperature" in result.blocked_variables


# ─────────────────────────────────────────────────────────────
# 4. Transition to MANUAL_TRIAGE_REQUIRED (Hemodynamic / Verification)
# ─────────────────────────────────────────────────────────────

def test_transition_to_manual_triage_on_hemodynamic_inversion():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    inverted_sbp = mds.systolic_bp.model_copy(
        update={"original_value": "70", "canonical_value": 70.0}
    )
    inverted_dbp = mds.diastolic_bp.model_copy(
        update={"original_value": "85", "canonical_value": 85.0}
    )
    mds_inverted = mds.model_copy(
        update={"systolic_bp": inverted_sbp, "diastolic_bp": inverted_dbp}
    )
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds_inverted, v, d, p, reference_time=now)
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.is_eligible is False


# ─────────────────────────────────────────────────────────────
# 5. Escalation Hierarchy
# ─────────────────────────────────────────────────────────────

def test_hierarchy_manual_triage_overrides_critical_recheck():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    ambiguous_temp = mds.temperature.model_copy(
        update={"original_unit": None, "canonical_value": None}
    )
    mds_both = mds.model_copy(update={"temperature": ambiguous_temp})
    empty_verifier = InMemoryDirectoryEncounterVerifier()
    d = InMemoryDeduplicationRepository()
    p = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    result = evaluate_clinical_capture_mds(mds_both, empty_verifier, d, p, reference_time=now)
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED


# ─────────────────────────────────────────────────────────────
# 6. Strict Guarantee of No ESI or Predictive Decision Output
# ─────────────────────────────────────────────────────────────

def test_eligibility_result_contains_no_esi_or_clinical_decision():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds, v, d, p, reference_time=now)

    assert not hasattr(result, "esi_level")
    assert not hasattr(result, "esi_score")
    assert not hasattr(result, "diagnosis")
    assert not hasattr(result, "treatment")
    assert not hasattr(result, "priority_queue")
    assert not hasattr(result, "ebm_prediction")


def test_eligibility_result_reasons_and_blocked_vars_immutable():
    now = datetime(2026, 9, 20, 14, 0, 0, tzinfo=timezone.utc)
    mds = _make_base_mds(now)
    v, d, p = _get_harness()
    result = evaluate_clinical_capture_mds(mds, v, d, p, reference_time=now)

    with pytest.raises((AttributeError, TypeError)):
        result.reasons.append("illegal_reason")  # type: ignore

    with pytest.raises((AttributeError, TypeError)):
        result.blocked_variables.append("illegal_var")  # type: ignore
