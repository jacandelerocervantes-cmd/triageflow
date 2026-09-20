"""
Unit tests for Clinical Capture MDS and Observation Contracts.
Validates immutable models, Pydantic v2 strictness, pain score governance,
vital observation structure, origin reliability, raw evidence preservation,
and strictly verifies absence of test double leaks in production modules.
"""
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

import core
import core.clinical_capture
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


def _make_valid_vital_obs(
    original_val: str = "120",
    original_unit: str = "mmHg",
    canonical_val: float = 120.0,
    quality: VitalSignQuality = VitalSignQuality.VERIFIED_CLINICAL,
    sequence: int = 1,
) -> VitalObservation:
    return VitalObservation(
        original_value=original_val,
        original_unit=original_unit,
        canonical_value=canonical_val,
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source=CaptureSource.MANUAL_NURSE_ENTRY.value,
        device_info="WelchAllyn_ProBP",
        quality=quality,
        operator_id="NURSE-042",
        measurement_sequence=sequence,
    )


# ─────────────────────────────────────────────────────────────
# 1. VitalObservation Structure and Immutability
# ─────────────────────────────────────────────────────────────

def test_vital_observation_valid_instantiation():
    obs = _make_valid_vital_obs(original_val="36.8", original_unit="°C", canonical_val=36.8)
    assert obs.original_value == "36.8"
    assert obs.original_unit == "°C"
    assert obs.canonical_value == 36.8
    assert obs.quality == VitalSignQuality.VERIFIED_CLINICAL
    assert obs.measurement_sequence == 1


def test_vital_observation_immutability():
    obs = _make_valid_vital_obs()
    with pytest.raises(ValidationError):
        obs.original_value = "140"  # type: ignore


def test_vital_observation_forbids_extra_fields():
    with pytest.raises(ValidationError):
        VitalObservation(
            original_value="120",
            original_unit="mmHg",
            canonical_value=120.0,
            timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
            source="manual",
            device_info="test",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
            unauthorized_field="malicious_payload",
        )


def test_vital_observation_rejects_naive_timestamp():
    with pytest.raises(ValidationError, match="timezone"):
        VitalObservation(
            original_value="120",
            original_unit="mmHg",
            canonical_value=120.0,
            timestamp=datetime(2026, 9, 20, 10, 0, 0),
            source="manual",
            device_info="test",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        )


# ─────────────────────────────────────────────────────────────
# 2. Origin Reliability and Privilege Escalation Prevention
# ─────────────────────────────────────────────────────────────

def test_patient_kiosk_origin_forced_to_unverified_quality():
    obs = VitalObservation(
        original_value="120",
        original_unit="mmHg",
        canonical_value=120.0,
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source=CaptureSource.PATIENT_KIOSK.value,
        device_info="kiosk_sensor",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="PATIENT_SELF",
        measurement_sequence=1,
    )
    assert obs.quality == VitalSignQuality.PATIENT_REPORTED_UNVERIFIED


def test_consciousness_patient_origin_forced_to_unverified():
    cons = ConsciousnessObservation(
        scale_type="avpu",
        original_value="Alert",
        avpu_value=AVPULevel.ALERT,
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source="patient_portal",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="PATIENT_SELF",
        measurement_sequence=1,
    )
    assert cons.quality == VitalSignQuality.PATIENT_REPORTED_UNVERIFIED


# ─────────────────────────────────────────────────────────────
# 3. Pain Score Governance Contract
# ─────────────────────────────────────────────────────────────

def test_pain_score_unassessed_preserves_none():
    pain = PainScoreObservation(
        is_assessed=False,
        original_value=None,
        canonical_value=None,
    )
    assert not pain.is_assessed
    assert pain.canonical_value is None
    assert pain.original_value is None


def test_pain_score_assessed_zero_distinct_from_unassessed():
    pain_zero = PainScoreObservation(
        is_assessed=True,
        original_value="0",
        canonical_value=0.0,
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source="manual",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    assert pain_zero.is_assessed is True
    assert pain_zero.canonical_value == 0.0
    assert pain_zero.original_value == "0"


def test_pain_score_unassessed_with_value_fails_validation():
    with pytest.raises(ValidationError, match="Unassessed pain score cannot have a canonical_value"):
        PainScoreObservation(
            is_assessed=False,
            original_value=None,
            canonical_value=0.0,
        )


def test_pain_score_out_of_range_rejected():
    with pytest.raises(ValidationError):
        PainScoreObservation(
            is_assessed=True,
            original_value="12",
            canonical_value=12.0,
            timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        )


# ─────────────────────────────────────────────────────────────
# 4. Supplemental Oxygen and Consciousness
# ─────────────────────────────────────────────────────────────

def test_supplemental_oxygen_room_air():
    supp_ox = SupplementalOxygenObservation(
        oxygen_therapy_type=SupplementalOxygenType.ROOM_AIR,
        is_on_supplemental_oxygen=False,
        original_value="Room Air 21%",
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source=CaptureSource.MANUAL_NURSE_ENTRY.value,
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    assert supp_ox.oxygen_therapy_type == SupplementalOxygenType.ROOM_AIR
    assert supp_ox.is_on_supplemental_oxygen is False


def test_consciousness_gcs_range():
    cons = ConsciousnessObservation(
        scale_type="gcs",
        original_value="GCS 14 (E4 V4 M6)",
        gcs_value=14,
        timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
        source="manual",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    assert cons.gcs_value == 14

    with pytest.raises(ValidationError):
        ConsciousnessObservation(
            scale_type="gcs",
            original_value="GCS 2",
            gcs_value=2,
            timestamp=datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc),
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        )


# ─────────────────────────────────────────────────────────────
# 5. Full MDS Creation and Audit Tuple Immutability
# ─────────────────────────────────────────────────────────────

def test_full_clinical_capture_mds_creation_and_audit_immutability():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    mds = ClinicalCaptureMDS(
        patient_id="PAT-99120",
        encounter_id="ENC-20260920-001",
        age_years=54.5,
        chief_complaint="Severe retrosternal chest pain radiating to left arm",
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
        heart_rate=_make_valid_vital_obs("88", "bpm", 88.0),
        systolic_bp=_make_valid_vital_obs("135", "mmHg", 135.0),
        diastolic_bp=_make_valid_vital_obs("85", "mmHg", 85.0),
        respiratory_rate=_make_valid_vital_obs("18", "rpm", 18.0),
        spo2=_make_valid_vital_obs("97", "%", 97.0),
        temperature=_make_valid_vital_obs("37.2", "°C", 37.2),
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
            original_value="8",
            canonical_value=8.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        raw_audit_log=({"event": "intake_received", "status": "pending"},),
    )
    assert mds.patient_id == "PAT-99120"
    assert isinstance(mds.raw_audit_log, tuple)

    with pytest.raises((AttributeError, TypeError)):
        mds.raw_audit_log.append({"event": "unauthorized_tampering"})  # type: ignore


# ─────────────────────────────────────────────────────────────
# 6. Absence of Testing Doubles in Public Production Modules
# ─────────────────────────────────────────────────────────────

def test_no_test_doubles_exported_in_production_package():
    """Confirms that production package exports strictly interfaces and fail-closed implementations."""
    forbidden_symbols = {
        "ExplicitTestingSafetyPolicy",
        "InMemoryDirectoryEncounterVerifier",
        "InMemoryDeduplicationRepository",
    }
    core_exports = set(core.__all__)
    capture_exports = set(core.clinical_capture.__all__)

    for forbidden in forbidden_symbols:
        assert forbidden not in core_exports
        assert forbidden not in capture_exports
        assert not hasattr(core, forbidden)
        assert not hasattr(core.clinical_capture, forbidden)
