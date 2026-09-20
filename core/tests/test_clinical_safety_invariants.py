"""
Clinical Safety Invariants, Raw Evidence Immutability, and Contract Regression Tests.
Ensures that validators never mutate or discard raw evidence under any failure scenario,
that simultaneous complex multi-failure payloads resolve deterministically fail-closed,
and that exposed nested collections are strictly and recursively immutable.
"""
from datetime import datetime, timezone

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
from core.clinical_capture.states import TriageEligibilityState
from core.clinical_capture.validators import evaluate_clinical_capture_mds
from core.tests.fixtures import (
    ExplicitTestingSafetyPolicy,
    InMemoryDeduplicationRepository,
    InMemoryDirectoryEncounterVerifier,
)


def test_raw_data_preservation_under_total_vital_corruption():
    """Even if every vital sign is corrupted or contradictory, raw values remain in audit_evidence."""
    now = datetime(2026, 9, 20, 16, 0, 0, tzinfo=timezone.utc)
    mds = ClinicalCaptureMDS(
        patient_id="PAT-CORRUPT",
        encounter_id="ENC-CORRUPT",
        age_years=25.0,
        chief_complaint="Chest pain and collapse",
        consciousness=ConsciousnessObservation(
            scale_type="avpu",
            original_value="Unresponsive on arrival",
            avpu_value=AVPULevel.UNRESPONSIVE,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        heart_rate=VitalObservation(
            original_value="350",
            original_unit="bpm",
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.INVALID_MEASUREMENT,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="60",
            original_unit="mmHg",
            canonical_value=60.0,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        diastolic_bp=VitalObservation(
            original_value="90",
            original_unit="mmHg",
            canonical_value=90.0,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="0",
            original_unit="rpm",
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.INVALID_MEASUREMENT,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        spo2=VitalObservation(
            original_value="35",
            original_unit="%",
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.INVALID_MEASUREMENT,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="35",
            original_unit=None,
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="sensor",
            quality=VitalSignQuality.UNCERTAIN_UNITS,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        supplemental_oxygen=SupplementalOxygenObservation(
            oxygen_therapy_type=SupplementalOxygenType.UNKNOWN,
            is_on_supplemental_oxygen=False,
            original_value="Unknown",
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.UNCERTAIN_UNITS,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        pain_score=PainScoreObservation(
            is_assessed=False,
            original_value=None,
            canonical_value=None,
        ),
    )
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-CORRUPT", "ENC-CORRUPT", {"NURSE-1"})
    dedup = InMemoryDeduplicationRepository()
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)

    result = evaluate_clinical_capture_mds(mds, verifier, dedup, policy, reference_time=now)
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.is_eligible is False

    raw = result.audit_evidence["raw_vitals"]
    assert raw["heart_rate"]["original_value"] == "350"
    assert raw["systolic_bp"]["original_value"] == "60"
    assert raw["diastolic_bp"]["original_value"] == "90"
    assert raw["respiratory_rate"]["original_value"] == "0"
    assert raw["spo2"]["original_value"] == "35"
    assert raw["temperature"]["original_value"] == "35"
    assert raw["temperature"]["original_unit"] is None


def test_contract_immutability_validator_does_not_mutate_mds():
    """Evaluation function must be a pure, non-mutating function on the MDS input."""
    now = datetime(2026, 9, 20, 16, 0, 0, tzinfo=timezone.utc)
    mds = ClinicalCaptureMDS(
        patient_id="PAT-IMMUTABLE",
        encounter_id="ENC-IMMUTABLE",
        age_years=30.0,
        chief_complaint="Allergic rash",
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
            original_value="72",
            original_unit="bpm",
            canonical_value=72.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="120",
            original_unit="mmHg",
            canonical_value=120.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="14",
            original_unit="rpm",
            canonical_value=14.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="36.6",
            original_unit="°C",
            canonical_value=36.6,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            original_value="1",
            canonical_value=1.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
    )
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-IMMUTABLE", "ENC-IMMUTABLE", {"NURSE-1"})
    dedup = InMemoryDeduplicationRepository()
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)

    before_dump = mds.model_dump(mode="json")
    _ = evaluate_clinical_capture_mds(mds, verifier, dedup, policy, reference_time=now)
    after_dump = mds.model_dump(mode="json")

    assert before_dump == after_dump


def test_deep_immutability_of_raw_audit_log_and_audit_evidence():
    """All nested mappings in raw_audit_log and audit_evidence must strictly reject mutation."""
    now = datetime(2026, 9, 20, 16, 0, 0, tzinfo=timezone.utc)
    mds = ClinicalCaptureMDS(
        patient_id="PAT-IMMUTABLE-2",
        encounter_id="ENC-IMMUTABLE-2",
        age_years=30.0,
        chief_complaint="Allergic rash",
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
            original_value="72",
            original_unit="bpm",
            canonical_value=72.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="120",
            original_unit="mmHg",
            canonical_value=120.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="14",
            original_unit="rpm",
            canonical_value=14.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="36.6",
            original_unit="°C",
            canonical_value=36.6,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            original_value="1",
            canonical_value=1.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        raw_audit_log=({"event": "initial_payload", "details": {"source": "nurse"}},),
    )

    # 1. Mutating an internal element of raw_audit_log
    with pytest.raises(TypeError):
        mds.raw_audit_log[0]["event"] = "tampered"  # type: ignore

    with pytest.raises(TypeError):
        mds.raw_audit_log[0]["details"]["source"] = "attacker"  # type: ignore

    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter("PAT-IMMUTABLE-2", "ENC-IMMUTABLE-2", {"NURSE-1"})
    dedup = InMemoryDeduplicationRepository()
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)

    result = evaluate_clinical_capture_mds(mds, verifier, dedup, policy, reference_time=now)

    # 2. Mutating audit_evidence top-level
    with pytest.raises(TypeError):
        result.audit_evidence["patient_id"] = "TAMPERED_ID"  # type: ignore

    with pytest.raises(TypeError):
        result.audit_evidence["new_unauthorized_key"] = "malicious_data"  # type: ignore

    # 3. Mutating audit_evidence["raw_vitals"]
    with pytest.raises(TypeError):
        result.audit_evidence["raw_vitals"]["heart_rate"] = {}  # type: ignore

    # 4. Mutating a nested vital observation dictionary in audit_evidence
    with pytest.raises(TypeError):
        result.audit_evidence["raw_vitals"]["heart_rate"]["original_value"] = "999"  # type: ignore

    with pytest.raises(TypeError):
        result.audit_evidence["raw_vitals"]["temperature"]["canonical_value"] = 39.0  # type: ignore
