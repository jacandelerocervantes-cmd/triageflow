"""
Exhaustive Fail-Closed Validation and Physiological Boundary Tests.
Tests zero-assumption unit policy, decimal comma preservation, temperature ambiguities,
non-finite value rejection, canonical integrity, hemodynamic coherence, adversarial inputs,
and policy spy assertions.
"""
from datetime import datetime, timezone
from typing import Dict, FrozenSet, Tuple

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
from core.clinical_capture.policy import (
    IClinicalSafetyPolicy,
    PolicyApprovalStatus,
    UnapprovedDraftSafetyPolicy,
)
from core.clinical_capture.states import TriageEligibilityState
from core.clinical_capture.validators import (
    evaluate_clinical_capture_mds,
    validate_vital_observation,
)
from core.tests.fixtures import (
    ExplicitTestingSafetyPolicy,
    InMemoryDeduplicationRepository,
    InMemoryDirectoryEncounterVerifier,
)

ACCEPTED_CELSIUS_UNITS = frozenset({"°c", "c", "celsius", "cel", "deg c", "degrees c"})
BOUNDS_TEMP_C = (28.0, 45.0)


def _build_valid_mds(now: datetime) -> ClinicalCaptureMDS:
    return ClinicalCaptureMDS(
        patient_id="PAT-100",
        encounter_id="ENC-100",
        age_years=45.0,
        chief_complaint="Severe shortness of breath and cough",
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
            original_value="80",
            original_unit="bpm",
            canonical_value=80.0,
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
            original_value="16",
            original_unit="rpm",
            canonical_value=16.0,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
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
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="36.8",
            original_unit="°C",
            canonical_value=36.8,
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
            original_value="0",
            canonical_value=0.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
    )


def _get_testing_harness(patient_id: str = "PAT-100", encounter_id: str = "ENC-100"):
    verifier = InMemoryDirectoryEncounterVerifier()
    verifier.register_active_encounter(
        patient_id=patient_id,
        encounter_id=encounter_id,
        authorized_operators={"NURSE-1"},
    )
    dedup = InMemoryDeduplicationRepository()
    policy = ExplicitTestingSafetyPolicy(approved_by_test_harness=True)
    return verifier, dedup, policy


# ─────────────────────────────────────────────────────────────
# 1. Temperature Ambiguity and Unit Policy
# ─────────────────────────────────────────────────────────────

def test_temperature_missing_unit_rejected():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    obs = VitalObservation(
        original_value="35",
        original_unit=None,
        canonical_value=None,
        timestamp=now,
        source="manual",
        device_info="temp_probe",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    can_val, quality, errs = validate_vital_observation(obs, ACCEPTED_CELSIUS_UNITS, BOUNDS_TEMP_C, "temperature")
    assert can_val is None
    assert quality == VitalSignQuality.UNCERTAIN_UNITS
    assert any("Declared unit is missing" in e for e in errs)
    assert obs.original_value == "35"


def test_temperature_fahrenheit_not_autoconverted():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    obs = VitalObservation(
        original_value="98.6",
        original_unit="°F",
        canonical_value=None,
        timestamp=now,
        source="manual",
        device_info="temp_probe",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    can_val, quality, errs = validate_vital_observation(obs, ACCEPTED_CELSIUS_UNITS, BOUNDS_TEMP_C, "temperature")
    assert can_val is None
    assert quality == VitalSignQuality.UNCERTAIN_UNITS
    assert any("not an accepted canonical unit" in e for e in errs)
    assert obs.original_value == "98.6"


def test_temperature_decimal_comma_fails_without_autoconversion():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    obs = VitalObservation(
        original_value="37,5",
        original_unit="°C",
        canonical_value=None,
        timestamp=now,
        source="manual",
        device_info="temp_probe",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    can_val, quality, errs = validate_vital_observation(obs, ACCEPTED_CELSIUS_UNITS, BOUNDS_TEMP_C, "temperature")
    assert can_val is None
    assert quality == VitalSignQuality.INVALID_MEASUREMENT
    assert any("decimal comma" in e for e in errs)
    assert obs.original_value == "37,5"


def test_temperature_physically_impossible():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    for bad_temp in ["15.0", "52.0", "-5.0"]:
        obs = VitalObservation(
            original_value=bad_temp,
            original_unit="°C",
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="temp_probe",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        )
        can_val, quality, errs = validate_vital_observation(obs, ACCEPTED_CELSIUS_UNITS, BOUNDS_TEMP_C, "temperature")
        assert can_val is None
        assert quality == VitalSignQuality.INVALID_MEASUREMENT
        assert any("outside physiological bounds" in e for e in errs)


# ─────────────────────────────────────────────────────────────
# 2. Canonical Value Integrity Checks
# ─────────────────────────────────────────────────────────────

def test_canonical_value_mismatch_rejected():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    obs = VitalObservation(
        original_value="120",
        original_unit="mmHg",
        canonical_value=150.0,
        timestamp=now,
        source="manual",
        device_info="WelchAllyn",
        quality=VitalSignQuality.VERIFIED_CLINICAL,
        operator_id="NURSE-1",
        measurement_sequence=1,
    )
    can_val, quality, errs = validate_vital_observation(
        obs, frozenset({"mmhg"}), (40.0, 280.0), "systolic_bp"
    )
    assert can_val is None
    assert quality == VitalSignQuality.INVALID_MEASUREMENT
    assert any("Canonical value mismatch" in e for e in errs)


# ─────────────────────────────────────────────────────────────
# 3. Adversarial, Non-Finite, and Malformed Strings in Raw Vitals
# ─────────────────────────────────────────────────────────────

def test_adversarial_strings_in_raw_vital():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    adversarial_inputs = [
        "NaN",
        "Infinity",
        "-Infinity",
        "nan",
        "inf",
        "-inf",
        "",
        "   ",
        "120; DROP TABLE patients;",
        "<script>alert('xss')</script>",
        "0x7F",
        "NULL",
        "undefined",
        "None",
    ]
    for adv in adversarial_inputs:
        obs = VitalObservation(
            original_value=adv,
            original_unit="°C",
            canonical_value=None,
            timestamp=now,
            source="manual",
            device_info="WelchAllyn",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        )
        can_val, quality, errs = validate_vital_observation(
            obs, ACCEPTED_CELSIUS_UNITS, BOUNDS_TEMP_C, "temperature"
        )
        assert can_val is None
        assert quality == VitalSignQuality.INVALID_MEASUREMENT
        assert len(errs) >= 1
        assert obs.original_value == adv


# ─────────────────────────────────────────────────────────────
# 4. Hemodynamic Inversion (PAS <= PAD)
# ─────────────────────────────────────────────────────────────

def test_hemodynamic_inversion_triggers_manual_triage():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    mds_inverted = mds.model_copy(
        update={
            "systolic_bp": VitalObservation(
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
            "diastolic_bp": VitalObservation(
                original_value="90",
                original_unit="mmHg",
                canonical_value=90.0,
                timestamp=now,
                source="manual",
                device_info="WelchAllyn",
                quality=VitalSignQuality.VERIFIED_CLINICAL,
                operator_id="NURSE-1",
                measurement_sequence=1,
            ),
        }
    )
    verifier, dedup, policy = _get_testing_harness()
    result = evaluate_clinical_capture_mds(
        mds_inverted, verifier, dedup, policy, reference_time=now
    )
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert any("Hemodynamic inversion detected" in r for r in result.reasons)
    assert "systolic_bp" in result.blocked_variables
    assert result.audit_evidence["raw_vitals"]["systolic_bp"]["original_value"] == "80"
    assert result.audit_evidence["raw_vitals"]["diastolic_bp"]["original_value"] == "90"


# ─────────────────────────────────────────────────────────────
# 5. Policy Gating and Spy Assertions
# ─────────────────────────────────────────────────────────────

class SpyUnapprovedPolicy(IClinicalSafetyPolicy):
    """Spy policy to verify that getter methods are NEVER invoked when unapproved."""

    def __init__(self) -> None:
        self.bounds_call_count = 0
        self.units_call_count = 0
        self.skew_call_count = 0
        self.ttl_call_count = 0

    @property
    def is_approved(self) -> bool:
        return False

    @property
    def status(self) -> PolicyApprovalStatus:
        return PolicyApprovalStatus.PENDING_APPROVAL

    def get_physiological_bounds(self) -> Dict[str, Tuple[float, float]]:
        self.bounds_call_count += 1
        return {}

    def get_accepted_units(self) -> Dict[str, FrozenSet[str]]:
        self.units_call_count += 1
        return {}

    @property
    def max_clock_skew_seconds(self) -> float:
        self.skew_call_count += 1
        return 2.0

    @property
    def vital_ttl_minutes(self) -> float:
        self.ttl_call_count += 1
        return 30.0


def test_evaluator_short_circuits_under_unapproved_policy_without_invoking_getters():
    """Confirms that unapproved policy immediately returns manual_triage_required without querying limits."""
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    verifier, dedup, _ = _get_testing_harness()
    spy_policy = SpyUnapprovedPolicy()

    result = evaluate_clinical_capture_mds(
        mds, verifier, dedup, spy_policy, reference_time=now
    )
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.is_eligible is False
    assert result.audit_evidence["policy_status"] == "pending_approval"
    assert any("prohibited without an approved policy" in r.lower() or "pending" in r.lower() for r in result.reasons)

    # Spy check: getters were never called
    assert spy_policy.bounds_call_count == 0
    assert spy_policy.units_call_count == 0
    assert spy_policy.skew_call_count == 0
    assert spy_policy.ttl_call_count == 0


def test_evaluator_fails_closed_with_default_draft_policy():
    now = datetime(2026, 9, 20, 10, 0, 0, tzinfo=timezone.utc)
    mds = _build_valid_mds(now)
    verifier, dedup, _ = _get_testing_harness()
    unapproved_policy = UnapprovedDraftSafetyPolicy()
    result = evaluate_clinical_capture_mds(
        mds, verifier, dedup, unapproved_policy, reference_time=now
    )
    assert result.state == TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    assert result.is_eligible is False
    assert result.audit_evidence["policy_status"] == "pending_approval"
