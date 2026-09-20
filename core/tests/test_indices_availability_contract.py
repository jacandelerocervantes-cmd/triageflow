"""
Unit tests for Clinical Risk Indices Availability Contracts (NEWS2, qSOFA, ROX, PEWS).
Verifies strict zero-imputation policy, prerequisite metadata validation,
canonical integrity rejection of manipulated client values, and explicit not_computable state handling.
"""
from datetime import datetime, timezone

from core.clinical_capture.indices_contract import (
    ClinicalIndicesAvailabilityContract,
    IndexAvailabilityStatus,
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


def _build_adult_mds(now: datetime) -> ClinicalCaptureMDS:
    return ClinicalCaptureMDS(
        patient_id="PAT-300",
        encounter_id="ENC-300",
        age_years=48.0,
        chief_complaint="Productive cough and fever",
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
            original_value="90",
            original_unit="bpm",
            canonical_value=90.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        systolic_bp=VitalObservation(
            original_value="118",
            original_unit="mmHg",
            canonical_value=118.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        diastolic_bp=VitalObservation(
            original_value="76",
            original_unit="mmHg",
            canonical_value=76.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        respiratory_rate=VitalObservation(
            original_value="20",
            original_unit="rpm",
            canonical_value=20.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        spo2=VitalObservation(
            original_value="96",
            original_unit="%",
            canonical_value=96.0,
            timestamp=now,
            source="manual",
            device_info="Philips",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
        temperature=VitalObservation(
            original_value="38.4",
            original_unit="°C",
            canonical_value=38.4,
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
            original_value="3",
            canonical_value=3.0,
            timestamp=now,
            source="manual",
            quality=VitalSignQuality.VERIFIED_CLINICAL,
            operator_id="NURSE-1",
            measurement_sequence=1,
        ),
    )


# ─────────────────────────────────────────────────────────────
# 1. NEWS2 Availability Contract
# ─────────────────────────────────────────────────────────────

def test_news2_computable_when_all_parameters_verified():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    res = ClinicalIndicesAvailabilityContract.evaluate_news2_availability(mds)
    assert res.status == IndexAvailabilityStatus.COMPUTABLE
    assert res.is_computable is True
    assert len(res.missing_or_invalid_variables) == 0
    assert isinstance(res.required_variables, tuple)
    assert isinstance(res.missing_or_invalid_variables, tuple)


def test_news2_not_computable_when_oxygen_metadata_missing():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    unknown_oxygen = mds.supplemental_oxygen.model_copy(
        update={
            "oxygen_therapy_type": SupplementalOxygenType.UNKNOWN,
            "quality": VitalSignQuality.UNCERTAIN_UNITS,
        }
    )
    mds_no_ox = mds.model_copy(update={"supplemental_oxygen": unknown_oxygen})
    res = ClinicalIndicesAvailabilityContract.evaluate_news2_availability(mds_no_ox)
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert res.is_computable is False
    assert any("supplemental_oxygen" in var for var in res.missing_or_invalid_variables)


def test_news2_not_computable_on_pediatric_patient():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    mds_peds = mds.model_copy(update={"age_years": 8.0})
    res = ClinicalIndicesAvailabilityContract.evaluate_news2_availability(mds_peds)
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert any("age >= 16" in var for var in res.missing_or_invalid_variables)


def test_news2_rejects_manipulated_client_canonical_value():
    """If client submits original_value='999' with canonical_value=80.0, NEWS2 marks it not computable."""
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    manipulated_hr = mds.heart_rate.model_copy(
        update={"original_value": "999", "canonical_value": 80.0}
    )
    mds_bad = mds.model_copy(update={"heart_rate": manipulated_hr})
    res = ClinicalIndicesAvailabilityContract.evaluate_news2_availability(mds_bad)
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert "heart_rate" in res.missing_or_invalid_variables


# ─────────────────────────────────────────────────────────────
# 2. qSOFA Availability Contract
# ─────────────────────────────────────────────────────────────

def test_qsofa_computable_when_complete():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    res = ClinicalIndicesAvailabilityContract.evaluate_qsofa_availability(mds)
    assert res.status == IndexAvailabilityStatus.COMPUTABLE


def test_qsofa_not_computable_when_sbp_unverified():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    unverified_sbp = mds.systolic_bp.model_copy(
        update={"quality": VitalSignQuality.PATIENT_REPORTED_UNVERIFIED}
    )
    mds_bad = mds.model_copy(update={"systolic_bp": unverified_sbp})
    res = ClinicalIndicesAvailabilityContract.evaluate_qsofa_availability(mds_bad)
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert "systolic_bp" in res.missing_or_invalid_variables


# ─────────────────────────────────────────────────────────────
# 3. ROX Availability Contract
# ─────────────────────────────────────────────────────────────

def test_rox_computable_when_complete():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    res = ClinicalIndicesAvailabilityContract.evaluate_rox_availability(mds)
    assert res.status == IndexAvailabilityStatus.COMPUTABLE


def test_rox_not_computable_when_on_oxygen_without_fio2():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    incomplete_ox = mds.supplemental_oxygen.model_copy(
        update={
            "is_on_supplemental_oxygen": True,
            "oxygen_therapy_type": SupplementalOxygenType.HIGH_FLOW,
            "fio2_fraction": None,
        }
    )
    mds_bad = mds.model_copy(update={"supplemental_oxygen": incomplete_ox})
    res = ClinicalIndicesAvailabilityContract.evaluate_rox_availability(mds_bad)
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert "fio2_fraction" in res.missing_or_invalid_variables


# ─────────────────────────────────────────────────────────────
# 4. PEWS Availability Contract
# ─────────────────────────────────────────────────────────────

def test_pews_computable_on_complete_pediatric_case():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    mds_peds = mds.model_copy(update={"age_years": 4.0})
    res = ClinicalIndicesAvailabilityContract.evaluate_pews_availability(
        mds_peds,
        capillary_refill_seconds=2.0,
        work_of_breathing="Normal",
        behavior="Alert",
    )
    assert res.status == IndexAvailabilityStatus.COMPUTABLE


def test_pews_not_computable_on_missing_capillary_refill():
    now = datetime(2026, 9, 20, 15, 0, 0, tzinfo=timezone.utc)
    mds = _build_adult_mds(now)
    mds_peds = mds.model_copy(update={"age_years": 4.0})
    res = ClinicalIndicesAvailabilityContract.evaluate_pews_availability(
        mds_peds,
        capillary_refill_seconds=None,
        work_of_breathing="Normal",
        behavior="Alert",
    )
    assert res.status == IndexAvailabilityStatus.NOT_COMPUTABLE
    assert "capillary_refill_seconds" in res.missing_or_invalid_variables
