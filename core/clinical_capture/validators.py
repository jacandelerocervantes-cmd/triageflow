"""
Fail-Closed Clinical Capture Validators and Eligibility Evaluator.
Enforces zero-assumption unit policy, non-finite value rejection, canonical integrity,
stateful deduplication, encounter verification, and strict policy approval gating.
"""
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from core.clinical_capture.deduplication import (
    FailClosedDeduplicationRepository,
    IDeduplicationRepository,
)
from core.clinical_capture.encounter_verifier import (
    EncounterVerificationResult,
    FailClosedEncounterVerifier,
    IEncounterVerifier,
)
from core.clinical_capture.models import (
    ClinicalCaptureMDS,
    SupplementalOxygenType,
    VitalObservation,
    VitalSignQuality,
)
from core.clinical_capture.policy import (
    IClinicalSafetyPolicy,
    UnapprovedDraftSafetyPolicy,
)
from core.clinical_capture.states import (
    TriageEligibilityResult,
    TriageEligibilityState,
)


def validate_vital_observation(
    obs: VitalObservation,
    accepted_units: FrozenSet[str],
    plausible_bounds: Tuple[float, float],
    variable_name: str,
) -> Tuple[Optional[float], Optional[VitalSignQuality], List[str]]:
    """
    Validates a single vital observation without automatic conversion or imputation.
    Strictly rejects non-finite floats (NaN, Inf, -Inf), decimal commas, and unapproved units.
    Validates client canonical_value integrity against the parsed raw value.
    Returns (validated_canonical_value, validated_quality, list_of_error_messages).
    """
    errors: List[str] = []

    # 1. Reject missing or empty unit
    if not obs.original_unit or not obs.original_unit.strip():
        errors.append(
            f"{variable_name}: Declared unit is missing or empty. Unit cannot be assumed."
        )
        return None, VitalSignQuality.UNCERTAIN_UNITS, errors

    clean_unit = obs.original_unit.strip().lower()
    if clean_unit not in accepted_units:
        errors.append(
            f"{variable_name}: Declared unit '{obs.original_unit}' is not an accepted canonical unit. "
            f"Automatic conversion is strictly prohibited."
        )
        return None, VitalSignQuality.UNCERTAIN_UNITS, errors

    # 2. Parse numeric value strictly (fail on comma decimal, whitespace-only, letters, corruption)
    raw_str = obs.original_value.strip()
    if not raw_str:
        errors.append(f"{variable_name}: Raw value is empty or blank.")
        return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    if "," in raw_str:
        errors.append(
            f"{variable_name}: Raw value '{raw_str}' contains a decimal comma. "
            f"Automatic comma conversion is prohibited; manual recheck required."
        )
        return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    try:
        val = float(raw_str)
    except (ValueError, TypeError):
        errors.append(
            f"{variable_name}: Raw value '{raw_str}' is not a parseable float."
        )
        return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    # Check for NaN, Infinity, -Infinity
    if math.isnan(val) or math.isinf(val):
        errors.append(
            f"{variable_name}: Raw value '{raw_str}' evaluated to a non-finite float (NaN/Inf)."
        )
        return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    # 3. Canonical value integrity check
    if obs.canonical_value is not None:
        if math.isnan(obs.canonical_value) or math.isinf(obs.canonical_value):
            errors.append(f"{variable_name}: Supplied canonical_value is non-finite.")
            return None, VitalSignQuality.INVALID_MEASUREMENT, errors
        if abs(obs.canonical_value - val) > 1e-4:
            errors.append(
                f"{variable_name}: Canonical value mismatch! Declared canonical ({obs.canonical_value}) "
                f"does not match validated raw value ({val})."
            )
            return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    # 4. Check physiological range
    min_val, max_val = plausible_bounds
    if val < min_val or val > max_val:
        errors.append(
            f"{variable_name}: Value {val} is outside physiological bounds [{min_val}, {max_val}]."
        )
        return None, VitalSignQuality.INVALID_MEASUREMENT, errors

    return val, obs.quality, errors


def validate_timestamp_temporal(
    timestamp: datetime,
    reference_time: datetime,
    max_clock_skew_seconds: float,
    ttl_minutes: float,
    variable_name: str = "measurement",
) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    Validates timestamp for timezone presence, future skew, and clinical expiration.
    Returns (is_valid, error_type: 'FUTURE_TIMESTAMP' | 'EXPIRED' | 'NAIVE_TZ' | None, error_message).
    """
    if timestamp.tzinfo is None or timestamp.tzinfo.utcoffset(timestamp) is None:
        return False, "NAIVE_TZ", f"{variable_name}: Timestamp lacks explicit timezone."

    ref_utc = reference_time.astimezone(timezone.utc)
    ts_utc = timestamp.astimezone(timezone.utc)

    # Future timestamp check
    if ts_utc > ref_utc + timedelta(seconds=max_clock_skew_seconds):
        skew = (ts_utc - ref_utc).total_seconds()
        return (
            False,
            "FUTURE_TIMESTAMP",
            f"{variable_name}: Timestamp is {skew:.1f}s in the future (exceeds clock skew tolerance).",
        )

    # Expired timestamp check
    if ts_utc < ref_utc - timedelta(minutes=ttl_minutes):
        age_m = (ref_utc - ts_utc).total_seconds() / 60.0
        return (
            False,
            "EXPIRED",
            f"{variable_name}: Timestamp is {age_m:.1f}m old (exceeds TTL of {ttl_minutes}m).",
        )

    return True, None, None


def evaluate_clinical_capture_mds(
    mds: ClinicalCaptureMDS,
    encounter_verifier: Optional[IEncounterVerifier] = None,
    deduplication_repo: Optional[IDeduplicationRepository] = None,
    safety_policy: Optional[IClinicalSafetyPolicy] = None,
    reference_time: Optional[datetime] = None,
) -> TriageEligibilityResult:
    """
    Evaluates a ClinicalCaptureMDS record fail-closed against safety policies,
    deduplication storage, and encounter directory verification.
    Strictly resolves to one of the 4 eligibility states.
    Preserves all evidence in immutable data structures.
    """
    if encounter_verifier is None:
        encounter_verifier = FailClosedEncounterVerifier()
    if deduplication_repo is None:
        deduplication_repo = FailClosedDeduplicationRepository()
    if safety_policy is None:
        safety_policy = UnapprovedDraftSafetyPolicy()
    if reference_time is None:
        reference_time = datetime.now(timezone.utc)

    reasons: List[str] = []
    blocked_vars: List[str] = []

    # Immutable evidence preservation dictionary
    audit_evidence: Dict[str, Any] = {
        "patient_id": mds.patient_id,
        "encounter_id": mds.encounter_id,
        "age_years": mds.age_years,
        "chief_complaint": mds.chief_complaint,
        "evaluated_at": reference_time.isoformat(),
        "policy_status": safety_policy.status.value,
        "policy_approved": safety_policy.is_approved,
        "raw_vitals": {
            "heart_rate": mds.heart_rate.model_dump(mode="json"),
            "systolic_bp": mds.systolic_bp.model_dump(mode="json"),
            "diastolic_bp": mds.diastolic_bp.model_dump(mode="json"),
            "respiratory_rate": mds.respiratory_rate.model_dump(mode="json"),
            "spo2": mds.spo2.model_dump(mode="json"),
            "temperature": mds.temperature.model_dump(mode="json"),
            "consciousness": mds.consciousness.model_dump(mode="json"),
            "supplemental_oxygen": mds.supplemental_oxygen.model_dump(mode="json"),
            "pain_score": mds.pain_score.model_dump(mode="json"),
        },
    }

    # 0. Policy Approval Check (Short-circuit fail-closed immediately without querying proposed limits)
    if not safety_policy.is_approved:
        return TriageEligibilityResult(
            state=TriageEligibilityState.MANUAL_TRIAGE_REQUIRED,
            reasons=(
                f"Clinical safety policy is in status '{safety_policy.status.value}'. "
                "Automated triage is prohibited without an approved policy.",
            ),
            blocked_variables=("clinical_safety_policy",),
            evaluated_at=reference_time,
            audit_evidence=audit_evidence,
        )

    # Tracking state escalations
    has_manual_triage_trigger = False
    has_critical_recheck_trigger = False
    has_needs_measurement_trigger = False

    # 1. Patient-Encounter Verification Check
    enc_result: EncounterVerificationResult = encounter_verifier.verify_encounter(
        patient_id=mds.patient_id,
        encounter_id=mds.encounter_id,
        operator_id=mds.heart_rate.operator_id,
    )
    audit_evidence["encounter_verification"] = enc_result.model_dump(mode="json")
    if not enc_result.is_verified:
        has_manual_triage_trigger = True
        reason_msg = f"Encounter verification failed: {enc_result.failure_reason or enc_result.status.value}"
        reasons.append(reason_msg)
        blocked_vars.append("encounter_linkage")

    # 2. Chief Complaint Length Check
    if len(mds.chief_complaint.strip()) < 3:
        has_manual_triage_trigger = True
        reasons.append("Chief complaint is too short (< 3 characters).")
        blocked_vars.append("chief_complaint")

    # 3. Patient Reported / Unverified Data and Origin Check
    all_observations = [
        ("heart_rate", mds.heart_rate),
        ("systolic_bp", mds.systolic_bp),
        ("diastolic_bp", mds.diastolic_bp),
        ("respiratory_rate", mds.respiratory_rate),
        ("spo2", mds.spo2),
        ("temperature", mds.temperature),
    ]

    for name, obs in all_observations:
        if obs.quality == VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
            has_manual_triage_trigger = True
            reasons.append(f"{name}: Data is patient_reported/unverified. Clinician verification required.")
            blocked_vars.append(name)
        elif obs.quality == VitalSignQuality.ARTIFACT_SUSPECTED:
            has_critical_recheck_trigger = True
            reasons.append(f"{name}: Quality is marked as artifact_suspected.")
            blocked_vars.append(name)
        elif obs.quality == VitalSignQuality.INVALID_MEASUREMENT:
            has_critical_recheck_trigger = True
            reasons.append(f"{name}: Quality is marked as invalid_measurement.")
            blocked_vars.append(name)

    if mds.consciousness.quality == VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
        has_manual_triage_trigger = True
        reasons.append("consciousness: Level is unverified. Clinician assessment required.")
        blocked_vars.append("consciousness")

    if mds.supplemental_oxygen.quality == VitalSignQuality.PATIENT_REPORTED_UNVERIFIED:
        has_manual_triage_trigger = True
        reasons.append("supplemental_oxygen: Respiratory support is unverified.")
        blocked_vars.append("supplemental_oxygen")

    # 4. Deduplication Check via Injectable Repository
    if not deduplication_repo.is_operational():
        has_manual_triage_trigger = True
        reasons.append("Deduplication repository is non-operational. Automated triage blocked fail-closed.")
        blocked_vars.append("deduplication_repository")
    else:
        for name, obs in all_observations:
            is_dup, dup_msg = deduplication_repo.check_and_record(
                patient_id=mds.patient_id,
                encounter_id=mds.encounter_id,
                variable_name=name,
                source=obs.source,
                device_info=obs.device_info,
                timestamp=obs.timestamp,
                original_value=obs.original_value,
                measurement_sequence=obs.measurement_sequence,
            )
            if is_dup and dup_msg:
                has_critical_recheck_trigger = True
                reasons.append(dup_msg)
                blocked_vars.append(name)

    # 5. Temporal Validation on all observations
    bounds_map = safety_policy.get_physiological_bounds()
    units_map = safety_policy.get_accepted_units()
    clock_skew = safety_policy.max_clock_skew_seconds
    vital_ttl = safety_policy.vital_ttl_minutes

    obs_to_check = [
        ("heart_rate", mds.heart_rate.timestamp),
        ("systolic_bp", mds.systolic_bp.timestamp),
        ("diastolic_bp", mds.diastolic_bp.timestamp),
        ("respiratory_rate", mds.respiratory_rate.timestamp),
        ("spo2", mds.spo2.timestamp),
        ("temperature", mds.temperature.timestamp),
        ("consciousness", mds.consciousness.timestamp),
        ("supplemental_oxygen", mds.supplemental_oxygen.timestamp),
    ]

    for name, ts in obs_to_check:
        t_valid, err_type, err_msg = validate_timestamp_temporal(
            timestamp=ts,
            reference_time=reference_time,
            max_clock_skew_seconds=clock_skew,
            ttl_minutes=vital_ttl,
            variable_name=name,
        )
        if not t_valid and err_msg:
            if err_type in ("FUTURE_TIMESTAMP", "NAIVE_TZ"):
                has_manual_triage_trigger = True
                reasons.append(err_msg)
                blocked_vars.append(name)
            elif err_type == "EXPIRED":
                has_needs_measurement_trigger = True
                reasons.append(err_msg)
                blocked_vars.append(name)

    # 6. Physiological and Unit Validations
    hr_bounds = bounds_map.get("heart_rate", (20.0, 300.0))
    hr_units = units_map.get("heart_rate", frozenset({"bpm"}))
    hr_val, _, hr_errs = validate_vital_observation(
        mds.heart_rate, hr_units, hr_bounds, "heart_rate"
    )
    if hr_errs:
        has_critical_recheck_trigger = True
        reasons.extend(hr_errs)
        blocked_vars.append("heart_rate")

    rr_bounds = bounds_map.get("respiratory_rate", (4.0, 80.0))
    rr_units = units_map.get("respiratory_rate", frozenset({"rpm"}))
    rr_val, _, rr_errs = validate_vital_observation(
        mds.respiratory_rate, rr_units, rr_bounds, "respiratory_rate"
    )
    if rr_errs:
        has_critical_recheck_trigger = True
        reasons.extend(rr_errs)
        blocked_vars.append("respiratory_rate")

    spo2_bounds = bounds_map.get("spo2", (40.0, 100.0))
    spo2_units = units_map.get("spo2", frozenset({"%"}))
    spo2_val, _, spo2_errs = validate_vital_observation(
        mds.spo2, spo2_units, spo2_bounds, "spo2"
    )
    if spo2_errs:
        has_critical_recheck_trigger = True
        reasons.extend(spo2_errs)
        blocked_vars.append("spo2")

    temp_bounds = bounds_map.get("temperature", (28.0, 45.0))
    temp_units = units_map.get("temperature", frozenset({"°c"}))
    temp_val, _, temp_errs = validate_vital_observation(
        mds.temperature, temp_units, temp_bounds, "temperature"
    )
    if temp_errs:
        has_critical_recheck_trigger = True
        reasons.extend(temp_errs)
        blocked_vars.append("temperature")

    sbp_bounds = bounds_map.get("systolic_bp", (40.0, 280.0))
    sbp_units = units_map.get("systolic_bp", frozenset({"mmhg"}))
    sbp_val, _, sbp_errs = validate_vital_observation(
        mds.systolic_bp, sbp_units, sbp_bounds, "systolic_bp"
    )
    if sbp_errs:
        has_critical_recheck_trigger = True
        reasons.extend(sbp_errs)
        blocked_vars.append("systolic_bp")

    dbp_bounds = bounds_map.get("diastolic_bp", (20.0, 180.0))
    dbp_units = units_map.get("diastolic_bp", frozenset({"mmhg"}))
    dbp_val, _, dbp_errs = validate_vital_observation(
        mds.diastolic_bp, dbp_units, dbp_bounds, "diastolic_bp"
    )
    if dbp_errs:
        has_critical_recheck_trigger = True
        reasons.extend(dbp_errs)
        blocked_vars.append("diastolic_bp")

    # 7. Hemodynamic Coherence Check (PAS > PAD)
    if sbp_val is not None and dbp_val is not None:
        if sbp_val <= dbp_val:
            has_manual_triage_trigger = True
            reasons.append(
                f"Hemodynamic inversion detected: Systolic BP ({sbp_val}) <= Diastolic BP ({dbp_val}). "
                f"Pulse pressure must be strictly positive."
            )
            blocked_vars.extend(["systolic_bp", "diastolic_bp"])
        elif (sbp_val - dbp_val) < 10.0:
            has_critical_recheck_trigger = True
            reasons.append(
                f"Severely narrowed pulse pressure ({sbp_val - dbp_val:.1f} mmHg). Manual recheck required."
            )

    # 8. Pain Score Governance Validation
    if mds.pain_score.is_assessed:
        if mds.pain_score.original_value is None:
            has_critical_recheck_trigger = True
            reasons.append("pain_score: Marked as assessed but original_value is None.")
            blocked_vars.append("pain_score")
        elif mds.pain_score.canonical_value is None:
            has_critical_recheck_trigger = True
            reasons.append("pain_score: Assessed pain score has invalid or unparsed canonical value.")
            blocked_vars.append("pain_score")
        elif mds.pain_score.canonical_value < 0.0 or mds.pain_score.canonical_value > 10.0:
            has_critical_recheck_trigger = True
            reasons.append(f"pain_score: Value {mds.pain_score.canonical_value} is outside 0.0-10.0 range.")
            blocked_vars.append("pain_score")

    # 9. Consciousness Validation
    if mds.consciousness.scale_type == "avpu":
        if mds.consciousness.avpu_value is None:
            has_critical_recheck_trigger = True
            reasons.append("consciousness: Missing standardized AVPU level.")
            blocked_vars.append("consciousness")
    elif mds.consciousness.scale_type == "gcs":
        if mds.consciousness.gcs_value is None or mds.consciousness.gcs_value < 3 or mds.consciousness.gcs_value > 15:
            has_critical_recheck_trigger = True
            reasons.append("consciousness: GCS value must be an integer between 3 and 15.")
            blocked_vars.append("consciousness")
    else:
        has_critical_recheck_trigger = True
        reasons.append(f"consciousness: Unsupported scale type '{mds.consciousness.scale_type}'.")
        blocked_vars.append("consciousness")

    # 10. Supplemental Oxygen Validation
    if mds.supplemental_oxygen.oxygen_therapy_type == SupplementalOxygenType.UNKNOWN:
        has_critical_recheck_trigger = True
        reasons.append("supplemental_oxygen: Respiratory support type is unknown.")
        blocked_vars.append("supplemental_oxygen")

    # Final State Determination with Strict Fail-Closed Hierarchy
    if has_manual_triage_trigger:
        final_state = TriageEligibilityState.MANUAL_TRIAGE_REQUIRED
    elif has_critical_recheck_trigger:
        final_state = TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK
    elif has_needs_measurement_trigger:
        final_state = TriageEligibilityState.NEEDS_MEASUREMENT
    else:
        final_state = TriageEligibilityState.ELIGIBLE_FOR_AUTOMATED_TRIAGE

    unique_blocked = tuple(dict.fromkeys(blocked_vars))

    return TriageEligibilityResult(
        state=final_state,
        reasons=tuple(reasons),
        blocked_variables=unique_blocked,
        evaluated_at=reference_time,
        audit_evidence=audit_evidence,
    )
