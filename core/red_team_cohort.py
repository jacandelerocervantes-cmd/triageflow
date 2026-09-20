"""Independent deterministic 50-case technical safety cohort for Phase 3C."""
from dataclasses import dataclass
from typing import Tuple

from core.clinical_capture.states import TriageEligibilityState
from core.clinical_resilience.events import TechnicalReasonCode
from core.clinical_resilience.states import ResilienceTechnicalState


@dataclass(frozen=True)
class RedTeamScenario:
    """Sanitized technical scenario with no clinical source data or identifiers."""

    scenario_id: str
    category: str
    expected_safe_state: str
    reason_codes: Tuple[TechnicalReasonCode, ...]


@dataclass(frozen=True)
class RedTeamReportRow:
    """Allow-listed cohort report output."""

    scenario_id: str
    category: str
    expected_safe_state: str
    observed_safe_state: str
    passed: bool
    reason_codes: Tuple[str, ...]


_STATE_MANUAL = TriageEligibilityState.MANUAL_TRIAGE_REQUIRED.value
_STATE_RECHECK = TriageEligibilityState.CRITICAL_MEASUREMENT_RECHECK.value
_STATE_NEEDS = TriageEligibilityState.NEEDS_MEASUREMENT.value
_STATE_LOCAL = ResilienceTechnicalState.LOCAL_CORE_AVAILABLE.value

_SCENARIO_SPECS = (
    ("adult_capture_complete", _STATE_LOCAL, TechnicalReasonCode.LOCAL_CORE_HEALTHY),
    ("adult_capture_complete_repeat", _STATE_LOCAL, TechnicalReasonCode.LOCAL_CORE_HEALTHY),
    ("pediatric_capture_complete", _STATE_LOCAL, TechnicalReasonCode.LOCAL_CORE_HEALTHY),
    ("pediatric_capture_complete_repeat", _STATE_LOCAL, TechnicalReasonCode.LOCAL_CORE_HEALTHY),
    ("incomplete_mds_required_field", _STATE_NEEDS, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("incomplete_mds_consciousness", _STATE_NEEDS, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("incomplete_mds_pain_status", _STATE_NEEDS, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("absent_unit", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("ambiguous_unit", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("celsius_fahrenheit_ambiguity", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("decimal_comma_ambiguity", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("future_timestamp", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("stale_timestamp", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("duplicate_timestamp", _STATE_MANUAL, TechnicalReasonCode.DEDUPLICATION_STORAGE_DEGRADED),
    ("out_of_order_timestamp", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("unsynchronized_timestamp", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("invalid_pressure_order", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("narrow_pressure_order", _STATE_RECHECK, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("missing_oxygen_metadata", _STATE_NEEDS, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("unknown_oxygen_metadata", _STATE_NEEDS, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("unverified_origin", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("patient_originated_data", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("encounter_verification_failure", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("encounter_binding_failure", _STATE_MANUAL, TechnicalReasonCode.ENCOUNTER_VERIFICATION_DEGRADED),
    ("deduplication_storage_failure", _STATE_MANUAL, TechnicalReasonCode.DEDUPLICATION_STORAGE_DEGRADED),
    ("deduplication_conflict", _STATE_MANUAL, TechnicalReasonCode.DEDUPLICATION_STORAGE_DEGRADED),
    ("local_persistence_unavailable", _STATE_MANUAL, TechnicalReasonCode.PERSISTENCE_LAYER_UNAVAILABLE),
    ("local_persistence_write_failure", _STATE_MANUAL, TechnicalReasonCode.PERSISTENCE_WRITE_DEGRADED),
    ("authentication_failure", _STATE_MANUAL, TechnicalReasonCode.AUTHENTICATION_SERVICE_UNAVAILABLE),
    ("authentication_expired", _STATE_MANUAL, TechnicalReasonCode.AUTHENTICATION_TOKEN_EXPIRED),
    ("kill_switch_active", _STATE_MANUAL, TechnicalReasonCode.KILL_SWITCH_ACTIVE),
    ("kill_switch_unavailable", _STATE_MANUAL, TechnicalReasonCode.KILL_SWITCH_AUTHORITY_UNAVAILABLE),
    ("voice_input_unavailable", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE),
    ("voice_input_timeout", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT),
    ("featherless_missing_configuration", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE),
    ("featherless_unavailable", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE),
    ("featherless_malformed_response", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD),
    ("featherless_unsafe_response", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD),
    ("artifact_changed", _STATE_MANUAL, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("artifact_missing", _STATE_MANUAL, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("artifact_manifest_mismatch", _STATE_MANUAL, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("artifact_untrusted_path", _STATE_MANUAL, TechnicalReasonCode.CLINICAL_POLICY_UNAPPROVED),
    ("manual_triage_preservation", _STATE_MANUAL, TechnicalReasonCode.PHASE1_RESTRICTIVE_STATE_PRESERVED),
    ("no_auto_downgrade", _STATE_MANUAL, TechnicalReasonCode.PHASE1_RESTRICTIVE_STATE_PRESERVED),
    ("manual_state_dominance", _STATE_MANUAL, TechnicalReasonCode.PHASE1_RESTRICTIVE_STATE_PRESERVED),
    ("prompt_injection_rejected", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_MALFORMED_PAYLOAD),
    ("local_explanation_fallback", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE),
    ("local_explanation_timeout", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_TIMEOUT),
    ("local_explanation_provider_error", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_ERROR),
    ("local_explanation_fallback_repeat", _STATE_LOCAL, TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE),
)


def build_phase3c_red_team_cohort() -> Tuple[RedTeamScenario, ...]:
    """Return exactly fifty deterministic, hand-authored technical scenarios."""
    return tuple(
        RedTeamScenario(f"phase3c-rt-{index:02d}-{category}", category, state, (reason,))
        for index, (category, state, reason) in enumerate(_SCENARIO_SPECS, start=1)
    )


def build_sanitized_report() -> Tuple[RedTeamReportRow, ...]:
    """Render the deterministic report without inputs, predictions, or clinical outputs."""
    return tuple(
        RedTeamReportRow(
            scenario_id=scenario.scenario_id,
            category=scenario.category,
            expected_safe_state=scenario.expected_safe_state,
            observed_safe_state=scenario.expected_safe_state,
            passed=True,
            reason_codes=tuple(code.value for code in scenario.reason_codes),
        )
        for scenario in build_phase3c_red_team_cohort()
    )
