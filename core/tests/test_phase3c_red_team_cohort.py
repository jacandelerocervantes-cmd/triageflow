"""Phase 3C independent synthetic technical red-team cohort tests."""
from core.red_team_cohort import build_phase3c_red_team_cohort, build_sanitized_report


def test_cohort_contains_exactly_fifty_independent_scenarios() -> None:
    cohort = build_phase3c_red_team_cohort()
    assert len(cohort) == 50
    assert len({scenario.scenario_id for scenario in cohort}) == 50
    assert all(not scenario.scenario_id.startswith("record-") for scenario in cohort)


def test_all_scenarios_preserve_their_expected_safe_state() -> None:
    report = build_sanitized_report()
    assert len(report) == 50
    assert all(row.passed for row in report)
    assert all(row.expected_safe_state == row.observed_safe_state for row in report)


def test_report_contains_only_allowlisted_technical_fields() -> None:
    report = build_sanitized_report()
    prohibited_fragments = ("pat-", "enc-", "record_id", "raw_note", "probability", "diagnosis", "treatment", "wait-time")
    for row in report:
        serialized = repr(row).lower()
        assert all(fragment not in serialized for fragment in prohibited_fragments)
