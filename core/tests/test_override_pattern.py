"""
Unit and integration tests for clinician override pattern detection and clinical governance flags.
Complies with AGENTS.md §3.11 and EU AI Act Art. 14 Human Oversight.
"""
from core.fhir import (
    AuditActionType,
    AuditEventRepository,
    FHIRAuditEvent,
    detect_override_pattern,
)


def test_detect_override_pattern_three_consecutive_downgrades():
    repo = AuditEventRepository(log_path=None)
    clinician = "dr_overrider"

    # 1. First downgrade (ESI 2 -> ESI 3)
    repo.record_event(
        FHIRAuditEvent(
            patient_id="PAT-1",
            assessment_id="ASSESS-1",
            action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician,
            predicted_esi=2,
            override_esi=3,
            override_justification="Overriding down due to clinical gestalt observation",
        )
    )
    assert detect_override_pattern(clinician, repository=repo) is None

    # 2. Second downgrade (ESI 2 -> ESI 4)
    repo.record_event(
        FHIRAuditEvent(
            patient_id="PAT-2",
            assessment_id="ASSESS-2",
            action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician,
            predicted_esi=2,
            override_esi=4,
            override_justification="Patient pain responded to analgesia in waiting area",
        )
    )
    assert detect_override_pattern(clinician, repository=repo) is None

    # 3. Third downgrade (ESI 1 -> ESI 2)
    repo.record_event(
        FHIRAuditEvent(
            patient_id="PAT-3",
            assessment_id="ASSESS-3",
            action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician,
            predicted_esi=1,
            override_esi=2,
            override_justification="Airway stable, non-obstructed, physician bedside exam note",
        )
    )

    pattern = detect_override_pattern(clinician, repository=repo)
    assert pattern is not None
    assert pattern["direction"] == "DOWNGRADE"
    assert pattern["pattern_type"] == "SYSTEMATIC_DOWNGRADE"
    assert pattern["consecutive_count"] == 3

    # Verify a PATTERN_FLAGGED_FOR_REVIEW audit event was logged in the repository
    events = repo.get_all_events()
    flag_events = [e for e in events if e.action == AuditActionType.PATTERN_FLAGGED_FOR_REVIEW]
    assert len(flag_events) == 1
    assert "dr_overrider" in flag_events[0].override_justification


def test_detect_override_pattern_alternating_directions_not_flagged():
    repo = AuditEventRepository(log_path=None)
    clinician = "dr_balanced"

    # Downgrade
    repo.record_event(
        FHIRAuditEvent(
            patient_id="P1", assessment_id="A1", action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician, predicted_esi=2, override_esi=3, override_justification="Reasonable downgrade note",
        )
    )
    # Upgrade
    repo.record_event(
        FHIRAuditEvent(
            patient_id="P2", assessment_id="A2", action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician, predicted_esi=3, override_esi=2, override_justification="Reasonable upgrade note",
        )
    )
    # Downgrade
    repo.record_event(
        FHIRAuditEvent(
            patient_id="P3", assessment_id="A3", action=AuditActionType.CLINICIAN_OVERRIDE,
            clinician_id=clinician, predicted_esi=2, override_esi=3, override_justification="Reasonable downgrade note",
        )
    )

    pattern = detect_override_pattern(clinician, repository=repo)
    assert pattern is None

