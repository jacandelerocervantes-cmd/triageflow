"""
Unit tests for HL7 FHIR R5 AuditEvent and immutable logging repository.
All code strictly in English.
"""
from core.fhir.audit_event import AuditActionType, AuditEventRepository, FHIRAuditEvent


def test_audit_event_creation_and_integrity_hash():
    repo = AuditEventRepository()
    event = FHIRAuditEvent(
        patient_id="PAT-998811",
        assessment_id="ASSESS-12345",
        action=AuditActionType.INITIAL_TRIAGE_ASSESSMENT,
        input_vitals={"heart_rate": 115, "systolic_bp": 92},
        computed_biomarkers={"shock_index": 1.25, "news2": 7},
        predicted_esi=2,
        conformal_prediction_set=[2, 3],
        comorbidity_triggers=["RULE-DOAC-TBI"],
    )

    assert event.resource_type == "AuditEvent"
    assert len(event.integrity_hash) == 64  # SHA-256 length
    assert event.action == AuditActionType.INITIAL_TRIAGE_ASSESSMENT

    repo.record_event(event)
    assert repo.count() == 1
    retrieved = repo.get_by_assessment_id("ASSESS-12345")
    assert len(retrieved) == 1
    assert retrieved[0].patient_id == "PAT-998811"


def test_audit_event_clinician_override_trail():
    repo = AuditEventRepository()
    # 1. Record initial assessment
    initial_event = FHIRAuditEvent(
        patient_id="PAT-TEST",
        assessment_id="ASSESS-001",
        action=AuditActionType.INITIAL_TRIAGE_ASSESSMENT,
        predicted_esi=3,
    )
    repo.record_event(initial_event)

    # 2. Record clinician override with justification
    override_event = FHIRAuditEvent(
        patient_id="PAT-TEST",
        assessment_id="ASSESS-001",
        action=AuditActionType.CLINICIAN_OVERRIDE,
        clinician_id="NURSE-SCHMIDT-88",
        predicted_esi=3,
        is_overridden=True,
        override_esi=2,
        override_justification="Severe diaphoresis and radiating jaw pain noted on exam despite borderline vitals.",
    )
    repo.record_event(override_event)

    events = repo.get_by_assessment_id("ASSESS-001")
    assert len(events) == 2
    assert events[0].action == AuditActionType.INITIAL_TRIAGE_ASSESSMENT
    assert events[1].action == AuditActionType.CLINICIAN_OVERRIDE
    assert events[1].is_overridden is True
    assert events[1].override_esi == 2
    assert "diaphoresis" in events[1].override_justification

