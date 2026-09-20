"""
Unit and integration tests for family emergency contact and FHIR RelatedPerson.
Complies with HL7 FHIR Release 5 specifications and AGENTS.md §3.11.
"""
import pytest

from api.auth import create_dev_token
from core.fhir import create_fhir_related_person

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


def test_fhir_related_person_creation():
    rp = create_fhir_related_person(
        patient_id="PAT-999",
        name="Clara Oswald",
        relationship_code="spouse",
        phone="+49 170 1234567",
    )
    assert rp.resource_type == "RelatedPerson"
    assert rp.patient["reference"] == "Patient/PAT-999"
    assert rp.relationship[0].text == "spouse"
    assert rp.telecom[0]["value"] == "+49 170 1234567"
    assert rp.name[0].family == "Oswald"
    assert rp.name[0].given == ["Clara"]


async def test_triage_intake_with_emergency_contact_and_notification(client):
    payload = {
        "patient_id": "PAT-CONTACT-01",
        "family_name": "Gruber",
        "given_name": "Maximilian",
        "age": 34,
        "gender": "male",
        "chief_complaint": "Severe sprained ankle, swelling",
        "heart_rate": 78.0,
        "systolic_bp": 125.0,
        "diastolic_bp": 82.0,
        "respiratory_rate": 15.0,
        "spo2": 99.0,
        "temperature_c": 36.7,
        "pain_score": 6.0,
        "consciousness": "Alert",
        "emergency_contact": {
            "name": "Maria Gruber",
            "relationship": "spouse",
            "phone": "+49 89 5551234",
        },
    }
    admit_res = await client.post("/api/v1/triage/assess", json=payload)
    assert admit_res.status_code == 200
    assessment_id = admit_res.json()["id"]

    # Notify family endpoint
    notify_res = await client.post(
        f"/api/v1/triage/notify-family/{assessment_id}",
        headers=NURSE_AUTH,
    )
    assert notify_res.status_code == 200
    data = notify_res.json()
    assert data["status"] == "success"
    assert data["notified_at"] is not None
    assert data["emergency_contact"]["name"] == "Maria Gruber"
    assert data["emergency_contact"]["notified_at"] == data["notified_at"]

    # Verify audit event was logged
    audit_res = await client.get(f"/api/v1/triage/audit-trail/{assessment_id}", headers=NURSE_AUTH)
    assert audit_res.status_code == 200
    audit_events = audit_res.json()["events"]
    family_events = [e for e in audit_events if e["action"] == "FAMILY_NOTIFICATION"]
    assert len(family_events) >= 1
    assert "Maria Gruber" in family_events[0]["override_justification"]


async def test_notify_family_missing_contact_returns_422(client):
    payload = {
        "patient_id": "PAT-NO-CONTACT-02",
        "family_name": "Solo",
        "given_name": "Han",
        "age": 40,
        "gender": "male",
        "chief_complaint": "Superficial finger abrasion",
        "heart_rate": 72.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "respiratory_rate": 14.0,
        "spo2": 99.0,
        "temperature_c": 36.6,
        "pain_score": 1.0,
        "consciousness": "Alert",
    }
    admit_res = await client.post("/api/v1/triage/assess", json=payload)
    assessment_id = admit_res.json()["id"]

    notify_res = await client.post(
        f"/api/v1/triage/notify-family/{assessment_id}",
        headers=NURSE_AUTH,
    )
    assert notify_res.status_code == 422
    assert "No emergency family contact" in notify_res.json()["detail"]
