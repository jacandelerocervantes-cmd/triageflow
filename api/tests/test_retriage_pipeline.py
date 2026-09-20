"""
Integration tests for continuous re-triage, deterioration detection, and safety guardrails.
Complies with ENA re-evaluation standards and AGENTS.md §3.11.
"""
import pytest

from api.auth import create_dev_token

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_overdue_reassessment_endpoint(client):
    """Verifies that the overdue queue endpoint returns correctly structured data."""
    # Ensure queue has entries
    await client.get("/api/v1/triage/queue", headers=NURSE_AUTH)

    response = await client.get("/api/v1/triage/queue/overdue-reassessment", headers=NURSE_AUTH)
    assert response.status_code == 200
    data = response.json()
    assert "overdue_count" in data
    assert "overdue_patients" in data
    assert isinstance(data["overdue_patients"], list)


async def test_continuous_retriage_deterioration_escalation(client):
    """
    Verifies that when a stable ESI-3 patient deteriorates hemodynamically,
    the reassessment pipeline escalates their acuity and flags deterioration_detected: true.
    """
    # 1. Admit an initial stable ESI-3 urgent patient
    initial_payload = {
        "patient_id": "PAT-RETRIAGE-001",
        "family_name": "Kranz",
        "given_name": "Thomas",
        "age": 45,
        "gender": "male",
        "chief_complaint": "Moderate abdominal pain",
        "heart_rate": 82.0,
        "systolic_bp": 128.0,
        "diastolic_bp": 78.0,
        "respiratory_rate": 16.0,
        "spo2": 98.0,
        "temperature_c": 37.2,
        "pain_score": 4.0,
        "consciousness": "Alert",
    }
    admit_resp = await client.post("/api/v1/triage/assess", json=initial_payload)
    assert admit_resp.status_code == 200
    assessment_id = admit_resp.json()["id"]
    initial_esi = admit_resp.json()["prediction"]["esi_level"]
    assert initial_esi == 3

    # 2. Simulate clinical deterioration 20 minutes later (septic shock progression)
    reassess_payload = {
        "heart_rate": 142.0,        # Severe tachycardia
        "systolic_bp": 82.0,        # Hypotensive shock (Shock Index: 142/82 = 1.73)
        "diastolic_bp": 48.0,
        "respiratory_rate": 32.0,   # Severe tachypnea
        "spo2": 88.0,               # Hypoxia
        "temperature_c": 39.6,      # High fever
        "pain_score": 8.0,
        "consciousness": "Confused",
        "reassessment_notes": "Patient acutely deteriorating, confused, pale, mottled skin.",
    }
    reassess_resp = await client.post(
        f"/api/v1/triage/reassess/{assessment_id}",
        json=reassess_payload,
        headers=NURSE_AUTH,
    )
    assert reassess_resp.status_code == 200
    reassess_data = reassess_resp.json()

    assert reassess_data["status"] == "success"
    assert reassess_data["prior_esi_level"] == 3
    assert reassess_data["new_esi_level"] in [1, 2]  # Escalated to Emergent / Resuscitation
    assert reassess_data["deterioration_detected"] is True

    # 3. Verify audit log captures the deterioration
    audit_resp = await client.get(f"/api/v1/triage/audit-trail/{assessment_id}", headers=NURSE_AUTH)
    assert audit_resp.status_code == 200
    audit_events = audit_resp.json()["events"]
    reassess_events = [e for e in audit_events if e["action"] == "REASSESSMENT"]
    assert len(reassess_events) >= 1
    latest_reassessment = reassess_events[-1]
    assert latest_reassessment["deterioration_detected"] is True
    assert latest_reassessment["predicted_esi"] in [1, 2]


async def test_continuous_retriage_safety_guardrail_override(client):
    """
    Verifies that deterministic clinical safety guardrails also strictly apply
    during re-triage, preventing any ML under-triage when vital thresholds fail.
    """
    initial_payload = {
        "patient_id": "PAT-GUARDRAIL-002",
        "family_name": "Bauer",
        "given_name": "Helga",
        "age": 52,
        "gender": "female",
        "chief_complaint": "Mild dizziness",
        "heart_rate": 70.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "respiratory_rate": 14.0,
        "spo2": 99.0,
        "temperature_c": 36.8,
        "pain_score": 1.0,
        "consciousness": "Alert",
    }
    admit_resp = await client.post("/api/v1/triage/assess", json=initial_payload)
    assessment_id = admit_resp.json()["id"]

    # Reassess with extreme adult bradycardia (< 40 bpm) -> Rule ADULT_EXTREME_BRADYCARDIA -> ESI-2 Override
    reassess_payload = {
        "heart_rate": 34.0,
        "systolic_bp": 105.0,
        "diastolic_bp": 65.0,
        "respiratory_rate": 14.0,
        "spo2": 97.0,
        "temperature_c": 36.5,
        "pain_score": 0.0,
        "consciousness": "Alert",
        "reassessment_notes": "Sudden symptomatic bradycardia observed on monitor.",
    }
    reassess_resp = await client.post(
        f"/api/v1/triage/reassess/{assessment_id}",
        json=reassess_payload,
        headers=NURSE_AUTH,
    )
    assert reassess_resp.status_code == 200
    data = reassess_resp.json()
    assert data["new_esi_level"] <= 2
    assert data["prediction"]["is_safety_override"] is True
    reason = data["prediction"]["safety_override_reason"].lower()
    assert "bradycardia" in reason or "bradicardia" in reason
