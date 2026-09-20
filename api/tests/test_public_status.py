"""
Unit and integration tests for public waiting room kiosk status endpoint.
Guarantees zero-PHI exposure and privacy preservation against enumeration attacks.
"""
import pytest

from api.auth import create_dev_token

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_public_status_endpoint_zero_phi_and_no_auth_required(client):
    # 1. Admit a test patient to establish known ticket
    intake_payload = {
        "patient_id": "PAT-PRIVATE-99",
        "family_name": "Mustermann",
        "given_name": "Erika",
        "age": 31,
        "gender": "female",
        "chief_complaint": "Acute migraine and photophobia",
        "heart_rate": 84.0,
        "systolic_bp": 122.0,
        "diastolic_bp": 78.0,
        "respiratory_rate": 16.0,
        "spo2": 99.0,
        "temperature_c": 36.9,
        "pain_score": 7.0,
        "consciousness": "Alert",
    }
    admit_resp = await client.post("/api/v1/triage/assess", json=intake_payload)
    assert admit_resp.status_code == 200

    # Retrieve patient's ticket from clinician queue
    q_resp = await client.get("/api/v1/triage/queue", headers=NURSE_AUTH)
    assert q_resp.status_code == 200
    q_items = q_resp.json()["queue"]
    target = next((item for item in q_items if item["patient_id"] == "PAT-PRIVATE-99"), None)
    assert target is not None
    ticket_number = target["ticket_number"]
    assert ticket_number.startswith("TK-")

    # 2. Query public endpoint WITHOUT ANY AUTH HEADERS
    public_resp = await client.get(f"/api/v1/triage/public-status/{ticket_number}")
    assert public_resp.status_code == 200
    data = public_resp.json()

    # Verify expected public fields
    assert data["ticket_number"] == ticket_number
    assert "queue_position" in data
    assert "estimated_wait_band" in data
    assert "status_category" in data
    assert "status_color_hex" in data
    assert "reassurance_message" in data

    # 3. Privacy assertions: ZERO PHI exposed
    assert "Mustermann" not in str(data)
    assert "Erika" not in str(data)
    assert "PAT-PRIVATE-99" not in str(data)
    assert "migraine" not in str(data).lower()
    assert "heart_rate" not in data
    assert "systolic_bp" not in data
    assert "esi_level" not in data  # No numeric ESI leak


async def test_public_status_invalid_ticket_returns_404(client):
    # Attempting to guess an invalid ticket returns 404
    resp = await client.get("/api/v1/triage/public-status/TK-INVALID-9999")
    assert resp.status_code == 404
    assert "Ticket number not found" in resp.json()["detail"]
