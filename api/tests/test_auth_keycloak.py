"""Unit and integration tests for Keycloak/JWT Authentication, RBAC, and Audit Event traceability."""
import pytest

from api.auth import create_dev_token, decode_token

pytestmark = pytest.mark.anyio


def test_dev_token_generation_and_decoding():
    token = create_dev_token("dr_weber")
    assert isinstance(token, str) and len(token) > 20

    user = decode_token(token)
    assert user.username == "dr_weber"
    assert "physician" in user.roles
    assert user.display_name == "Dr. Klaus Weber (Physician)"


async def test_auth_router_personas_and_token_issuance(client):
    # 1. Fetch available personas
    personas_res = await client.get("/api/v1/auth/personas")
    assert personas_res.status_code == 200
    personas = personas_res.json()["personas"]
    assert len(personas) == 3
    usernames = [p["username"] for p in personas]
    assert "nurse_schmidt" in usernames
    assert "dr_weber" in usernames
    assert "admin_hosp" in usernames

    # 2. Request dev token via API
    token_res = await client.post("/api/v1/auth/dev-token", json={"username": "dr_weber"})
    assert token_res.status_code == 200
    data = token_res.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["user"]["username"] == "dr_weber"

    # 3. Access protected /me endpoint
    headers = {"Authorization": f"Bearer {data['access_token']}"}
    me_res = await client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["username"] == "dr_weber"
    assert "physician" in me_res.json()["roles"]

    # 4. Access protected /me without token -> 401
    unauth_res = await client.get("/api/v1/auth/me")
    assert unauth_res.status_code == 401


async def test_triage_validation_with_bearer_token_and_audit_log_binding(client):
    # Create an emergent ESI 2 patient
    payload = {
        "patient_id": "PAT-AUTH-001",
        "family_name": "Huber",
        "given_name": "Monika",
        "age": 62,
        "gender": "female",
        "chief_complaint": "Crushing substernal chest pain radiating to left arm",
        "heart_rate": 112.0,
        "systolic_bp": 165.0,
        "diastolic_bp": 98.0,
        "respiratory_rate": 24.0,
        "spo2": 94.0,
        "temperature_c": 37.1,
        "pain_score": 9.0,
        "consciousness": "Alert",
    }
    create_res = await client.post("/api/v1/triage/assess", json=payload)
    assert create_res.status_code == 200
    assessment_id = create_res.json()["id"]
    assert create_res.json()["prediction"]["esi_level"] == 2

    # Generate nurse and physician tokens
    nurse_token = create_dev_token("nurse_schmidt")
    physician_token = create_dev_token("dr_weber")

    # 1. Nurse attempts downgrade -> 403 Forbidden
    downgrade_payload = {
        "nurse_id": "ignored_in_favor_of_jwt",
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "Symptoms resolved spontaneously after 10 minutes.",
    }
    nurse_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}",
        json=downgrade_payload,
        headers={"Authorization": f"Bearer {nurse_token}"},
    )
    assert nurse_res.status_code == 403
    assert "RBAC Authorization Required" in nurse_res.json()["detail"]

    # 2. Physician performs downgrade with justification -> 200 OK
    physician_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}",
        json=downgrade_payload,
        headers={"Authorization": f"Bearer {physician_token}"},
    )
    assert physician_res.status_code == 200
    body = physician_res.json()
    assert body["status"] == "success"
    assert body["nurse_override_level"] == 3
    assert body["clinician_id"] == "dr_weber"

    # 3. Verify audit trail contains authenticated physician identity
    audit_res = await client.get(
        f"/api/v1/triage/audit-trail/{assessment_id}",
        headers={"Authorization": f"Bearer {physician_token}"},
    )
    assert audit_res.status_code == 200
    events = audit_res.json()["events"]
    assert len(events) >= 2  # initial assessment + override
    override_event = [e for e in events if e["action"] == "OVERRIDE"][0]
    assert override_event["clinician_id"] == "dr_weber"
    assert override_event["is_overridden"] is True
    assert override_event["override_esi"] == 3
    assert len(override_event["integrity_hash"]) == 64
