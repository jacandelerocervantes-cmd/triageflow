"""
Unit and integration tests for Clinical Safety Floor guardrails and assessment retrieval.
Tests disallowing dangerous downgrades of high-acuity patients.
"""
import pytest

from api.auth import create_dev_token

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}
PHYSICIAN_AUTH = {"Authorization": f"Bearer {create_dev_token('dr_weber')}"}


async def test_assessment_retrieval_endpoint(client):
    # 1. Ensure queue is seeded
    queue_res = await client.get("/api/v1/triage/queue", headers=NURSE_AUTH)
    assert queue_res.status_code == 200
    queue_data = queue_res.json()
    assert queue_data["queue_count"] >= 5

    first_item = queue_data["queue"][0]
    assessment_id = first_item["assessment_id"]

    # 2. Fetch full assessment
    get_res = await client.get(f"/api/v1/triage/assessment/{assessment_id}", headers=NURSE_AUTH)
    assert get_res.status_code == 200
    data = get_res.json()
    assert data.get("resourceType") == "RiskAssessment"
    assert "prediction" in data
    assert len(data["prediction"]["attributions"]) > 0


async def test_safety_floor_prevents_downgrade_without_justification(client):
    # Create critical patient with ESI 1 (cardiac arrest)
    payload = {
        "patient_id": "PAT-CRIT-001",
        "family_name": "Kraus",
        "given_name": "Otto",
        "age": 71,
        "gender": "male",
        "chief_complaint": "Severe respiratory arrest",
        "heart_rate": 145.0,
        "systolic_bp": 60.0,
        "diastolic_bp": 35.0,
        "respiratory_rate": 6.0,
        "spo2": 72.0,
        "temperature_c": 35.8,
        "pain_score": 0.0,
        "consciousness": "Unresponsive",
    }
    create_res = await client.post("/api/v1/triage/assess", json=payload)
    assert create_res.status_code == 200
    assessment_id = create_res.json()["id"]

    # 1. Nurse attempts downgrade of critical ESI-1 -> 403 Forbidden
    nurse_payload = {
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "Patient seems slightly improved.",
    }
    nurse_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=nurse_payload, headers=NURSE_AUTH
    )
    assert nurse_res.status_code == 403
    assert "RBAC Authorization Required" in nurse_res.json()["detail"]

    # 2. Physician attempts downgrade to ESI 3 without justification notes (< 20 chars) -> 422
    val_payload = {
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "ok",  # too short (< 20 chars)
    }
    downgrade_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=val_payload, headers=PHYSICIAN_AUTH
    )
    assert downgrade_res.status_code == 422
    assert "Mandate" in downgrade_res.json()["detail"]

    # 3. Physician attempts downgrade to non-urgent ESI 4 with active safety override -> 422
    val_payload_nonurgent = {
        "nurse_validated": True,
        "nurse_override_level": 4,
        "nurse_notes": "Patient looks calmer now but blood pressure still low.",
    }
    downgrade_res2 = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=val_payload_nonurgent, headers=PHYSICIAN_AUTH
    )
    assert downgrade_res2.status_code == 422
    assert "Violation" in downgrade_res2.json()["detail"]


async def test_safety_floor_permits_downgrade_with_proper_justification(client):
    # Emergent patient with ESI 2 (acute chest pain) without shock collapse override
    payload = {
        "patient_id": "PAT-CHEST-001",
        "family_name": "Bauer",
        "given_name": "Stefan",
        "age": 58,
        "gender": "male",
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
    assert create_res.json()["prediction"]["esi_level"] == 2
    assessment_id = create_res.json()["id"]

    # 1. Unauthenticated request (no Bearer token) -> HTTP 401, never trusted from body alone
    anon_payload = {
        "nurse_id": "admin_hosp",  # attempted identity spoof via request body
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "Attempting to impersonate an administrator without a token.",
    }
    anon_res = await client.post(f"/api/v1/triage/validate/{assessment_id}", json=anon_payload)
    assert anon_res.status_code == 401

    # 2. Nurse attempts downgrade without physician privileges -> HTTP 403 Forbidden
    nurse_payload = {
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "ECG completed, nitroglycerin administered, pain decreasing.",
    }
    nurse_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=nurse_payload, headers=NURSE_AUTH
    )
    assert nurse_res.status_code == 403
    assert "RBAC Authorization Required" in nurse_res.json()["detail"]

    # 3. Emergency Physician (dr_weber) authorizes downgrade with thorough justification -> HTTP 200
    physician_payload = {
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "ECG shows no STEMI, serial troponin negative, pain controlled, downgraded to urgent ESI-3.",
    }
    val_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=physician_payload, headers=PHYSICIAN_AUTH
    )
    assert val_res.status_code == 200
    assert val_res.json()["status"] == "success"
    assert val_res.json()["nurse_override_level"] == 3
    assert val_res.json()["clinician_id"] == "dr_weber"
