"""
Integration tests for FastAPI Triage endpoints.
All variables and field names strictly in English.
"""
import pytest

from api.auth import create_dev_token

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_health_check(client):
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data


async def test_triage_assessment_critical_patient(client):
    # Cardiac arrest / severe shock -> must trigger ESI 1
    payload = {
        "patient_id": "PAT-TEST-001",
        "family_name": "Schmidt",
        "given_name": "Karl",
        "age": 68,
        "gender": "male",
        "chief_complaint": "Cardiac arrest",
        "heart_rate": 130.0,
        "systolic_bp": 65.0,
        "diastolic_bp": 40.0,
        "respiratory_rate": 8.0,
        "spo2": 78.0,
        "temperature_c": 36.0,
        "pain_score": 0.0,
        "consciousness": "Unresponsive",
    }
    response = await client.post("/api/v1/triage/assess", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data.get("resourceType", data.get("resource_type")) == "RiskAssessment"
    prediction = data["prediction"]
    assert prediction["esi_level"] == 1
    assert prediction["is_safety_override"] is True
    assert prediction["esi_color"] == "#DC2626"


async def test_triage_assessment_less_urgent_patient(client):
    # Sprained ankle with normal vitals -> should be ESI 4
    payload = {
        "patient_id": "PAT-TEST-002",
        "family_name": "Weber",
        "given_name": "Anna",
        "age": 32,
        "gender": "female",
        "chief_complaint": "Sprained ankle",
        "heart_rate": 74.0,
        "systolic_bp": 122.0,
        "diastolic_bp": 78.0,
        "respiratory_rate": 14.0,
        "spo2": 98.0,
        "temperature_c": 36.6,
        "pain_score": 4.0,
        "consciousness": "Alert",
    }
    response = await client.post("/api/v1/triage/assess", json=payload)
    assert response.status_code == 200
    data = response.json()
    prediction = data["prediction"]
    assert prediction["esi_level"] in [4, 5]
    assert len(prediction["attributions"]) > 0


async def test_triage_queue_sorting(client):
    response = await client.get("/api/v1/triage/queue", headers=NURSE_AUTH)
    assert response.status_code == 200
    data = response.json()
    queue = data["queue"]
    assert len(queue) >= 2
    # Check that queue is ordered by priority: ESI 1 first, then higher numbers
    levels = [item["esi_level"] for item in queue]
    assert levels == sorted(levels)


async def test_nurse_validation_flow(client):
    # First create an assessment
    payload = {
        "patient_id": "PAT-TEST-003",
        "family_name": "Bauer",
        "given_name": "Max",
        "age": 45,
        "gender": "male",
        "chief_complaint": "Abdominal pain",
        "heart_rate": 95.0,
        "systolic_bp": 130.0,
        "diastolic_bp": 85.0,
        "respiratory_rate": 18.0,
        "spo2": 97.0,
        "temperature_c": 37.5,
        "pain_score": 7.0,
        "consciousness": "Alert",
    }
    create_res = await client.post("/api/v1/triage/assess", json=payload)
    assert create_res.status_code == 200
    assessment_id = create_res.json()["id"]

    # Validate with nurse confirmation
    validation_payload = {
        "nurse_validated": True,
        "nurse_notes": "Confirmed triage recommendation. Ultrasound ordered.",
    }
    val_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=validation_payload, headers=NURSE_AUTH
    )
    assert val_res.status_code == 200
    assert val_res.json()["nurse_validated"] is True


async def test_metrics_endpoint(client):
    response = await client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "metrics" in data
    assert data["metrics"]["quadratic_weighted_kappa"]["value"] >= 0.650


async def test_comorbidity_anticoagulation_escalation_and_conformal_set(client):
    payload = {
        "patient_id": "PAT-DOAC-001",
        "family_name": "Kraus",
        "given_name": "Erich",
        "age": 74,
        "gender": "male",
        "chief_complaint": "Minor slip and fall with forehead bump",
        "heart_rate": 78.0,
        "systolic_bp": 128.0,
        "diastolic_bp": 82.0,
        "respiratory_rate": 16.0,
        "spo2": 98.0,
        "temperature_c": 36.8,
        "pain_score": 2.0,
        "consciousness": "Alert",
        "has_anticoagulation": True,
        "has_head_trauma": True,
        "source": "ambulance",
    }
    res = await client.post("/api/v1/triage/assess", json=payload)
    assert res.status_code == 200
    data = res.json()
    pred = data["prediction"]

    # NICE CG176 forces ESI-2 for anticoagulated head trauma
    assert pred["esi_level"] == 2
    assert "RULE-DOAC-TBI" in pred["comorbidity_rules_triggered"]
    assert "conformal_prediction_set" in pred
    assert len(pred["conformal_prediction_set"]) >= 1


async def test_audit_trail_endpoint_and_immutability(client):
    # 1. Create intake
    payload = {
        "patient_id": "PAT-AUDIT-002",
        "family_name": "Wolf",
        "given_name": "Sarah",
        "age": 35,
        "chief_complaint": "Mild ankle sprain",
        "heart_rate": 72.0,
        "systolic_bp": 118.0,
        "diastolic_bp": 76.0,
        "respiratory_rate": 14.0,
        "spo2": 99.0,
        "temperature_c": 36.6,
        "pain_score": 3.0,
        "consciousness": "Alert",
    }
    create_res = await client.post("/api/v1/triage/assess", json=payload)
    assert create_res.status_code == 200
    assessment_id = create_res.json()["id"]

    # 2. Check initial audit trail
    audit_res = await client.get(f"/api/v1/triage/audit-trail/{assessment_id}", headers=NURSE_AUTH)
    assert audit_res.status_code == 200
    audit_data = audit_res.json()
    assert audit_data["events_count"] == 1
    assert audit_data["events"][0]["action"] == "ASSESSMENT"

    # 3. Clinician overrides triage level with justification
    val_payload = {
        "nurse_validated": True,
        "nurse_override_level": 3,
        "nurse_notes": "Deformity identified on exam; suspect bimalleolar fracture requiring multiple imaging views.",
    }
    val_res = await client.post(
        f"/api/v1/triage/validate/{assessment_id}", json=val_payload, headers=NURSE_AUTH
    )
    assert val_res.status_code == 200

    # 4. Check updated audit trail
    audit_res2 = await client.get(f"/api/v1/triage/audit-trail/{assessment_id}", headers=NURSE_AUTH)
    assert audit_res2.status_code == 200
    events = audit_res2.json()["events"]
    assert len(events) == 2
    override_event = events[1]
    assert override_event["action"] == "OVERRIDE"
    assert override_event["override_esi"] == 3
    assert "bimalleolar" in override_event["override_justification"]
    assert len(override_event["integrity_hash"]) == 64
