"""Security, regression, and modular architecture tests for backend sanitization.

Verifies:
1. Voice endpoints strictly reject unauthenticated requests (HTTP 401).
2. Voice endpoints accept authorized clinician sessions (Bearer JWT).
3. Public waiting room kiosk (/api/v1/triage/public-status/{ticket_number}) remains public and Zero-PHI.
4. Integrations status (/api/v1/integrations/status) exposes zero base URLs, voice IDs, tokens, or secrets.
5. Central Python SecurityHeadersMiddleware injects required defensive headers.
6. Modular sub-routers, state registry, and extracted services preserve backward compatibility.
"""
import pytest

from api.auth import create_dev_token
from api.main import (
    app,
    assess_patient_triage,
    assessment_db,
    default_conformal_predictor,
    patient_queue_db,
    related_person_db,
)

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_voice_endpoints_reject_unauthenticated(client):
    """All clinical voice endpoints must reject unauthenticated requests with HTTP 401."""
    # 1. Voice alert retrieval
    res_alert = await client.get("/api/v1/triage/voice-alert/RA-NONEXISTENT")
    assert res_alert.status_code == 401, f"Expected 401, got {res_alert.status_code}"

    # 2. Voice alert stream
    res_stream = await client.get("/api/v1/triage/voice-alert/RA-NONEXISTENT/stream")
    assert res_stream.status_code == 401, f"Expected 401, got {res_stream.status_code}"

    # 3. Nurse voice intake
    res_intake = await client.post(
        "/api/v1/triage/voice-intake",
        json={"dictation_transcript": "Patient, 50yo, chest pain"},
    )
    assert res_intake.status_code == 401, f"Expected 401, got {res_intake.status_code}"

    # 4. Patient voice guidance
    res_guidance = await client.post(
        "/api/v1/triage/patient-voice-guidance",
        json={"esi_level": 3, "estimated_wait_minutes": 30, "language": "en"},
    )
    assert res_guidance.status_code == 401, f"Expected 401, got {res_guidance.status_code}"

    # 5. Conversational agent config
    res_agent = await client.get("/api/v1/triage/conversational-agent-config?language=de")
    assert res_agent.status_code == 401, f"Expected 401, got {res_agent.status_code}"


async def test_voice_endpoints_authorized_success(client):
    """Authorized clinician with valid Bearer token can successfully invoke voice operations."""
    # Patient voice guidance with nurse token
    guidance_payload = {
        "esi_level": 2,
        "estimated_wait_minutes": 15,
        "language": "en",
    }
    res_guidance = await client.post(
        "/api/v1/triage/patient-voice-guidance",
        json=guidance_payload,
        headers=NURSE_AUTH,
    )
    assert res_guidance.status_code == 200
    data = res_guidance.json()
    assert data["esi_level"] == 2
    assert "priority is Category 2" in data["message"]

    # Conversational agent config with nurse token
    res_agent = await client.get(
        "/api/v1/triage/conversational-agent-config?language=en",
        headers=NURSE_AUTH,
    )
    assert res_agent.status_code == 200
    assert "agent_name" in res_agent.json()


async def test_public_status_remains_public_zero_phi(client):
    """Public kiosk status endpoint remains accessible without credentials and leaks zero PHI."""
    # Create an assessment to ensure at least one patient is in queue
    assessment_payload = {
        "patient_id": "PAT-PUB-001",
        "family_name": "Mustermann",
        "given_name": "Erika",
        "age": 42,
        "gender": "female",
        "chief_complaint": "Acute wrist sprain",
        "heart_rate": 78.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "respiratory_rate": 16.0,
        "spo2": 99.0,
        "temperature_c": 36.6,
        "pain_score": 3.0,
        "consciousness": "Alert",
    }
    assess_res = await client.post("/api/v1/triage/assess", json=assessment_payload, headers=NURSE_AUTH)
    assert assess_res.status_code == 200

    # Retrieve queue to obtain a valid ticket number
    queue_res = await client.get("/api/v1/triage/queue", headers=NURSE_AUTH)
    assert queue_res.status_code == 200
    queue = queue_res.json()["queue"]
    ticket = queue[0]["ticket_number"]

    # Request public status WITHOUT any authorization headers
    pub_res = await client.get(f"/api/v1/triage/public-status/{ticket}")
    assert pub_res.status_code == 200
    pub_data = pub_res.json()

    # Verify public contract
    assert pub_data["ticket_number"] == ticket
    assert "queue_position" in pub_data
    assert "estimated_wait_band" in pub_data
    assert "status_category" in pub_data
    assert "status_color_hex" in pub_data

    # Zero-PHI verification: confirm no clinical/personal identifiers are present
    assert "patient_name" not in pub_data
    assert "patient_id" not in pub_data
    assert "vitals" not in pub_data
    assert "chief_complaint" not in pub_data
    assert "Mustermann" not in str(pub_data)
    assert "Erika" not in str(pub_data)


async def test_integrations_status_sanitization(client):
    """Integrations endpoint is public but strictly stripped of base URLs, voice IDs, and keys."""
    res = await client.get("/api/v1/integrations/status")
    assert res.status_code == 200
    data = res.json()

    assert "featherless" in data
    assert "elevenlabs" in data
    assert "configured" in data["featherless"]
    assert "configured" in data["elevenlabs"]

    # Critical security checks: no internal URLs, paths, voice IDs, or keys
    featherless_data = data["featherless"]
    assert "base_url" not in featherless_data
    assert "api_key" not in featherless_data

    elevenlabs_data = data["elevenlabs"]
    assert "voice_id" not in elevenlabs_data
    assert "base_url" not in elevenlabs_data
    assert "api_key" not in elevenlabs_data

    # Raw response body check for sensitive substrings
    raw_text = res.text.lower()
    for forbidden in ["base_url", "voice_id", "secret", "bearer", "password", "keycloak"]:
        assert forbidden not in raw_text


async def test_security_headers_middleware_present(client):
    """Every HTTP response must include the mandatory clinical security headers."""
    res = await client.get("/api/v1/health")
    assert res.status_code == 200

    headers = res.headers
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("X-Frame-Options") == "DENY"
    assert headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "default-src 'none'" in headers.get("Content-Security-Policy", "")


def test_modular_imports_and_route_compatibility():
    """Verifies that all modular sub-routers, state, and compat exports remain functional."""
    # Check backwards-compatible re-exports from api.main
    assert default_conformal_predictor is not None
    assert callable(assess_patient_triage)
    assert isinstance(assessment_db, dict)
    assert isinstance(patient_queue_db, list)
    assert isinstance(related_person_db, dict)

    # Verify all expected route paths exist on the FastAPI app via OpenAPI schema
    route_paths = set(app.openapi()["paths"])
    expected_paths = [
        "/api/v1/health",
        "/api/v1/metrics",
        "/api/v1/triage/assess",
        "/api/v1/triage/assessment/{assessment_id}",
        "/api/v1/triage/queue",
        "/api/v1/triage/public-status/{ticket_number}",
        "/api/v1/triage/queue/overdue-reassessment",
        "/api/v1/triage/reassess/{assessment_id}",
        "/api/v1/triage/notify-family/{assessment_id}",
        "/api/v1/triage/validate/{assessment_id}",
        "/api/v1/triage/audit-trail/{assessment_id}",
        "/api/v1/auth/dev-token",
        "/api/v1/auth/personas",
        "/api/v1/auth/me",
        "/api/v1/triage/voice-alert/{assessment_id}",
        "/api/v1/integrations/status",
        "/api/v1/triage/voice-alert/{assessment_id}/stream",
        "/api/v1/triage/voice-intake",
        "/api/v1/triage/conversational-agent-config",
        "/api/v1/triage/patient-voice-guidance",
    ]
    for expected in expected_paths:
        assert expected in route_paths, f"Missing route path: {expected}"


async def test_health_check_reports_model_loaded_after_init(client):
    """Health check endpoint should report valid status and model_loaded boolean."""
    res = await client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data
    assert isinstance(data["model_loaded"], bool)
    assert "conformal_calibrated" in data


async def test_voice_intake_missing_vitals_rejected_422(client):
    """Voice intake rejects partial dictation missing respiratory rate or temperature with 422, refusing to invent values."""
    res = await client.post(
        "/api/v1/triage/voice-intake",
        json={
            "dictation_transcript": "Patient Schmidt, 64 years old, chest pain, BP 140 over 90, pulse 115, saturation 92 percent",
        },
        headers=NURSE_AUTH,
    )
    assert res.status_code == 422
    data = res.json()
    assert "missing" in data["detail"]
    assert "respiratory_rate" in data["detail"]["missing"]
    assert "temperature_c" in data["detail"]["missing"]
