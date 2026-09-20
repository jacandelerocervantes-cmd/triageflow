"""Tests for Featherless.ai and ElevenLabs external integrations.

All variables and functions strictly in English.
"""
import pytest

from api.auth import create_dev_token
from services.elevenlabs_service import AdvancedElevenLabsClient, ElevenLabsClient, VoicePersona
from services.featherless_service import FeatherlessClient

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_integrations_status_endpoint(client):
    response = await client.get("/api/v1/integrations/status")
    assert response.status_code == 200
    data = response.json()
    assert "featherless" in data
    assert "elevenlabs" in data
    assert data["featherless"]["model"] == "meta-llama/Meta-Llama-3.1-8B-Instruct"
    assert "configured" in data["featherless"]
    assert "configured" in data["elevenlabs"]


def test_featherless_fallback_offline():
    client_instance = FeatherlessClient(api_key=None)
    assert client_instance.is_configured is False

    rationale_en = client_instance.generate_clinical_rationale(
        esi_level=2,
        chief_complaint="Severe dyspnea",
        vitals={"heart_rate": 125, "systolic_bp": 95, "spo2": 89},
        attributions=[{"feature_name": "spo2", "value": 89, "weight": 1.8}],
        language="en",
    )
    assert "ESI-2" in rationale_en
    assert "Severe dyspnea" in rationale_en

    rationale_de = client_instance.generate_clinical_rationale(
        esi_level=1,
        chief_complaint="Cardiac arrest",
        vitals={"heart_rate": 0, "systolic_bp": 0, "spo2": 50},
        attributions=[{"feature_name": "systolic_bp", "value": 0, "weight": 3.5}],
        language="de",
    )
    assert "ESI-1" in rationale_de
    assert "Cardiac arrest" in rationale_de


def test_elevenlabs_fallback_alert():
    client_instance = ElevenLabsClient(api_key=None)
    assert client_instance.is_configured is False

    alert_text = client_instance.build_triage_alert_message(
        patient_id="PAT-999",
        esi_level=1,
        chief_complaint="Severe trauma",
        recommended_action="Prepare resuscitation bay",
        language="en",
    )
    assert "Attention: Patient PAT-999" in alert_text
    assert "ESI Level 1" in alert_text

    # Audio synthesis without API key gracefully returns None
    audio_output = client_instance.generate_audio_alert(alert_text)
    assert audio_output is None


async def test_voice_alert_endpoint_fallback(client):
    # 1. Create a patient assessment
    payload = {
        "patient_id": "PAT-VOICE-01",
        "family_name": "Hoffmann",
        "given_name": "Sophie",
        "age": 28,
        "gender": "female",
        "chief_complaint": "Active GI bleed",
        "heart_rate": 128.0,
        "systolic_bp": 92.0,
        "diastolic_bp": 58.0,
        "respiratory_rate": 24.0,
        "spo2": 95.0,
        "temperature_c": 37.2,
        "pain_score": 8.0,
        "consciousness": "Alert",
    }
    assess_res = await client.post("/api/v1/triage/assess", json=payload, headers=NURSE_AUTH)
    assert assess_res.status_code == 200
    assessment_id = assess_res.json()["id"]

    # 2. Request voice alert endpoint with authorized clinician credentials
    voice_res = await client.get(f"/api/v1/triage/voice-alert/{assessment_id}?language=en", headers=NURSE_AUTH)
    assert voice_res.status_code == 200
    data = voice_res.json()
    assert data["assessment_id"] == assessment_id
    assert "alert_message" in data
    assert "Active GI bleed" in data["alert_message"] or "ESI Level" in data["alert_message"]


def test_elevenlabs_advanced_persona_selection():
    client_instance = AdvancedElevenLabsClient(api_key=None)

    # ESI 1 resuscitation must trigger CRITICAL_RESUSCITATION persona
    persona_crit = client_instance.select_persona_for_triage(esi_level=1, audience="nurse")
    assert persona_crit == VoicePersona.CRITICAL_RESUSCITATION

    # ESI 3 nurse update must trigger CLINICAL_BRIEFING persona
    persona_brief = client_instance.select_persona_for_triage(esi_level=3, audience="nurse")
    assert persona_brief == VoicePersona.CLINICAL_BRIEFING

    # Patient-facing message must trigger PATIENT_REASSURANCE persona
    persona_patient = client_instance.select_persona_for_triage(esi_level=2, audience="patient")
    assert persona_patient == VoicePersona.PATIENT_REASSURANCE


def test_elevenlabs_hands_free_nurse_dictation_parsing():
    client_instance = AdvancedElevenLabsClient(api_key=None)
    nurse_speech = "Patient Schmidt, 64 years old, chest pain, BP 138 over 88, pulse of 105, saturation 91, respiratory rate 24"

    parsed = client_instance.parse_hands_free_nurse_dictation(nurse_speech)
    extracted = parsed["extracted_vitals"]

    assert extracted["systolic_bp"] == 138.0
    assert extracted["diastolic_bp"] == 88.0
    assert extracted["heart_rate"] == 105.0
    assert extracted["spo2"] == 91.0
    assert extracted["respiratory_rate"] == 24.0
    assert extracted["age"] == 64


async def test_hands_free_nurse_voice_intake_endpoint(client):
    payload = {
        "dictation_transcript": "Patient Schmidt, 64 years old, chest pain, BP 140 over 90, pulse 115, saturation 92 percent, respiratory rate 20, temperature 37.0",
        "chief_complaint": "Acute severe angina",
        "pain_score": 8.0,
        "language": "en",
    }
    response = await client.post("/api/v1/triage/voice-intake", json=payload, headers=NURSE_AUTH)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert data["prediction"]["esi_level"] in [1, 2, 3]
    assert data.get("resourceType", data.get("resource_type")) == "RiskAssessment"


async def test_conversational_agent_config_endpoint(client):
    response = await client.get("/api/v1/triage/conversational-agent-config?language=de", headers=NURSE_AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["language"] == "de"
    assert "tools" in data
    tool_names = [t["name"] for t in data["tools"]]
    assert "record_vitals" in tool_names
    assert "trigger_emergency_resuscitation" in tool_names


async def test_patient_voice_guidance_endpoint(client):
    payload = {
        "esi_level": 3,
        "estimated_wait_minutes": 45,
        "language": "de",
    }
    response = await client.post("/api/v1/triage/patient-voice-guidance", json=payload, headers=NURSE_AUTH)
    assert response.status_code == 200
    data = response.json()
    assert data["esi_level"] == 3
    assert data["language"] == "de"
    assert "Wartezeit" in data["message"]


def test_elevenlabs_audio_isolation_offline():
    client_instance = AdvancedElevenLabsClient(api_key=None)
    fake_audio = b"\x00\x01\x02\x03fakeaudio"
    isolated = client_instance.isolate_audio(fake_audio)
    assert isolated == fake_audio
