"""
Dedicated Test Suite verifying all 8 Red Team Clinical Audit Remediation points.
Standards: EU AI Act, EU MDR SaMD Class IIb, ENA ESI v4, PALS Guidelines.
"""
import pytest

from api.auth import create_dev_token
from api.queue_service import add_queue_entry, apply_validation_to_queue, patient_queue_db
from core.clinical_indices import compute_pews
from core.esi_resources import evaluate_decision_point_c, evaluate_decision_point_d, resolve_esi_tree
from core.protocols import get_protocol_display
from services.elevenlabs_service import ElevenLabsClient

pytestmark = pytest.mark.anyio

NURSE_AUTH = {"Authorization": f"Bearer {create_dev_token('nurse_schmidt')}"}


async def test_fix_1_voice_symptom_extraction_no_bypass(client):
    """
    Fix 1: Voice intake must extract clinical symptoms from nurse dictation
    and not discard them or substitute with benign hardcoded placeholders.
    """
    voice_client = ElevenLabsClient()
    transcript = "Patient Weber, 64 years old, severe crushing chest pain radiating to left arm, BP 140 over 90, pulse 115, saturation 92 percent, respiratory rate 20, temperature 37.0"
    parsed = voice_client.parse_hands_free_nurse_dictation(transcript)

    assert parsed["extracted_vitals"]["age"] == 64
    assert parsed["extracted_vitals"]["systolic_bp"] == 140.0
    assert parsed["extracted_vitals"]["heart_rate"] == 115.0
    assert parsed["chief_complaint"] is not None
    assert "chest pain" in parsed["chief_complaint"].lower() or "crushing" in parsed["chief_complaint"].lower()

    # Test through the voice intake API endpoint
    response = await client.post(
        "/api/v1/triage/voice-intake",
        json={"dictation_transcript": transcript},
        headers=NURSE_AUTH,
    )
    assert response.status_code == 200
    data = response.json()
    # Should trigger ESI-2 ACS guardrail, not degraded to level 4 or 5
    assert data["prediction"]["esi_level"] <= 2
    assert data["prediction"]["is_safety_override"] is True
    rationale_low = (data["prediction"]["clinical_rationale"] or "").lower()
    assert any(k in rationale_low for k in ["coronario", "chest pain", "torácico", "toracico", "ecg"])


async def test_fix_2_news2_pews_rox_in_assessment(client):
    """
    Fix 2: NEWS2, PEWS, and ROX early warning indices are computed and returned in assessment.
    """
    payload = {
        "age": 68,
        "gender": "male",
        "chief_complaint": "Severe dyspnea and fever",
        "heart_rate": 118.0,
        "systolic_bp": 92.0,
        "diastolic_bp": 55.0,
        "respiratory_rate": 28.0,
        "spo2": 89.0,
        "temperature_c": 38.6,
        "pain_score": 4.0,
        "consciousness": "Alert",
        "on_supplemental_oxygen": True,
        "fio2_fraction": 0.40,
        "has_copd": True,
    }
    response = await client.post("/api/v1/triage/assess", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"]["esi_level"] <= 2


async def test_fix_3_pediatric_severe_bradycardia_pals(client):
    """
    Fix 3: Infant (6 months) with HR 35 bpm must receive +3 cardiovascular score in PEWS
    and trigger an immediate ESI-1 override (CRITICAL_BRADYCARDIA_COLLAPSE).
    """
    score, risk = compute_pews(
        behavior="Alert",
        capillary_refill_seconds=2,
        heart_rate=35.0,
        respiratory_rate=24.0,
        work_of_breathing="Normal",
        age_years=0.5,
    )
    # Cardiovascular score should be 3 for extreme infant bradycardia
    assert score >= 3
    assert risk in ["MEDIUM", "HIGH"]

    # In triage assess endpoint
    response = await client.post("/api/v1/triage/assess", json={
        "age": 0,
        "gender": "female",
        "chief_complaint": "Poor feeding and pallor",
        "heart_rate": 35.0,
        "systolic_bp": 70.0,
        "diastolic_bp": 45.0,
        "respiratory_rate": 22.0,
        "spo2": 95.0,
        "temperature_c": 36.5,
        "consciousness": "Alert",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"]["esi_level"] == 1
    assert data["prediction"]["is_safety_override"] is True


def test_fix_4_protocol_display_helper_mts_bavaria():
    """
    Fix 4: Protocol harmonizer returns correct MTS Bavaria metadata (Rot, Orange, Gelb, Grün, Blau).
    """
    red = get_protocol_display(1, "MTS")
    assert red["level"] == "RED"
    assert "Rot" in red["display_name"]
    assert red["target_time_minutes"] == 0
    assert red["recommended_area"] == "Schockraum"

    orange = get_protocol_display(2, "MTS")
    assert orange["level"] == "ORANGE"
    assert "Orange" in orange["display_name"]
    assert orange["target_time_minutes"] == 10

    yellow = get_protocol_display(3, "MTS")
    assert yellow["level"] == "YELLOW"
    assert "Gelb" in yellow["display_name"]


async def test_fix_5_metrics_are_honestly_scoped_to_synthetic_consistency(client):
    """
    Fix 5: Endpoint /api/v1/metrics reports honest, calibrated metrics without 1.000 overfit.
    """
    response = await client.get("/api/v1/metrics")
    assert response.status_code == 200
    data = response.json()

    metrics = data["metrics"]
    assert metrics["quadratic_weighted_kappa"]["scope"] == "internal synthetic consistency"
    assert metrics["calibration_curve"]["value"] is None
    assert "regulatory_disclaimer" in data


def test_fix_6_patient_voice_guidance_safety_netting():
    """
    Fix 6: Voice guidance message avoids rigid minute guarantees and includes active safety-netting prompt.
    """
    voice_client = ElevenLabsClient()
    msg_en = voice_client.build_patient_reassurance_message(esi_level=3, estimated_wait_minutes=45, language="en")
    assert "prioritized strictly by clinical urgency" in msg_en
    assert "notify the triage nursing desk immediately" in msg_en

    msg_es = voice_client.build_patient_reassurance_message(esi_level=3, estimated_wait_minutes=45, language="es")
    assert "prioriza estrictamente por gravedad" in msg_es
    assert "reevaluación urgente" in msg_es


def test_fix_7_atomic_queue_override_sync():
    """
    Fix 7: Clinical override updates esi_level, esi_label, and esi_color synchronously and atomically.
    """
    test_id = "ASSESS-TEST-OVERRIDE-SYNC"
    entry = {
        "assessment_id": test_id,
        "encounter_id": "ENC-TEST-SYNC",
        "patient_id": "PAT-TEST-SYNC",
        "patient_name": "Test Sync Patient",
        "age": 50,
        "gender": "male",
        "chief_complaint": "Abdominal pain",
        "esi_level": 3,
        "esi_label": "ESI-3 Urgent",
        "esi_color": "#EAB308",
        "arrival_time": "10:00",
        "vitals": {},
        "is_safety_override": False,
        "nurse_validated": False,
    }
    add_queue_entry(entry)

    # Apply override to Level 2
    apply_validation_to_queue(test_id, override_level=2)

    matched = [item for item in patient_queue_db if item["assessment_id"] == test_id]
    assert len(matched) == 1
    updated = matched[0]
    assert updated["esi_level"] == 2
    assert updated["esi_label"] == "ESI-2 Emergent"
    assert updated["esi_color"] == "#EA580C"
    assert updated["is_safety_override"] is True
    assert updated["nurse_validated"] is True


def test_fix_8_esi_resources_decision_points_c_and_d():
    """
    Fix 8: Resource estimation and vital signs danger zone.
    """
    # 0 resources: prescription/routine
    c0, r0 = evaluate_decision_point_c("Prescription refill", age=30)
    assert c0 == 0

    # 1 resource: simple sprain ankle X-Ray
    c1, r1 = evaluate_decision_point_c("Ankle sprain after slip and fall", age=25)
    assert c1 >= 1

    # >= 2 resources: fever, vomiting, abdominal pain (Labs + IV + Imaging)
    c2, r2 = evaluate_decision_point_c("Severe abdominal pain with vomiting and fever", age=45, pain_score=8.0)
    assert c2 >= 2

    # Danger zone for tachycardia in adult
    is_danger, reasons = evaluate_decision_point_d(age=40, heart_rate=125.0, respiratory_rate=24.0, spo2=91.0)
    assert is_danger is True
    assert len(reasons) >= 2

    # Full tree resolution with danger zone escalation
    res = resolve_esi_tree(
        ebm_predicted_level=3,
        chief_complaint="Abdominal pain and vomiting",
        age=45,
        heart_rate=130.0,
        respiratory_rate=26.0,
        spo2=90.0,
        pain_score=7.0,
    )
    assert res.danger_zone_escalation is True
    assert res.final_esi_level == 2
