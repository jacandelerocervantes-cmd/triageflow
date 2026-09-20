"""
Integration tests for FHIR R4 and R5 version negotiation in Triage API.
Tests query parameter ?fhir_version=R4 vs default R5.
"""
import pytest

pytestmark = pytest.mark.anyio


async def test_triage_assess_fhir_r4_output(client):
    payload = {
        "patient_id": "PAT-R4-001",
        "family_name": "Becker",
        "given_name": "Klaus",
        "age": 62,
        "chief_complaint": "Acute shortness of breath",
        "heart_rate": 105.0,
        "systolic_bp": 135.0,
        "diastolic_bp": 85.0,
        "respiratory_rate": 26.0,
        "spo2": 91.0,
        "temperature_c": 37.2,
        "pain_score": 2.0,
        "consciousness": "Alert",
        "has_copd": True,
    }
    response = await client.post("/api/v1/triage/assess?fhir_version=R4", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Verify FHIR R4 structure
    assert data["resourceType"] == "RiskAssessment"
    assert "subject" in data
    assert data["subject"]["reference"] == "Patient/PAT-R4-001"
    assert "encounter" in data
    assert data["encounter"]["reference"].startswith("Encounter/")
    assert "meta" in data
    assert any(tag["code"] == "R4" for tag in data["meta"].get("tag", []))

    # Verify R4 prediction
    assert len(data["prediction"]) == 1
    pred = data["prediction"][0]
    assert "outcome" in pred
    assert "probabilityDecimal" in pred
    assert "extension" in pred

    # Verify extensions for conformal and comorbidity
    urls = [ext["url"] for ext in pred["extension"]]
    assert "http://clinical-triage.org/fhir/StructureDefinition/conformal-prediction-set" in urls


async def test_triage_assess_default_fhir_r5_output(client):
    payload = {
        "patient_id": "PAT-R5-001",
        "family_name": "Schneider",
        "given_name": "Monika",
        "age": 45,
        "chief_complaint": "Mild abdominal cramping",
        "heart_rate": 78.0,
        "systolic_bp": 120.0,
        "diastolic_bp": 80.0,
        "respiratory_rate": 16.0,
        "spo2": 98.0,
        "temperature_c": 36.8,
        "pain_score": 3.0,
        "consciousness": "Alert",
    }
    response = await client.post("/api/v1/triage/assess", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Verify FHIR R5 structure (resourceType, subject_id, encounter_id directly on root)
    assert data.get("resourceType", data.get("resource_type")) == "RiskAssessment"
    assert data["subject_id"] == "PAT-R5-001"
    assert "encounter_id" in data
    assert "prediction" in data
    assert "esi_level" in data["prediction"]
