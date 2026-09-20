"""
Tests for HL7 FHIR R4 <-> R5 Interoperability and Compatibility Bridge.
Verifies conversion fidelity for RiskAssessment, Encounter, and Observation resources.
All variables and tests strictly in English.
"""
from core.fhir.compatibility import (
    convert_encounter_to_r4,
    convert_observation_to_r4,
    convert_risk_assessment_to_r4,
)
from core.fhir.encounter import Encounter, EncounterClass, EncounterStatus
from core.fhir.observation import CodeableConcept, Coding, Observation, Quantity
from core.fhir.risk_assessment import (
    FeatureAttribution,
    RiskAssessment,
    TriagePrediction,
)


def test_convert_risk_assessment_to_r4():
    prediction = TriagePrediction(
        esi_level=2,
        esi_label="ESI-2 Emergent",
        esi_color="#EA580C",
        confidence=0.88,
        probabilities={"1": 0.05, "2": 0.88, "3": 0.05, "4": 0.01, "5": 0.01},
        is_safety_override=True,
        safety_override_reason="Severe tachycardia HR=140 bpm",
        attributions=[
            FeatureAttribution(
                feature_name="heart_rate",
                display_name="Heart Rate",
                value=140.0,
                weight=1.55,
                direction="increases_risk",
            )
        ],
        clinical_rationale="Patient presents with critical tachycardia requiring immediate stabilization.",
        recommended_action="Immediate placement in resuscitation room. Continuous ECG.",
        conformal_prediction_set=[2, 3],
        is_borderline=True,
        decision_margin=0.83,
        comorbidity_rules_triggered=["RULE-CARDIOPULM-RESERVE"],
    )

    assessment = RiskAssessment(
        id="RA-TEST-001",
        status="final",
        subject_id="PAT-999",
        encounter_id="ENC-888",
        occurrence_datetime="2026-09-16T12:00:00Z",
        prediction=prediction,
        nurse_validated=True,
        nurse_override_level=2,
        nurse_notes="Verified by triage charge nurse.",
    )

    r4_dict = convert_risk_assessment_to_r4(assessment)

    assert r4_dict["resourceType"] == "RiskAssessment"
    assert r4_dict["id"] == "RA-TEST-001"
    assert r4_dict["status"] == "final"
    assert r4_dict["subject"]["reference"] == "Patient/PAT-999"
    assert r4_dict["encounter"]["reference"] == "Encounter/ENC-888"
    assert r4_dict["occurrenceDateTime"] == "2026-09-16T12:00:00Z"

    # Prediction structure in R4
    assert len(r4_dict["prediction"]) == 1
    pred_r4 = r4_dict["prediction"][0]
    assert pred_r4["outcome"]["coding"][0]["code"] == "ESI-2"
    assert pred_r4["probabilityDecimal"] == 0.88
    assert pred_r4["rationale"] == "Patient presents with critical tachycardia requiring immediate stabilization."

    # Verify R4 extensions for conformal set and borderline status
    ext_urls = {ext["url"]: ext.get("valueString") or ext.get("valueBoolean") for ext in pred_r4["extension"]}
    assert "http://clinical-triage.org/fhir/StructureDefinition/conformal-prediction-set" in ext_urls
    assert ext_urls["http://clinical-triage.org/fhir/StructureDefinition/is-borderline"] is True
    assert ext_urls["http://clinical-triage.org/fhir/StructureDefinition/is-safety-override"] is True


def test_convert_encounter_to_r4():
    encounter = Encounter(
        id="ENC-TEST-001",
        status=EncounterStatus.COMPLETED,
        encounter_class=EncounterClass.EMERGENCY,
        subject_id="PAT-999",
        start_time="2026-09-16T10:30:00Z",
        arrival_hour=10,
        chief_complaint="Severe retrosternal chest pain radiating to left arm",
        triage_notes="ECG ordered within 10 minutes",
    )

    r4_enc = convert_encounter_to_r4(encounter)

    assert r4_enc["resourceType"] == "Encounter"
    assert r4_enc["id"] == "ENC-TEST-001"
    # R5 completed maps to R4 finished
    assert r4_enc["status"] == "finished"
    assert r4_enc["class"]["code"] == "EMER"
    assert r4_enc["subject"]["reference"] == "Patient/PAT-999"
    assert r4_enc["period"]["start"] == "2026-09-16T10:30:00Z"
    assert r4_enc["reasonCode"][0]["text"] == "Severe retrosternal chest pain radiating to left arm"


def test_convert_observation_to_r4():
    obs = Observation(
        id="OBS-SPO2-001",
        status="final",
        category=[
            CodeableConcept(
                coding=[Coding(system="http://terminology.hl7.org/CodeSystem/observation-category", code="vital-signs")]
            )
        ],
        code=CodeableConcept(
            coding=[Coding(system="http://loinc.org", code="2708-6", display="Oxygen saturation in Arterial blood by Pulse oximetry")]
        ),
        subject_id="PAT-999",
        effective_datetime="2026-09-16T10:32:00Z",
        value_quantity=Quantity(value=91.0, unit="%", system="http://unitsofmeasure.org", code="%"),
    )

    r4_obs = convert_observation_to_r4(obs)

    assert r4_obs["resourceType"] == "Observation"
    assert r4_obs["id"] == "OBS-SPO2-001"
    assert r4_obs["status"] == "final"
    assert r4_obs["subject"]["reference"] == "Patient/PAT-999"
    assert r4_obs["valueQuantity"]["value"] == 91.0
    assert r4_obs["valueQuantity"]["unit"] == "%"

