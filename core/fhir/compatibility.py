"""
HL7 FHIR R4 <-> R5 Interoperability and Compatibility Bridge.
Translates modern FHIR Release 5 clinical triage resources into legacy
FHIR Release 4 structures required by existing Hospital Information Systems
(KIS/HIS: SAP IS-H, Epic Systems, CGM Clinical, Dedalus Orbis, Cerner Millennium).
All identifiers, models, and functions strictly in English.
"""
import json
from typing import Any, Dict, Union

from core.fhir.encounter import Encounter
from core.fhir.observation import Observation
from core.fhir.risk_assessment import RiskAssessment


def convert_risk_assessment_to_r4(assessment: Union[RiskAssessment, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Transforms an R5 RiskAssessment resource into FHIR R4 specification.
    Maps subject_id/encounter_id to R4 Reference objects and transforms
    glass-box explainability & conformal sets into standard R4 extensions.
    """
    data = assessment.model_dump() if isinstance(assessment, RiskAssessment) else dict(assessment)
    pred_data = data.get("prediction", {})

    extensions = [
        {
            "url": "http://clinical-triage.org/fhir/StructureDefinition/nurse-validated",
            "valueBoolean": bool(data.get("nurse_validated", False)),
        }
    ]
    if data.get("nurse_override_level") is not None:
        extensions.append({
            "url": "http://clinical-triage.org/fhir/StructureDefinition/nurse-override-level",
            "valueInteger": int(data["nurse_override_level"]),
        })

    comorbidities = pred_data.get("comorbidity_rules_triggered", [])
    if comorbidities:
        extensions.append({
            "url": "http://clinical-triage.org/fhir/StructureDefinition/comorbidity-rules-triggered",
            "valueString": ", ".join(comorbidities),
        })

    prediction_extensions = [
        {
            "url": "http://clinical-triage.org/fhir/StructureDefinition/conformal-prediction-set",
            "valueString": json.dumps(pred_data.get("conformal_prediction_set", [])),
        },
        {
            "url": "http://clinical-triage.org/fhir/StructureDefinition/is-borderline",
            "valueBoolean": bool(pred_data.get("is_borderline", False)),
        },
        {
            "url": "http://clinical-triage.org/fhir/StructureDefinition/recommended-action",
            "valueString": pred_data.get("recommended_action", ""),
        },
        {
            "url": "http://clinical-triage.org/fhir/StructureDefinition/is-safety-override",
            "valueBoolean": bool(pred_data.get("is_safety_override", False)),
        },
    ]

    esi_level = pred_data.get("esi_level", 3)
    esi_label = pred_data.get("esi_label", f"ESI-{esi_level}")

    r4_prediction = {
        "outcome": {
            "coding": [
                {
                    "system": "http://hl7.org/fhir/us/core/CodeSystem/esi",
                    "code": f"ESI-{esi_level}",
                    "display": esi_label,
                }
            ],
            "text": esi_label,
        },
        "probabilityDecimal": round(float(pred_data.get("confidence", 0.0)), 4),
        "qualitativeRisk": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/risk-probability",
                    "code": f"esi-{esi_level}",
                    "display": f"ESI Level {esi_level}",
                }
            ],
            "text": f"ESI Level {esi_level}",
        },
        "rationale": pred_data.get("clinical_rationale", ""),
        "extension": prediction_extensions,
    }

    r4_resource: Dict[str, Any] = {
        "resourceType": "RiskAssessment",
        "id": data.get("id"),
        "meta": {
            "profile": ["http://hl7.org/fhir/StructureDefinition/RiskAssessment"],
            "tag": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationValue", "code": "R4"}],
        },
        "status": data.get("status", "final"),
        "subject": {"reference": f"Patient/{data.get('subject_id')}"},
        "encounter": {"reference": f"Encounter/{data.get('encounter_id')}"},
        "occurrenceDateTime": data.get("occurrence_datetime"),
        "prediction": [r4_prediction],
        "extension": extensions,
    }

    if data.get("nurse_notes"):
        r4_resource["note"] = [{"text": data["nurse_notes"]}]

    return r4_resource


def convert_encounter_to_r4(encounter: Union[Encounter, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Transforms an R5 Encounter resource into FHIR R4 specification.
    Maps R5 class to R4 Coding structure and R5 completed status to R4 finished.
    """
    data = encounter.model_dump() if isinstance(encounter, Encounter) else dict(encounter)

    raw_status = data.get("status", "in-progress")
    status_str = raw_status.value if hasattr(raw_status, "value") else str(raw_status)
    r4_status = "finished" if status_str == "completed" else status_str

    raw_class = data.get("encounter_class", "EMER")
    class_str = raw_class.value if hasattr(raw_class, "value") else str(raw_class)

    r4_encounter: Dict[str, Any] = {
        "resourceType": "Encounter",
        "id": data.get("id"),
        "meta": {
            "profile": ["http://hl7.org/fhir/StructureDefinition/Encounter"],
            "tag": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationValue", "code": "R4"}],
        },
        "status": r4_status,
        "class": {
            "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
            "code": class_str,
            "display": "emergency" if class_str == "EMER" else class_str,
        },
        "subject": {"reference": f"Patient/{data.get('subject_id')}"},
        "period": {"start": data.get("start_time")},
        "reasonCode": [{"text": data.get("chief_complaint", "")}],
    }

    if data.get("triage_notes"):
        r4_encounter["serviceType"] = {"text": data["triage_notes"]}

    return r4_encounter


def convert_observation_to_r4(observation: Union[Observation, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Transforms an R5 Observation resource into FHIR R4 specification.
    Maps subject_id to R4 subject Reference and preserves coding/quantities.
    """
    data = observation.model_dump() if isinstance(observation, Observation) else dict(observation)

    r4_obs: Dict[str, Any] = {
        "resourceType": "Observation",
        "id": data.get("id"),
        "meta": {
            "profile": ["http://hl7.org/fhir/StructureDefinition/Observation"],
            "tag": [{"system": "http://terminology.hl7.org/CodeSystem/v3-ObservationValue", "code": "R4"}],
        },
        "status": data.get("status", "final"),
        "category": data.get("category", []),
        "code": data.get("code", {}),
        "subject": {"reference": f"Patient/{data.get('subject_id')}"},
        "effectiveDateTime": data.get("effective_datetime"),
    }

    if data.get("value_quantity"):
        r4_obs["valueQuantity"] = data["value_quantity"]
    elif data.get("value_string"):
        r4_obs["valueString"] = data["value_string"]
    elif data.get("value_integer") is not None:
        r4_obs["valueInteger"] = data["value_integer"]

    if data.get("component"):
        r4_obs["component"] = data["component"]

    return r4_obs

