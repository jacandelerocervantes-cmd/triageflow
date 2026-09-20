"""
Pre-seeded clinical presentations for MunichTech EXPO Hackathon demonstration.
Ensures the emergency queue has realistic, medically diverse patients on boot.
All variables strictly in English.
"""
from typing import Any, Callable, Dict, List

from api.schemas import TriageAssessmentRequest

DEMO_PATIENT_PAYLOADS: List[Dict[str, Any]] = [
    {
        "patient_id": "PAT-A109",
        "family_name": "Weber",
        "given_name": "Klaus",
        "age": 67,
        "gender": "male",
        "chief_complaint": "Crushing retrosternal chest pain radiating to left arm",
        "heart_rate": 118.0,
        "systolic_bp": 92.0,
        "diastolic_bp": 58.0,
        "respiratory_rate": 22.0,
        "spo2": 91.0,
        "temperature_c": 37.0,
        "pain_score": 8.0,
        "consciousness": "Alert",
        "has_chf": True,
    },
    {
        "patient_id": "PAT-B204",
        "family_name": "Müller",
        "given_name": "Sophie",
        "age": 4,
        "gender": "female",
        "chief_complaint": "Stridor, acute respiratory distress, cyanotic lips",
        "heart_rate": 165.0,
        "systolic_bp": 80.0,
        "diastolic_bp": 45.0,
        "respiratory_rate": 44.0,
        "spo2": 86.0,
        "temperature_c": 38.5,
        "pain_score": 6.0,
        "consciousness": "Alert",
        "risk_profile": "conservative",
    },
    {
        "patient_id": "PAT-C311",
        "family_name": "Yilmaz",
        "given_name": "Emre",
        "age": 42,
        "gender": "male",
        "chief_complaint": "High fever 39.4C, shivering, confusion, suspected sepsis",
        "heart_rate": 124.0,
        "systolic_bp": 88.0,
        "diastolic_bp": 54.0,
        "respiratory_rate": 26.0,
        "spo2": 94.0,
        "temperature_c": 39.4,
        "pain_score": 5.0,
        "consciousness": "Confused",
    },
    {
        "patient_id": "PAT-D405",
        "family_name": "Schmidt",
        "given_name": "Helmut",
        "age": 58,
        "gender": "male",
        "chief_complaint": "Moderate abdominal pain in right lower quadrant",
        "heart_rate": 86.0,
        "systolic_bp": 135.0,
        "diastolic_bp": 85.0,
        "respiratory_rate": 16.0,
        "spo2": 98.0,
        "temperature_c": 37.1,
        "pain_score": 4.0,
        "consciousness": "Alert",
    },
    {
        "patient_id": "PAT-E519",
        "family_name": "Schneider",
        "given_name": "Anna",
        "age": 26,
        "gender": "female",
        "chief_complaint": "Minor wrist sprain after rollerblade fall, alert and walking",
        "heart_rate": 72.0,
        "systolic_bp": 118.0,
        "diastolic_bp": 76.0,
        "respiratory_rate": 14.0,
        "spo2": 99.0,
        "temperature_c": 36.6,
        "pain_score": 3.0,
        "consciousness": "Alert",
    },
]


def seed_demo_patients(assess_fn: Callable[[TriageAssessmentRequest], Any]) -> None:
    """Executes full clinical triage pipeline for demo patients on startup."""
    for payload in DEMO_PATIENT_PAYLOADS:
        req = TriageAssessmentRequest(**payload)
        assess_fn(req)

