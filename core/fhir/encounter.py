"""
Modelos HL7 FHIR Release 5 para episodios de atención en urgencias (Encounter).
"""
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

from .condition import Condition
from .observation import Observation
from .patient import Patient


class EncounterStatus(str, Enum):
    PLANNED = "planned"
    IN_PROGRESS = "in-progress"
    ON_HOLD = "on-hold"
    DISCHARGED = "discharged"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class EncounterClass(str, Enum):
    EMERGENCY = "EMER"       # Emergency department
    AMBULATORY = "AMB"      # Outpatient / primary care
    INPATIENT = "IMP"       # Hospital admission


class Encounter(BaseModel):
    """
    Recurso FHIR R5 Encounter.
    Representa el episodio de triaje en el servicio de urgencias de Baviera (Notaufnahme).
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="Encounter", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(description="ID único del episodio (ej. ENC-2026-001)")
    status: EncounterStatus = Field(default=EncounterStatus.IN_PROGRESS)
    encounter_class: EncounterClass = Field(default=EncounterClass.EMERGENCY)
    subject_id: str = Field(description="ID del paciente (referencia a Patient.id)")
    patient: Optional[Patient] = Field(default=None, description="Datos del paciente si se proporcionan embebidos")
    start_time: str = Field(description="Hora de llegada / admisión ISO-8601")
    arrival_hour: Optional[int] = Field(default=None, ge=0, le=23, description="Hora de llegada (0-23)")
    chief_complaint: str = Field(description="Motivo de consulta en palabras del paciente o enfermera")
    conditions: List[Condition] = Field(default_factory=list)
    observations: List[Observation] = Field(default_factory=list)
    triage_notes: Optional[str] = Field(default=None, description="Notas clínicas iniciales de enfermería")
