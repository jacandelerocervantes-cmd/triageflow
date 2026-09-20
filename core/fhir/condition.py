"""
Modelos HL7 FHIR Release 5 para condiciones clínicas y motivos de consulta.
Migrado y adaptado de HSELITH-HUMAN DIGITAL TWIN.
"""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from .observation import CodeableConcept


class Condition(BaseModel):
    """
    Recurso FHIR R5 Condition.
    Representa el motivo de consulta principal (chief complaint) y antecedentes clínicos.
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="Condition", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(description="ID de la condición")
    clinical_status: str = Field(default="active", description="active | recurrence | relapse | inactive | resolved")
    verification_status: str = Field(default="provisional", description="unconfirmed | provisional | differential | confirmed")
    code: CodeableConcept = Field(description="Código de síntoma o diagnóstico (SNOMED CT o texto)")
    subject_id: str = Field(description="ID del paciente")
    onset_datetime: Optional[str] = Field(default=None, description="Fecha/hora de inicio de los síntomas")
