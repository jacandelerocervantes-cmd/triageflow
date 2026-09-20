"""
Modelos HL7 FHIR Release 5 para representación de pacientes en AI Clinical Triage.
Migrado y adaptado de HSELITH-HUMAN DIGITAL TWIN.
"""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class HumanName(BaseModel):
    use: Optional[str] = Field(default="official", description="Uso del nombre: official | usual | temp")
    family: str = Field(description="Apellido principal del paciente")
    given: List[str] = Field(default_factory=list, description="Nombres de pila del paciente")


class Identifier(BaseModel):
    system: str = Field(description="Sistema de identificación (ej. urn:oid:hospital-record o de-krankenhaus-id)")
    value: str = Field(description="Identificador único del paciente (ej. MTE-TRIAGE-0001)")


class Patient(BaseModel):
    """
    Recurso FHIR R5 Patient.
    Representa la identidad demográfica del paciente que acude a urgencias.
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="Patient", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(description="ID alfanumérico único")
    identifier: List[Identifier] = Field(default_factory=list)
    active: bool = Field(default=True)
    name: List[HumanName] = Field(default_factory=list)
    gender: str = Field(description="male | female | other | unknown")
    birth_date: Optional[str] = Field(default=None, description="Fecha de nacimiento (YYYY-MM-DD)")
    age: Optional[int] = Field(default=None, ge=0, le=130, description="Edad cronológica en años")
