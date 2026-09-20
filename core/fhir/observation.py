"""
Modelos HL7 FHIR Release 5 para observaciones y mediciones de signos vitales.
Migrado y adaptado de HSELITH-HUMAN DIGITAL TWIN.
"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class Coding(BaseModel):
    system: str = Field(description="Sistema de codificación (ej. http://loinc.org)")
    code: str = Field(description="Código estándar LOINC/SNOMED")
    display: Optional[str] = Field(default=None, description="Nombre legible de la medición")


class CodeableConcept(BaseModel):
    coding: List[Coding] = Field(default_factory=list)
    text: Optional[str] = None


class Quantity(BaseModel):
    value: float = Field(description="Magnitud numérica medida")
    unit: str = Field(description="Unidad clínica UCUM (ej. mmHg, bpm, %, Cel)")
    system: Optional[str] = Field(default="http://unitsofmeasure.org", description="UCUM standard")
    code: Optional[str] = None


class Observation(BaseModel):
    """
    Recurso FHIR R5 Observation.
    Utilizado para capturar signos vitales (HR, BP, RR, SpO2, Temp, Pain, Consciencia).
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="Observation", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(description="ID de la observación")
    status: str = Field(default="final", description="preliminary | final | amended")
    category: List[CodeableConcept] = Field(default_factory=list)
    code: CodeableConcept = Field(description="Tipo de medición LOINC/SNOMED")
    subject_id: str = Field(description="ID del paciente al que pertenece la observación")
    effective_datetime: str = Field(description="Marca de tiempo ISO-8601 de la toma de datos")
    value_quantity: Optional[Quantity] = None
    value_string: Optional[str] = None
    value_integer: Optional[int] = None
    component: List[Dict[str, Any]] = Field(default_factory=list, description="Para mediciones compuestas (ej. BP sistólica/diastólica)")
