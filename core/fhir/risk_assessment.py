"""
Modelos HL7 FHIR Release 5 para evaluación de riesgo y prioridad de triaje ESI.
"""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class FeatureAttribution(BaseModel):
    """
    Contribución exacta derivada del modelo de caja de cristal (EBM).
    Sin aproximaciones locales; representa el peso aditivo real fi(xi).
    """
    feature_name: str = Field(description="Nombre de la variable clínica (ej. spo2, heart_rate)")
    display_name: str = Field(description="Nombre legible para la enfermera (ej. Saturación O2, Frecuencia Cardíaca)")
    value: float | str = Field(description="Valor medido del paciente")
    weight: float = Field(description="Contribución aditiva al log-odds del nivel asignado")
    direction: str = Field(description="increases_risk | decreases_risk | neutral")
    clinical_note: Optional[str] = Field(default=None, description="Interpretación clínica breve")


class SupplementaryExplanation(BaseModel):
    """Optional non-decisional explanation isolated from clinical rationale."""

    text: str = Field(min_length=1, max_length=300)
    source: Literal["featherless", "local_fallback"]
    used_local_fallback: bool


class TriagePrediction(BaseModel):
    """
    Salida estructurada del modelo EBM + Safety Guardrails.
    """
    esi_level: int = Field(ge=1, le=5, description="Nivel ESI asignado (1: Inmediato a 5: No urgente)")
    esi_label: str = Field(description="Etiqueta clínica (ej. ESI-1 Immediate, ESI-2 Emergent)")
    esi_color: str = Field(description="Código de color estándar: #DC2626 (1), #EA580C (2), #CA8A04 (3), #16A34A (4), #2563EB (5)")
    confidence: float = Field(ge=0.0, le=1.0, description="Confianza probabilística calibrada")
    probabilities: Dict[str, float] = Field(description="Distribución de probabilidad por cada nivel ESI 1 al 5")
    is_safety_override: bool = Field(default=False, description="True si una regla dura de signos vitales forzó la prioridad")
    safety_override_reason: Optional[str] = Field(default=None, description="Razón del override de seguridad")
    attributions: List[FeatureAttribution] = Field(default_factory=list, description="Factores clínicos determinantes")
    clinical_rationale: str = Field(description="Justificación clínica en lenguaje natural para la enfermera")
    supplementary_explanation: Optional[SupplementaryExplanation] = Field(default=None)
    recommended_action: str = Field(description="Acción inmediata recomendada según protocolo ESI")
    conformal_prediction_set: List[int] = Field(default_factory=list, description="Calibrated prediction set for coverage guarantee")
    is_borderline: bool = Field(default=False, description="True if prediction set contains > 1 ESI levels")
    decision_margin: float = Field(default=0.0, description="Difference between top-1 and top-2 class probabilities")
    comorbidity_rules_triggered: List[str] = Field(default_factory=list, description="Triggered evidence-based comorbidity rules")


class RiskAssessment(BaseModel):
    """
    Recurso FHIR R5 RiskAssessment.
    Encapsula la estratificación del riesgo del paciente en urgencias.
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="RiskAssessment", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(description="ID de la evaluación (ej. RA-2026-001)")
    status: str = Field(default="final", description="preliminary | final | amended")
    subject_id: str = Field(description="ID del paciente evaluado")
    encounter_id: str = Field(description="ID del episodio de urgencias")
    occurrence_datetime: str = Field(description="Marca de tiempo de la evaluación")
    prediction: TriagePrediction = Field(description="Predicción y explicabilidad clínica ESI")
    nurse_validated: bool = Field(default=False, description="True si la enfermera validó la recomendación")
    nurse_override_level: Optional[int] = Field(default=None, ge=1, le=5, description="Nivel ESI modificado manualmente si aplica")
    nurse_notes: Optional[str] = Field(default=None, description="Notas de revisión de enfermería")
