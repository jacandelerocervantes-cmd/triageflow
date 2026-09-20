"""
Servicio de Explicabilidad Clínica y Racionalización Determinista (Scaffolded Autonomy).
Convierte las contribuciones matemáticas exactas del EBM y los safety guardrails
en una narrativa clínica clara, verificable en segundos por el personal de enfermería.
"""
from typing import Any, Dict, List, Optional

from api.services.attribution_contracts import LocalAttribution
from core.fhir.risk_assessment import FeatureAttribution, TriagePrediction

FEATURE_DISPLAY_NAMES = {
    "spo2": "Saturación de Oxígeno (SpO2)",
    "heart_rate": "Frecuencia Cardíaca (FC)",
    "systolic_bp": "Presión Arterial Sistólica (PAS)",
    "diastolic_bp": "Presión Arterial Diastólica (PAD)",
    "respiratory_rate": "Frecuencia Respiratoria (FR)",
    "temperature_c": "Temperatura Corporal",
    "pain_score": "Escala de Dolor (EVA)",
    "consciousness": "Nivel de Consciencia",
    "chief_complaint": "Motivo de Consulta",
    "shock_index": "Shock Index (FC/PAS)",
    "mean_arterial_pressure": "Presión Arterial Media (PAM)",
    "pulse_pressure": "Presión de Pulso",
    "qsofa_score": "Puntuación qSOFA",
    "age": "Edad",
}

ESI_LABELS = {
    1: "ESI-1 Inmediato (Resucitación)",
    2: "ESI-2 Emergente (Alto Riesgo)",
    3: "ESI-3 Urgente (Múltiples Recursos)",
    4: "ESI-4 Menos Urgente (Recurso Único)",
    5: "ESI-5 No Urgente (Sin Recursos)",
}

ESI_COLORS = {
    1: "#DC2626",  # Rojo
    2: "#EA580C",  # Naranja
    3: "#CA8A04",  # Amarillo
    4: "#16A34A",  # Verde
    5: "#2563EB",  # Azul
}

ESI_RECOMMENDED_ACTIONS = {
    1: "Ingreso inmediato a Box de Reanimación / Shock Room. Activar equipo de resucitación sin demora.",
    2: "Ubicación en cama monitorizada de agudos. Evaluación médica emergente en menos de 10 minutos.",
    3: "Área de observación y diagnóstico. Requiere múltiples recursos (analítica, Rx/TAC, monitorización).",
    4: "Área de circuito rápido (Fast Track) o consulta de curas. Se prevé un único recurso diagnóstico/terapéutico.",
    5: "Sala de espera general o derivación a atención primaria ambulatoria. No requiere recursos hospitalarios complejos.",
}


def build_clinical_explanation(
    esi_level: int,
    confidence: float,
    probabilities: Dict[str, float],
    top_attributions: List[LocalAttribution],
    safety_override: bool = False,
    override_reason: Optional[str] = None,
    hemodynamic_profile: Optional[Dict[str, Any]] = None,
    conformal_prediction_set: Optional[List[int]] = None,
    is_borderline: bool = False,
    decision_margin: float = 0.0,
    comorbidity_rules_triggered: Optional[List[str]] = None,
) -> TriagePrediction:
    """
    Construye el objeto TriagePrediction con explicabilidad estructurada y narrativa clínica.
    """
    # Formatear atribuciones de características
    formatted_attrs: List[FeatureAttribution] = []
    drivers_summary: List[str] = []

    for attr in top_attributions:
        fname = attr.get("feature_name", "")
        dname = FEATURE_DISPLAY_NAMES.get(fname, fname.replace("_", " ").capitalize())
        val = attr.get("value", 0.0)
        weight = attr.get("weight", 0.0)
        direction = "increases_risk" if weight > 0 else ("decreases_risk" if weight < 0 else "neutral")

        # Nota clínica descriptiva del factor
        cnote = ""
        if fname == "spo2" and isinstance(val, (int, float)) and val < 92:
            cnote = f"Hipoxemia ({val}%): reduce oxigenación tisular."
        elif fname == "shock_index" and isinstance(val, (int, float)) and val >= 0.9:
            cnote = f"Shock Index elevado ({val:.2f}): alerta de hipoperfusión sistémica."
        elif fname == "systolic_bp" and isinstance(val, (int, float)) and val < 90:
            cnote = f"Hipotensión ({val} mmHg): compromiso de perfusión vital."
        elif fname == "heart_rate" and isinstance(val, (int, float)) and val > 110:
            cnote = f"Taquicardia ({val} bpm): respuesta a dolor, estrés o choque."
        elif fname == "consciousness" and str(val).lower() != "alert":
            cnote = f"Estado mental alterado ({val})."

        formatted_attrs.append(
            FeatureAttribution(
                feature_name=fname,
                display_name=dname,
                value=val,
                weight=round(weight, 3),
                direction=direction,
                clinical_note=cnote or None,
            )
        )
        if cnote:
            drivers_summary.append(cnote)

    # Construir narrativa clínica sintetizada
    label = ESI_LABELS.get(esi_level, f"ESI-{esi_level}")
    color = ESI_COLORS.get(esi_level, "#6B7280")
    action = ESI_RECOMMENDED_ACTIONS.get(esi_level, "Valoración por personal de enfermería.")

    if safety_override:
        rationale = (
            f"REGLA DE SEGURIDAD VITAL ACTIVADA: El paciente ha sido clasificado como {label} "
            f"debido a un protocolo de protección inmediata: {override_reason}. "
            f"Esta asignación prevalece sobre el cálculo estadístico para prevenir sub-triaje de alto riesgo."
        )
    else:
        top_drivers_text = "; ".join(drivers_summary[:3]) if drivers_summary else "signos vitales en rango esperado para este nivel"
        rationale = (
            f"El modelo Explainable Boosting Machine recomienda priorizar como {label} con una confianza del {confidence*100:.1f}%. "
            f"Factores determinantes principales: {top_drivers_text}. "
            f"Consistencia del patrón fisiológico: se sugiere verificar los hallazgos y proceder con el plan asistencial."
        )

    return TriagePrediction(
        esi_level=esi_level,
        esi_label=label,
        esi_color=color,
        confidence=round(confidence, 3),
        probabilities={k: round(v, 4) for k, v in probabilities.items()},
        is_safety_override=safety_override,
        safety_override_reason=override_reason,
        attributions=formatted_attrs,
        clinical_rationale=rationale,
        recommended_action=action,
        conformal_prediction_set=conformal_prediction_set or [esi_level],
        is_borderline=is_borderline,
        decision_margin=decision_margin,
        comorbidity_rules_triggered=comorbidity_rules_triggered or [],
    )
