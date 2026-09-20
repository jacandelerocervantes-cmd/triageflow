"""
Safety Guardrails y Reglas Clínicas Duras para Triaje ESI.
Garantiza que ningún artefacto estadístico provoque un sub-triaje catastrófico de pacientes críticos.
"""
from typing import Optional, Tuple


def evaluate_clinical_safety_guardrails(
    heart_rate: float,
    systolic_bp: float,
    diastolic_bp: float,
    respiratory_rate: float,
    spo2: float,
    temperature_c: float,
    consciousness: str,
    chief_complaint: str,
    shock_index: Optional[float] = None,
    age: Optional[int] = None,
    news2_score: Optional[int] = None,
    rox_index: Optional[float] = None,
    pews_score: Optional[int] = None,
) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    """
    Evalúa si el paciente activa un protocolo de emergencia inmediata (Override Duro).
    Garantiza el principio Fail-Closed conforme a IEC 62304 y EU AI Act.
    Retorna: (override_level, rule_name, clinical_rationale) o (None, None, None).
    """
    cons = consciousness.strip().lower()
    complaint = chief_complaint.strip().lower()
    si = shock_index if shock_index is not None else (heart_rate / systolic_bp if systolic_bp > 0 else 9.9)

    # --- REGLAS DURAS ESI 1 (Inmediato / Resucitación Vital) ---
    # AVPU is safety-critical: verbal/pain response is never treated as normal.
    # Put this before all lexical rules so a phrase cannot downgrade consciousness.
    if cons in ["unresponsive", "not breathing", "pain", "responds to pain", "responds-to-pain", "bewusstlos", "inconsciente"]:
        return (1, "UNRESPONSIVE_COMA", f"Paciente inconsciente / responde solo a dolor ({consciousness}). Vía aérea y soporte vital inmediato requerido.")

    arrest_keywords = ["cardiac arrest", "paro cardíaco", "paro cardiaco", "herzstillstand", "respiratory arrest", "not breathing", "no breathing", "no respira", "asfixia"]
    if any(k in complaint for k in arrest_keywords):
        return (1, "CARDIAC_ARREST", "Paro cardiorrespiratorio presenciado o inminente. Código azul / Schockraum inmediato.")

    # PALS: Bradicardia extrema en lactantes (<80 lpm) o niños (<60 lpm)
    if (age is not None and age < 1 and heart_rate < 80.0) or (age is not None and age <= 8 and heart_rate < 60.0):
        return (1, "CRITICAL_BRADYCARDIA_COLLAPSE", f"Bradicardia crítica preterminal con riesgo inminente de PCR (FC {heart_rate:.0f} lpm, edad {age}a). Resucitación PALS inmediata.")

    # Bradicardia crítica en adultos con compromiso hemodinámico extremo o shock
    if (heart_rate < 30.0) or (heart_rate < 45.0 and systolic_bp < 85.0) or ("bradycardia" in complaint and (heart_rate < 50 or systolic_bp < 80)):
        return (1, "CRITICAL_BRADYCARDIA_COLLAPSE", f"Bradicardia crítica con colapso hemodinámico (FC {heart_rate:.0f} lpm, PAS {systolic_bp:.0f} mmHg). Soporte de resucitación inmediato.")

    # PALS/PEWS crítico: deterioro fisiológico multiorgánico o pre-parada en pediatría
    if pews_score is not None and pews_score >= 7:
        return (1, "CRITICAL_PEWS_COLLAPSE", f"Puntuación PEWS crítica preterminal ({pews_score} >= 7). Alto riesgo de parada cardiopulmonar pediátrica. Resucitación inmediata.")

    airway_keywords = ["stridor", "estridor", "airway compromise", "throat tightness", "anaphylaxis", "anafilaxia", "kehlkopfschwellung"]
    if any(k in complaint for k in airway_keywords):
        return (1, "AIRWAY_COMPROMISE", "Compromiso inminente de vía aérea o anafilaxia grave. Aseguramiento emergente de vía aérea requerido.")

    if ("trauma" in complaint or "bleeding" in complaint or "hemorragia" in complaint) and (systolic_bp < 80 or si > 1.3):
        return (1, "HEMORRHAGIC_SHOCK", "Trauma o sangrado con choque hemorrágico descompensado (PAS < 80 mmHg, Shock Index > 1.3).")

    if spo2 < 82.0:
        return (1, "EXTREME_HYPOXIA", f"Hipoxia crítica extrema (SpO2 {spo2}%). Fallo respiratorio inminente.")

    # --- REGLAS DURAS ESI 2 (Emergente / Alto Riesgo de Deterioro) ---
    # Bradicardia pediátrica o del adulto significativa
    if (age is not None and age <= 12 and heart_rate < 70.0) or (heart_rate < 45.0):
        return (2, "SEVERE_BRADYCARDIA", f"Bradicardia severa de alto riesgo clínico (FC {heart_rate} lpm). Monitorización continua e intervención emergente.")

    # PEWS pediátrico de alto riesgo
    if pews_score is not None and pews_score >= 5:
        return (2, "HIGH_PEWS_SEVERITY", f"Puntuación PEWS de alto riesgo ({pews_score} >= 5). Evaluación pediátrica urgente y monitorización continua.")

    if cons in ["confused", "drowsy", "voice", "altered", "somnoliento", "letárgico", "verwirrt"]:
        return (2, "ALTERED_MENTAL_STATUS", f"Estado de consciencia deprimido o confuso ({consciousness}). Alto riesgo neurológico/metabólico.")

    # Presentation-level red flags are deliberate deterministic rules, independent
    # of model vocabulary/features and normal vital signs.
    high_risk_patterns = {
        "SUBARACHNOID_HEMORRHAGE": ["thunderclap", "worst headache", "sudden severe headache", "cefalea en trueno", "peor dolor de cabeza", "vernichtungskopfschmerz"],
        "OPIOID_OVERDOSE": ["opioid overdose", "opiate overdose", "naloxone", "sobredosis de opioides", "überdosis opioid"],
        "PREECLAMPSIA_ECLAMPSIA": ["preeclampsia", "pre-eclampsia", "eclampsia", "preeclampsia"],
        "PREGNANCY_EMERGENCY": ["pregnant bleeding", "vaginal bleeding pregnant", "ectopic pregnancy", "embarazo con sangrado", "embarazada con sangrado", "schwangere blutung"],
        "SUICIDE_SELF_HARM_RISK": ["suicidal", "suicide", "self harm", "self-harm", "ideación suicida", "ideacion suicida", "autolesión", "selbstmord", "selbstverletzung"],
    }
    for rule, phrases in high_risk_patterns.items():
        if any(phrase in complaint for phrase in phrases):
            return (2, rule, "Bandera roja clínica determinista: requiere evaluación emergente y no puede clasificarse como ESI-4/5.")

    # Escáner multilingüe para ictus / ACV (EN, ES, DE)
    stroke_keywords = [
        "stroke", "fast positive", "ictus", "facial asymmetry", "facial droop",
        "asimetría facial", "asimetria facial", "slurred speech", "hemiparesis",
        "aphasia", "afasia", "schlaganfall", "gesichtslähmung", "halbseitenlähmung", "sprachstörung"
    ]
    if any(k in complaint for k in stroke_keywords):
        return (2, "ACUTE_STROKE_FAST", "Sospecha de evento cerebrovascular agudo (FAST positivo / déficit focal). Ventana de trombolisis prioritaria.")

    # Escáner multilingüe para síndrome coronario agudo / dolor torácico
    chest_pain_keywords = [
        "crushing chest pain", "severe chest pain", "chest pain", "infarto",
        "dolor torácico opresivo", "dolor toracico opresivo", "dolor torácico", "dolor toracico",
        "opresión torácica", "opresion toracica", "brustschmerzen", "herzinfarkt", "stemi", "angina"
    ]
    if any(k in complaint for k in chest_pain_keywords):
        return (2, "ACUTE_CORONARY_SYNDROME", "Dolor torácico sugestivo de síndrome coronario agudo. ECG y troponina inmediatos (< 10 minutos).")

    if "epigastric" in complaint and (si >= 0.9 or systolic_bp <= 95 or heart_rate >= 95):
        return (2, "ATYPICAL_CARDIAC_OR_SHOCK", "Dolor epigástrico con inestabilidad hemodinámica / equivalente anginoso de alto riesgo.")

    if spo2 < 90.0:
        return (2, "CRITICAL_HYPOXIA", f"Hipoxemia significativa (SpO2 {spo2}% < 90%). Oxigenoterapia y evaluación médica emergente requerida.")

    dyspnea_keywords = ["severe dyspnea", "dificultad respiratoria severa", "respiratory distress", "dificultad respiratoria", "atemnot"]
    if any(k in complaint for k in dyspnea_keywords) or respiratory_rate >= 32:
        return (2, "SEVERE_RESPIRATORY_DISTRESS", f"Dificultad respiratoria severa (FR {respiratory_rate} rpm). Riesgo de agotamiento muscular ventilatorio.")

    # Gatillos tempranos por índices fisiológicos compuestos (NEWS2 y ROX)
    if news2_score is not None and news2_score >= 7:
        return (2, "HIGH_NEWS2_SEVERITY", f"Puntuación fisiológica NEWS2 crítica ({news2_score} >= 7). Alto riesgo de deterioro clínico inminente.")

    if rox_index is not None and rox_index < 3.85:
        return (2, "CRITICAL_ROX_FAILURE", f"Índice ROX crítico ({rox_index:.2f} < 3.85). Alto riesgo de fallo de soporte ventilatorio e intubación inminente.")

    if "active gi bleed" in complaint and (heart_rate >= 115 or systolic_bp <= 95):
        return (2, "ACTIVE_GI_BLEED_UNSTABLE", "Hemorragia digestiva activa con inestabilidad hemodinámica incipiente.")

    if si >= 1.0 and systolic_bp <= 95:
        return (2, "IMMINENT_SHOCK", f"Signos fisiológicos de choque inminente (Shock Index {si:.2f}, PAS {systolic_bp} mmHg).")

    return (None, None, None)
