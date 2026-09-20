"""
Módulo de Biomarcadores Hemodinámicos y Fisiológicos Derivados.
Inspirado en la modelación cardiovascular de HSELITH-HUMAN DIGITAL TWIN.
Calcula métricas de perfusión tisular y estratificación de shock inmediato en urgencias.
"""
from typing import Any, Dict


def compute_shock_index(heart_rate: float, systolic_bp: float) -> float:
    """
    Shock Index (SI) = HR / SBP.
    Valores normales: 0.5 - 0.7.
    SI > 0.9: Alerta clínica alta de choque hipovolémico, séptico o cardiogénico compensado.
    """
    if systolic_bp <= 0:
        return 9.99
    return round(heart_rate / systolic_bp, 3)


def compute_mean_arterial_pressure(systolic_bp: float, diastolic_bp: float) -> float:
    """
    Presión Arterial Media (MAP) = (2 * DBP + SBP) / 3.
    Normal: 70 - 105 mmHg.
    MAP < 65 mmHg: Umbral crítico de hipoperfusión tisular sistémica.
    """
    return round((2.0 * diastolic_bp + systolic_bp) / 3.0, 2)


def compute_pulse_pressure(systolic_bp: float, diastolic_bp: float) -> float:
    """
    Presión de Pulso (PP) = SBP - DBP.
    PP < 30 mmHg: Presión estrecha (taponamiento, hipovolemia severa, bajo gasto).
    PP > 60 mmHg: Rigidez aórtica o sepsis hiperdinámica.
    """
    return round(systolic_bp - diastolic_bp, 2)


def compute_quick_sofa(respiratory_rate: float, systolic_bp: float, consciousness: str) -> int:
    """
    quick SOFA (qSOFA) para detección temprana de riesgo de sepsis en urgencias:
    - Frecuencia respiratoria >= 22 rpm (+1)
    - Presión sistólica <= 100 mmHg (+1)
    - Estado de consciencia alterado (no 'Alert') (+1)
    Puntaje >= 2: Alto riesgo de deterioro hospitalario y sepsis grave.
    """
    score = 0
    if respiratory_rate >= 22:
        score += 1
    if systolic_bp <= 100:
        score += 1
    if consciousness.strip().lower() != "alert":
        score += 1
    return score


def extract_hemodynamic_profile(
    heart_rate: float,
    systolic_bp: float,
    diastolic_bp: float,
    respiratory_rate: float,
    spo2: float,
    consciousness: str
) -> Dict[str, Any]:
    """
    Calcula el perfil hemodinámico y banderas de riesgo fisiológico para el paciente.
    """
    si = compute_shock_index(heart_rate, systolic_bp)
    map_val = compute_mean_arterial_pressure(systolic_bp, diastolic_bp)
    pp = compute_pulse_pressure(systolic_bp, diastolic_bp)
    qsofa = compute_quick_sofa(respiratory_rate, systolic_bp, consciousness)

    critical_hypoperfusion = map_val < 65.0
    high_shock_risk = si >= 0.9
    hypoxia_flag = spo2 < 90.0

    return {
        "shock_index": si,
        "mean_arterial_pressure": map_val,
        "pulse_pressure": pp,
        "qsofa_score": qsofa,
        "flags": {
            "critical_hypoperfusion": critical_hypoperfusion,
            "high_shock_risk": high_shock_risk,
            "hypoxia_flag": hypoxia_flag,
        }
    }
