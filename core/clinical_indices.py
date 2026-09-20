"""
Clinical Indices and Composite Risk Scores for Emergency Department Triage.
Includes NEWS2 (Adults), PEWS (Pediatrics), qSOFA, Modified Shock Index (MSI), and dynamic ROX Index.
All variable names and calculations strictly in English.
"""
from typing import Optional, Tuple


def compute_news2(
    respiratory_rate: float,
    spo2: float,
    on_supplemental_oxygen: bool,
    systolic_bp: float,
    heart_rate: float,
    consciousness: str,
    temperature_c: float,
    has_hypercapnic_failure: bool = False,
) -> Tuple[int, str]:
    """
    Computes National Early Warning Score 2 (NEWS2) for adult patients (age >= 16).
    Returns (total_score, clinical_risk_level: LOW | MEDIUM | HIGH).
    Scale 0-20. Total >= 7 triggers immediate emergency clinical review.
    """
    score = 0

    # 1. Respiratory Rate
    if respiratory_rate <= 8:
        score += 3
    elif 9 <= respiratory_rate <= 11:
        score += 1
    elif 12 <= respiratory_rate <= 20:
        score += 0
    elif 21 <= respiratory_rate <= 24:
        score += 2
    else:  # >= 25
        score += 3

    # 2. Oxygen Saturation (Scale 1 standard, Scale 2 hypercapnic)
    if not has_hypercapnic_failure:
        if spo2 <= 91:
            score += 3
        elif 92 <= spo2 <= 93:
            score += 2
        elif 94 <= spo2 <= 95:
            score += 1
        else:  # >= 96
            score += 0
    else:
        # Scale 2 for COPD / hypercapnic respiratory failure (target 88-92%)
        if spo2 <= 83:
            score += 3
        elif 84 <= spo2 <= 85:
            score += 2
        elif 86 <= spo2 <= 87:
            score += 1
        elif 88 <= spo2 <= 92:
            score += 0
        elif 93 <= spo2 <= 94:
            score += 1
        elif 95 <= spo2 <= 96:
            score += 2
        else:  # >= 97 on oxygen
            score += 3 if on_supplemental_oxygen else 0

    # 3. Supplemental Oxygen
    if on_supplemental_oxygen:
        score += 2

    # 4. Systolic Blood Pressure
    if systolic_bp <= 90:
        score += 3
    elif 91 <= systolic_bp <= 100:
        score += 2
    elif 101 <= systolic_bp <= 110:
        score += 1
    elif 111 <= systolic_bp <= 219:
        score += 0
    else:  # >= 220
        score += 3

    # 5. Heart Rate
    if heart_rate <= 40:
        score += 3
    elif 41 <= heart_rate <= 50:
        score += 1
    elif 51 <= heart_rate <= 90:
        score += 0
    elif 91 <= heart_rate <= 110:
        score += 1
    elif 111 <= heart_rate <= 130:
        score += 2
    else:  # >= 131
        score += 3

    # 6. Level of Consciousness (AVPU)
    cons = consciousness.strip().lower()
    if cons != "alert":
        score += 3

    # 7. Temperature
    if temperature_c <= 35.0:
        score += 3
    elif 35.1 <= temperature_c <= 36.0:
        score += 1
    elif 36.1 <= temperature_c <= 38.0:
        score += 0
    elif 38.1 <= temperature_c <= 39.0:
        score += 1
    else:  # >= 39.1
        score += 2

    # Risk category: escalate to MEDIUM if any single parameter scores a "red" 3,
    # per Royal College of Physicians NEWS2 single-parameter trigger rule.
    spo2_red = (spo2 <= 83) if has_hypercapnic_failure else (spo2 <= 91)
    has_red_parameter = (
        respiratory_rate <= 8 or respiratory_rate >= 25
        or spo2_red
        or systolic_bp <= 90 or systolic_bp >= 220
        or heart_rate <= 40 or heart_rate >= 131
        or cons != "alert"
    )
    if score >= 7:
        risk_level = "HIGH"
    elif score >= 5 or has_red_parameter:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return score, risk_level


def compute_pews(
    age_years: float,
    heart_rate: float,
    respiratory_rate: float,
    capillary_refill_seconds: float,
    work_of_breathing: str,
    behavior: str,
) -> Tuple[int, str]:
    """
    Computes Pediatric Early Warning Score (PEWS) based on Monaghan / PALS standards.
    For patients aged < 16 years.
    Returns (total_score, clinical_risk_level: LOW | MEDIUM | HIGH).
    """
    score = 0
    behavior_clean = behavior.strip().lower()
    breathing_clean = work_of_breathing.strip().lower()

    # 1. Behavior score (0-3)
    if "playing" in behavior_clean or "normal" in behavior_clean or "alert" in behavior_clean:
        score += 0
    elif "sleeping" in behavior_clean or "consolable" in behavior_clean or "mild irritability" in behavior_clean:
        score += 1
    elif "inconsolable" in behavior_clean or "irritable" in behavior_clean:
        score += 2
    elif "lethargic" in behavior_clean or "unresponsive" in behavior_clean or "reduced pain response" in behavior_clean:
        score += 3

    # 2. Cardiovascular score (0-3)
    # Age-stratified tachycardia and bradycardia (PALS guidelines)
    hr_cutoff_high = 160 if age_years < 1 else (140 if age_years < 5 else (120 if age_years < 12 else 100))
    hr_cutoff_low = 80 if age_years < 1 else (70 if age_years < 5 else (60 if age_years < 12 else 50))
    if heart_rate < hr_cutoff_low:
        # Severe pediatric bradycardia is a critical pre-arrest danger sign under PALS
        score += 3
    elif capillary_refill_seconds <= 2 and heart_rate <= hr_cutoff_high:
        score += 0
    elif capillary_refill_seconds == 3 or (hr_cutoff_high < heart_rate <= hr_cutoff_high + 20):
        score += 1
    elif capillary_refill_seconds == 4 or (hr_cutoff_high + 20 < heart_rate <= hr_cutoff_high + 40):
        score += 2
    else:  # capillary refill >= 5s or severe tachycardia
        score += 3

    # 3. Respiratory score (0-3)
    if "normal" in breathing_clean or "none" in breathing_clean:
        score += 0
    elif "mild retractions" in breathing_clean or "subcostal" in breathing_clean:
        score += 1
    elif "moderate retractions" in breathing_clean or "intercostal" in breathing_clean or "nasal flaring" in breathing_clean:
        score += 2
    elif "severe retractions" in breathing_clean or "grunting" in breathing_clean or "stridor" in breathing_clean:
        score += 3

    if score >= 5:
        risk_level = "HIGH"
    elif score >= 3:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return score, risk_level


def compute_modified_shock_index(heart_rate: float, systolic_bp: float, diastolic_bp: float) -> float:
    """
    Modified Shock Index (MSI) = Heart Rate / Mean Arterial Pressure (MAP).
    Reference: Liu et al. (2012). Normal range: 0.7 - 1.3.
    Values > 1.3 are significantly associated with increased risk of intensive care admission.
    """
    map_value = (2.0 * diastolic_bp + systolic_bp) / 3.0
    if map_value <= 0:
        return 9.99
    return round(heart_rate / map_value, 3)


def compute_age_shock_index(age_years: float, heart_rate: float, systolic_bp: float) -> float:
    """
    Age-Shock Index (Age-SI) = Age * (HR / SBP).
    Threshold > 50 indicates significantly diminished physiological reserve in geriatric trauma/sepsis.
    """
    if systolic_bp <= 0:
        return 999.0
    si = heart_rate / systolic_bp
    return round(age_years * si, 2)


def compute_rox_index(
    spo2: float,
    fio2_fraction: float,
    respiratory_rate: float,
    hours_on_therapy: Optional[float] = None
) -> Tuple[float, str]:
    """
    ROX Index = (SpO2 / FiO2) / Respiratory Rate.
    Reference: Roca et al. (2016, 2019).
    FiO2 fraction: ambient air is 0.21, oxygen therapy ranges 0.24 - 1.0.
    Dynamically calibrated:
    - At ED triage intake (t=0h baseline): ROX < 3.85 warns of impending acute respiratory failure.
    - At 2h: < 2.85 is high risk of failure.
    - At 6h: < 3.47 is high risk of failure.
    - At 12h: < 3.85 is threshold for intubation / ICU transfer.
    """
    if fio2_fraction <= 0:
        fio2_fraction = 0.21
    if respiratory_rate <= 0:
        return 99.9, "INVALID"

    rox_value = round((spo2 / fio2_fraction) / respiratory_rate, 2)

    # Time-dependent thresholding
    if hours_on_therapy is not None and hours_on_therapy >= 12:
        threshold = 3.85
    elif hours_on_therapy is not None and hours_on_therapy >= 6:
        threshold = 3.47
    elif hours_on_therapy is not None and hours_on_therapy >= 2:
        threshold = 2.85
    else:
        threshold = 3.85  # Baseline ED admission threshold

    status = "RESPIRATORY_FAILURE_RISK" if rox_value < threshold else "ACCEPTABLE_VENTILATION"
    return rox_value, status


def compute_qsofa(respiratory_rate: float, systolic_bp: float, consciousness: str) -> Tuple[int, bool]:
    """
    quick Sequential Organ Failure Assessment (qSOFA) for sepsis screening.
    Reference: Singer et al. (JAMA 2016).
    1. RR >= 22 breaths/min (+1)
    2. SBP <= 100 mmHg (+1)
    3. Altered mentation (GCS < 15 or non-Alert) (+1)
    Total >= 2 indicates high risk of poor outcome / in-hospital mortality.
    """
    score = 0
    if respiratory_rate >= 22:
        score += 1
    if systolic_bp <= 100:
        score += 1
    if consciousness.strip().lower() != "alert":
        score += 1
    return score, score >= 2


def compute_flacc_score(
    face: int,
    legs: int,
    activity: int,
    cry: int,
    consolability: int,
) -> Tuple[int, str]:
    """
    Computes the FLACC (Face, Legs, Activity, Cry, Consolability) behavioral pain score.
    Observational assessment standard for children < 3 years old, non-verbal pediatric
    patients, or patients with impaired consciousness unable to self-report pain.

    Parameters:
        face (int): 0 (No particular expression/smile), 1 (Occasional grimace/frown, withdrawn), 2 (Frequent/constant frown, clenched jaw)
        legs (int): 0 (Normal position/relaxed), 1 (Uneasy, restless, tense), 2 (Kicking or legs drawn up)
        activity (int): 0 (Lying quietly, normal position), 1 (Squirming, shifting, tense), 2 (Arched, rigid, or jerking)
        cry (int): 0 (No cry), 1 (Moans or whimpers, occasional complaint), 2 (Crying steadily, screams/sobs)
        consolability (int): 0 (Content, relaxed), 1 (Reassured by touching/hugging/talking), 2 (Difficult to console/comfort)

    Returns:
        Tuple[int, str]: (total_flacc_score: 0-10, severity_category: RELAXED | MILD | MODERATE | SEVERE)

    Clinical References:
        - Merkel, S. I., Voepel-Lewis, T., Shayevitz, J. R., & Malviya, S. (1997). The FLACC: A behavioral scale
          for scoring postoperative pain in young children. Pediatric Nursing, 23(3), 293-297.
        - American Academy of Pediatrics (AAP) & American Pain Society (APS) Guidelines on Pediatric Pain Assessment.
    """
    components = [face, legs, activity, cry, consolability]
    for val in components:
        if not isinstance(val, (int, float)) or int(val) not in (0, 1, 2):
            raise ValueError(f"FLACC component scores must be integers between 0 and 2. Received: {val}")

    total = int(sum(int(v) for v in components))
    if total == 0:
        category = "RELAXED"
    elif 1 <= total <= 3:
        category = "MILD"
    elif 4 <= total <= 6:
        category = "MODERATE"
    else:  # 7 - 10
        category = "SEVERE"

    return total, category


