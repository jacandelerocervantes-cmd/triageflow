"""
core/esi_resources.py
Domain module implementing Decision Points C and D of the Emergency Severity Index (ESI v4).
Strictly follows Emergency Nurses Association (ENA) and AHRQ clinical standards.
Glass-box, deterministic, and fully auditable.
"""
from typing import List, Optional, Tuple

from pydantic import BaseModel, Field


class EsiResourceAssessment(BaseModel):
    predicted_resource_count: int = Field(ge=0, le=5, description="Count of distinct ESI resource types")
    predicted_resources: List[str] = Field(default_factory=list, description="Labels of expected clinical resources")
    decision_point_c_level: int = Field(ge=3, le=5, description="Level derived strictly from resource count (3, 4, or 5)")
    danger_zone_evaluated: bool = Field(default=False)
    danger_zone_triggered: bool = Field(default=False)
    danger_zone_reasons: List[str] = Field(default_factory=list)
    danger_zone_escalation: bool = Field(default=False, description="True if escalated from ESI-3 to ESI-2 via Point D")
    final_esi_level: int = Field(ge=1, le=5)


def evaluate_decision_point_c(
    chief_complaint: str,
    age: int,
    pain_score: float = 0.0,
    comorbidities: Optional[List[str]] = None,
) -> Tuple[int, List[str]]:
    """
    ESI Decision Point C: Resource estimation for patients without immediate life threat (not ESI 1 or 2).
    Categories that count as resources (ENA/AHRQ):
    1. Labs (blood, urine culture)
    2. ECG / Monitored diagnostics
    3. Diagnostic imaging (X-Ray, CT, Ultrasound)
    4. IV fluids (hydration) or IV/IM medications
    5. Complex procedures (catheter, complex suture, procedural sedation)
    6. Specialty consultation

    What does NOT count (routine triage care):
    - Saline lock without fluids
    - Oral medications / tetanus shot
    - Simple wound dressing or sling
    - Urine dipstick or fingerstick glucose
    """
    complaint_clean = chief_complaint.lower().strip()
    comorbs = [c.lower() for c in (comorbidities or [])]
    resources: List[str] = []

    # 1. Imaging Indicators
    imaging_keywords = [
        "fracture", "fall", "trauma", "ankle", "wrist", "knee", "bone",
        "deformity", "contusion", "sprain", "x-ray", "radiografía", "head injury",
        "abdominal pain", "dolor abdominal", "bauchschmerzen", "renal colic",
        "kidney stone", "chest pain", "torácico", "disnea", "shortness of breath"
    ]
    if any(k in complaint_clean for k in imaging_keywords):
        resources.append("Diagnostic Imaging (X-Ray / CT / Ultrasound)")

    # 2. Laboratory Indicators (Blood / Biomarkers)
    lab_keywords = [
        "chest pain", "torácico", "brustschmerzen", "abdominal pain", "dolor abdominal",
        "fever", "fiebre", "fiebril", "infection", "infección", "sepsis", "malaise",
        "dizziness", "vomiting", "diarrhea", "jaundice", "dysuria", "hematuria",
        "syncope", "síncope", "dyspnea", "disnea"
    ]
    if any(k in complaint_clean for k in lab_keywords) or len(comorbs) >= 2 or pain_score >= 7.0:
        resources.append("Laboratory Tests (Blood work, Troponin, CBC, Chem)")

    # 3. IV Fluids / IV Medications
    iv_keywords = [
        "dehydration", "vomiting", "diarrhea", "pain", "dolor", "colic",
        "intoxication", "severe headache", "migraine", "burn", "infección"
    ]
    if any(k in complaint_clean for k in iv_keywords) and (pain_score >= 6.0 or "vomiting" in complaint_clean or "sepsis" in complaint_clean):
        resources.append("IV Hydration / Parenteral Medications")

    # 4. Complex Specialty Procedures
    procedure_keywords = [
        "laceration", "cut", "wound", "bleed", "bleeding", "abscess", "foreign body",
        "herida", "corte", "sutura", "drenaje", "retención urinaria", "urinary retention"
    ]
    if any(k in complaint_clean for k in procedure_keywords):
        resources.append("Complex Procedural Intervention (Suturing / Catheterization / Drainage)")

    # 5. Specialty Consultations
    consult_keywords = [
        "psychiatric", "suicidal", "depression", "hallucination", "neurological",
        "acute abdomen", "surgical", "orthopedic displacement", "eye injury", "ocular"
    ]
    if any(k in complaint_clean for k in consult_keywords):
        resources.append("Emergent Specialty Consultation")

    # Deduplicate resource list
    unique_resources = list(dict.fromkeys(resources))
    count = min(len(unique_resources), 5)
    return count, unique_resources


def evaluate_decision_point_d(
    age: int,
    heart_rate: float,
    respiratory_rate: float,
    spo2: float,
) -> Tuple[bool, List[str]]:
    """
    ESI Decision Point D: Vital Signs Danger Zone.
    Evaluated for candidates arriving at ESI 3 (>= 2 resources).
    If vital signs exceed age-specific danger thresholds, clinicians must consider
    escalating the patient from ESI 3 to ESI 2.
    """
    danger_reasons: List[str] = []

    # Age-stratified danger thresholds according to ENA ESI v4 guidelines
    if age < 1:  # Infant (< 1 year)
        if heart_rate > 160:
            danger_reasons.append(f"Infant tachycardia (HR {heart_rate:.0f} > 160 bpm)")
        if respiratory_rate > 50:
            danger_reasons.append(f"Infant tachypnea (RR {respiratory_rate:.0f} > 50 bpm)")
    elif age < 3:  # 1 to 3 years
        if heart_rate > 150:
            danger_reasons.append(f"Toddler tachycardia (HR {heart_rate:.0f} > 150 bpm)")
        if respiratory_rate > 40:
            danger_reasons.append(f"Toddler tachypnea (RR {respiratory_rate:.0f} > 40 bpm)")
    elif age < 8:  # 3 to 8 years
        if heart_rate > 140:
            danger_reasons.append(f"Child tachycardia (HR {heart_rate:.0f} > 140 bpm)")
        if respiratory_rate > 30:
            danger_reasons.append(f"Child tachypnea (RR {respiratory_rate:.0f} > 30 bpm)")
    else:  # Older children & Adults (> 8 years)
        if heart_rate > 100:
            danger_reasons.append(f"Adult tachycardia (HR {heart_rate:.0f} > 100 bpm)")
        if respiratory_rate > 20:
            danger_reasons.append(f"Adult tachypnea (RR {respiratory_rate:.0f} > 20 bpm)")

    # Universal oxygen saturation danger zone
    if spo2 < 92.0:
        danger_reasons.append(f"Suboptimal oxygen saturation (SpO2 {spo2:.0f}% < 92%)")

    is_danger = len(danger_reasons) > 0
    return is_danger, danger_reasons


def resolve_esi_tree(
    ebm_predicted_level: int,
    chief_complaint: str,
    age: int,
    heart_rate: float,
    respiratory_rate: float,
    spo2: float,
    pain_score: float = 0.0,
    comorbidities: Optional[List[str]] = None,
    guardrail_override_level: Optional[int] = None,
) -> EsiResourceAssessment:
    """
    Unified evaluation of the full 4-step ESI hierarchy:
    - Step A & B: Handled upstream by guardrail_override_level (ESI 1 & ESI 2).
    - Step C: Evaluates expected resources -> ESI 3 (>=2), ESI 4 (1), ESI 5 (0).
    - Step D: Danger zone evaluation for candidates at ESI 3.
    """
    resource_count, resource_list = evaluate_decision_point_c(
        chief_complaint=chief_complaint,
        age=age,
        pain_score=pain_score,
        comorbidities=comorbidities,
    )

    # Map resource count to baseline level
    if resource_count >= 2:
        point_c_level = 3
    elif resource_count == 1:
        point_c_level = 4
    else:
        point_c_level = 5

    danger_evaluated = False
    danger_triggered = False
    danger_reasons: List[str] = []
    danger_escalated = False

    # Decision Point D applies if the baseline is Level 3
    if point_c_level == 3 or ebm_predicted_level == 3:
        danger_evaluated = True
        danger_triggered, danger_reasons = evaluate_decision_point_d(
            age=age,
            heart_rate=heart_rate,
            respiratory_rate=respiratory_rate,
            spo2=spo2,
        )
        if danger_triggered:
            danger_escalated = True

    # Consolidate final level
    if guardrail_override_level is not None and guardrail_override_level in [1, 2]:
        final_level = guardrail_override_level
    elif danger_escalated:
        final_level = 2
    else:
        # Fuse EBM prediction with resource bounds:
        # ESI 3 requires >=2 resources, ESI 4 requires 1, ESI 5 requires 0
        final_level = min(ebm_predicted_level, point_c_level)

    return EsiResourceAssessment(
        predicted_resource_count=resource_count,
        predicted_resources=resource_list,
        decision_point_c_level=point_c_level,
        danger_zone_evaluated=danger_evaluated,
        danger_zone_triggered=danger_triggered,
        danger_zone_reasons=danger_reasons,
        danger_zone_escalation=danger_escalated,
        final_esi_level=final_level,
    )

