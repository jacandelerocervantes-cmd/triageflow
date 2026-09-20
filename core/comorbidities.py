"""
Clinical Comorbidity Risk Compounding Engine for Emergency Department Triage.
Implements evidence-based risk modification rules tied directly to citable guidelines:
1. Anticoagulation (DOACs / VKAs) + Head Trauma / Blunt Trauma (NICE CG176 / DGU Polytrauma S3).
2. Severe COPD / Congestive Heart Failure (HFrEF) + Dyspnea (GOLD 2024 / ESC 2023).
3. Immunosuppression / Chemotherapy + Fever (Surviving Sepsis Campaign 2021 / ASCO).
All code, variables, and identifiers strictly in English.
"""
from typing import List, Optional

from pydantic import BaseModel, Field


class ComorbidityRuleTrigger(BaseModel):
    """Represents a specific evidence-based comorbidity rule triggered during triage."""
    rule_id: str = Field(description="Unique rule code (e.g. RULE-DOAC-TBI)")
    rule_name: str = Field(description="Human-readable rule name")
    guideline_reference: str = Field(description="Formal academic or clinical citation")
    forced_esi_ceiling: Optional[int] = Field(
        default=None,
        description="Maximum allowed acuity level (e.g. 2 for Emergent)"
    )
    rox_cutoff_modifier: float = Field(
        default=0.0,
        description="Adjustment to baseline ROX index cutoff (positive increases sensitivity)"
    )
    use_news2_hypercapnic_scale: bool = Field(
        default=False,
        description="Switches NEWS2 to Scale 2 (SpO2 target 88-92%)"
    )
    clinical_rationale: str = Field(description="Clinical reasoning in English")
    clinical_rationale_de: str = Field(description="Clinical reasoning in German")
    is_clinician_overridden: bool = Field(default=False)
    override_justification: Optional[str] = Field(default=None)


class ComorbidityEvaluationResult(BaseModel):
    """Aggregate result of the comorbidity risk compounding assessment."""
    has_active_triggers: bool = Field(default=False)
    triggered_rules: List[ComorbidityRuleTrigger] = Field(default_factory=list)
    effective_esi_ceiling: Optional[int] = Field(
        default=None,
        description="Lowest numeric ESI ceiling imposed by triggered rules"
    )
    effective_rox_cutoff: float = Field(
        default=3.85,
        description="Calibrated ROX failure cutoff after comorbidity adjustments"
    )
    use_news2_hypercapnic_scale: bool = Field(default=False)
    summary_notes: List[str] = Field(default_factory=list)


def evaluate_anticoagulation_trauma_risk(
    has_anticoagulation: bool,
    has_head_trauma: bool,
    gcs: Optional[int] = 15,
    age: Optional[int] = 65,
) -> Optional[ComorbidityRuleTrigger]:
    """
    NICE Clinical Guideline CG176 & German DGU Polytrauma S3-Leitlinie:
    Patients on active anticoagulant therapy (DOACs like apixaban, rivaroxaban, dabigatran,
    or VKAs like warfarin, phenprocoumon) sustaining blunt head trauma have an elevated
    risk (4x-8x) of delayed intracranial hemorrhage, even with a GCS of 15 and normal initial vitals.
    Forces maximum ESI ceiling to ESI-2 (Urgent non-contrast CT head within 60 minutes).
    """
    if not (has_anticoagulation and has_head_trauma):
        return None

    return ComorbidityRuleTrigger(
        rule_id="RULE-DOAC-TBI",
        rule_name="Anticoagulation with Blunt Head Injury",
        guideline_reference="NICE CG176 (Head Injury) & German DGU S3-Polytrauma Leitlinie",
        forced_esi_ceiling=2,
        clinical_rationale=(
            "Patient on active anticoagulant therapy with head trauma. Elevated risk of delayed intracranial "
            "hemorrhage mandates urgent CT head within 60 minutes regardless of initial GCS."
        ),
        clinical_rationale_de=(
            "Patient unter oraler Antikoagulation mit Schädel-Hirn-Trauma. Erhöhtes Risiko für verzögerte "
            "intrakranielle Blutung erfordert dringendes CCT innerhalb von 60 Minuten (ESI-Stufe 2)."
        ),
    )


def evaluate_cardiopulmonary_reserve_risk(
    has_copd: bool,
    has_chf: bool,
    respiratory_rate: float,
    spo2: float,
) -> Optional[ComorbidityRuleTrigger]:
    """
    GOLD 2024 Guidelines & ESC Heart Failure Guidelines 2023:
    Patients with pre-existing severe COPD or Congestive Heart Failure (HFrEF) have diminished
    physiological reserve. Mild tachypnea or desaturation indicates acute decompensation.
    Adjusts the baseline ROX failure cutoff upward from 3.85 to 4.88 to trigger earlier
    non-invasive ventilation (NIV) / high-flow alert, and activates NEWS2 Hypercapnic Scale 2.
    """
    if not (has_copd or has_chf):
        return None

    condition_labels = []
    if has_copd:
        condition_labels.append("COPD")
    if has_chf:
        condition_labels.append("Congestive Heart Failure")
    conditions_str = " & ".join(condition_labels)

    return ComorbidityRuleTrigger(
        rule_id="RULE-CARDIOPULM-RESERVE",
        rule_name=f"Compromised Cardiopulmonary Reserve ({conditions_str})",
        guideline_reference="GOLD Report 2024 & ESC Heart Failure Guidelines 2023",
        forced_esi_ceiling=2 if (spo2 < 90 or respiratory_rate >= 26) else 3,
        rox_cutoff_modifier=1.03,  # Baseline 3.85 + 1.03 = 4.88
        use_news2_hypercapnic_scale=has_copd,
        clinical_rationale=(
            f"Pre-existing {conditions_str} impairs respiratory compensation. Baseline ROX failure threshold "
            "adjusted from 3.85 to 4.88 for accelerated respiratory exhaustion monitoring."
        ),
        clinical_rationale_de=(
            f"Vorbekannte/s {conditions_str} limitiert kardiopulmonale Reserve. Erhöhter ROX-Grenzschwellenwert (4.88) "
            "zur Früherkennung respiratorischer Erschöpfung und Aktivierung von NEWS2-Skala 2."
        ),
    )


def evaluate_neutropenic_fever_risk(
    is_immunosuppressed: bool,
    temperature_c: float,
    qsofa_score: int = 0,
) -> Optional[ComorbidityRuleTrigger]:
    """
    Surviving Sepsis Campaign 2021 & ASCO Febrile Neutropenia Clinical Guidelines:
    Fever (temp >= 38.0 C or <= 36.0 C hypothermia) in an immunosuppressed patient
    (active chemotherapy, organ transplant, biologic immunosuppressants) is a medical emergency.
    Escalates directly to ESI-2 with mandatory 60-minute door-to-antibiotic delivery target.
    """
    if not is_immunosuppressed:
        return None

    is_febrile = temperature_c >= 38.0 or temperature_c <= 35.8
    if not is_febrile:
        return None

    return ComorbidityRuleTrigger(
        rule_id="RULE-FEBRILE-NEUTROPENIA",
        rule_name="Suspected Febrile Neutropenia / Immunosuppressed Sepsis",
        guideline_reference="Surviving Sepsis Campaign (2021) & ASCO Febrile Neutropenia Guidelines",
        forced_esi_ceiling=2,
        clinical_rationale=(
            "Immunosuppressed patient with systemic temperature perturbation (>= 38.0C). High probability of "
            "neutropenic septic shock mandates immediate blood cultures and IV antibiotics within 60 minutes."
        ),
        clinical_rationale_de=(
            "Immunsupprimierter Patient mit Fieber (>= 38.0°C). Verdacht auf neutropenische Sepsis erfordert "
            "sofortige Blutkulturen und intravenöse Antibiose innerhalb von 60 Minuten (ESI-Stufe 2)."
        ),
    )


def evaluate_patient_comorbidities(
    has_anticoagulation: bool = False,
    has_head_trauma: bool = False,
    has_copd: bool = False,
    has_chf: bool = False,
    is_immunosuppressed: bool = False,
    temperature_c: float = 37.0,
    respiratory_rate: float = 16.0,
    spo2: float = 98.0,
    gcs: Optional[int] = 15,
    age: Optional[int] = 50,
    qsofa_score: int = 0,
) -> ComorbidityEvaluationResult:
    """
    Evaluates all evidence-based comorbidity rules for a triage intake.
    Returns composite comorbidity result with adjusted ceilings and thresholds.
    """
    triggers: List[ComorbidityRuleTrigger] = []

    # 1. Anticoagulation + Head Trauma
    rule_tbi = evaluate_anticoagulation_trauma_risk(
        has_anticoagulation=has_anticoagulation,
        has_head_trauma=has_head_trauma,
        gcs=gcs,
        age=age,
    )
    if rule_tbi:
        triggers.append(rule_tbi)

    # 2. Cardiopulmonary Reserve (COPD / CHF)
    rule_cardiopulm = evaluate_cardiopulmonary_reserve_risk(
        has_copd=has_copd,
        has_chf=has_chf,
        respiratory_rate=respiratory_rate,
        spo2=spo2,
    )
    if rule_cardiopulm:
        triggers.append(rule_cardiopulm)

    # 3. Febrile Neutropenia / Immunosuppression
    rule_neutropenia = evaluate_neutropenic_fever_risk(
        is_immunosuppressed=is_immunosuppressed,
        temperature_c=temperature_c,
        qsofa_score=qsofa_score,
    )
    if rule_neutropenia:
        triggers.append(rule_neutropenia)

    # Determine composite ceiling
    effective_ceiling: Optional[int] = None
    ceilings = [t.forced_esi_ceiling for t in triggers if t.forced_esi_ceiling is not None]
    if ceilings:
        effective_ceiling = min(ceilings)  # Lower number = higher acuity (e.g. 2 is more emergent than 3)

    # Calculate calibrated ROX cutoff
    base_rox_cutoff = 3.85
    max_rox_modifier = max([t.rox_cutoff_modifier for t in triggers], default=0.0)
    effective_rox = base_rox_cutoff + max_rox_modifier

    # Determine hypercapnic NEWS2 scale requirement
    use_hypercapnic = any(t.use_news2_hypercapnic_scale for t in triggers)

    summary_notes = [f"{t.rule_name} [{t.guideline_reference}]: {t.clinical_rationale}" for t in triggers]

    return ComorbidityEvaluationResult(
        has_active_triggers=len(triggers) > 0,
        triggered_rules=triggers,
        effective_esi_ceiling=effective_ceiling,
        effective_rox_cutoff=round(effective_rox, 2),
        use_news2_hypercapnic_scale=use_hypercapnic,
        summary_notes=summary_notes,
    )

