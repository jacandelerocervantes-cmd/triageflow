"""
Pydantic v2 Request and Response Schemas for Triage API.
Complies with HL7 FHIR Release 5 and strict English variable naming.
"""
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

from core.clinical_indices import compute_flacc_score


class EmergencyContact(BaseModel):
    name: str = Field(description="Full name of emergency / family contact")
    relationship: str = Field(description="Relationship to patient: parent | spouse | child | sibling | legal_guardian | relative | other")
    phone: str = Field(description="Emergency contact phone number")
    notified_at: Optional[str] = Field(default=None, description="ISO-8601 UTC timestamp of notification dispatch")


class TriageAssessmentRequest(BaseModel):
    patient_id: Optional[str] = Field(default_factory=lambda: f"PAT-{uuid.uuid4().hex[:6].upper()}")
    family_name: Optional[str] = Field(default="Patient")
    given_name: Optional[str] = Field(default="Anonymous")
    age: int = Field(ge=0, le=130, description="Patient age in years")
    gender: str = Field(default="female", description="male | female | other | unknown")
    chief_complaint: str = Field(description="Primary reported symptom or complaint")
    heart_rate: float = Field(ge=20, le=260, description="Heart rate in beats per minute")
    systolic_bp: float = Field(ge=40, le=300, description="Systolic blood pressure in mmHg")
    diastolic_bp: float = Field(ge=20, le=200, description="Diastolic blood pressure in mmHg")
    respiratory_rate: float = Field(ge=4, le=70, description="Respiratory rate in breaths per minute")
    spo2: float = Field(ge=40, le=100, description="Oxygen saturation in percentage")
    temperature_c: float = Field(ge=30.0, le=45.0, description="Body temperature in Celsius")
    pain_score: float = Field(default=0, ge=0, le=10, description="Numeric pain score (0-10)")
    pain_assessment_method: Literal[
        "self_report", "flacc", "wong_baker_faces", "proxy_caregiver_report"
    ] = Field(
        default="self_report",
        description="Pain assessment method: self_report | flacc | wong_baker_faces | proxy_caregiver_report",
    )
    # FLACC behavioral assessment components (0-2 each, total 0-10)
    flacc_face: Optional[int] = Field(default=None, ge=0, le=2, description="FLACC Face score (0-2)")
    flacc_legs: Optional[int] = Field(default=None, ge=0, le=2, description="FLACC Legs score (0-2)")
    flacc_activity: Optional[int] = Field(default=None, ge=0, le=2, description="FLACC Activity score (0-2)")
    flacc_cry: Optional[int] = Field(default=None, ge=0, le=2, description="FLACC Cry score (0-2)")
    flacc_consolability: Optional[int] = Field(default=None, ge=0, le=2, description="FLACC Consolability score (0-2)")
    consciousness: str = Field(default="Alert", description="Alert | Confused | Drowsy | Responds to pain | Unresponsive")
    arrival_hour: Optional[int] = Field(default=None, ge=0, le=23)
    language: str = Field(default="en", description="Clinical rationale language: en | de | es")
    use_featherless: bool = Field(default=False, description="Enable Featherless.ai serverless LLM rationale translation")

    # Family / Legal Guardian Emergency Contact (Phase 1 Clinical Data)
    emergency_contact: Optional[EmergencyContact] = Field(default=None, description="Optional family emergency contact")

    # Comorbidities & Pre-hospital flags (Phase 1)
    has_anticoagulation: bool = Field(default=False, description="Active DOAC / VKA anticoagulant therapy")
    has_head_trauma: bool = Field(default=False, description="Blunt head trauma or injury mechanism")
    has_copd: bool = Field(default=False, description="Pre-existing severe COPD")
    has_chf: bool = Field(default=False, description="Pre-existing Congestive Heart Failure / HFrEF")
    is_immunosuppressed: bool = Field(default=False, description="Immunosuppressed, chemotherapy, or transplant")
    is_pregnant: bool = Field(default=False, description="Known or possible pregnancy")
    has_suicidal_ideation: bool = Field(default=False, description="Active suicidal ideation or self-harm risk")
    declared_allergies: list[str] = Field(default_factory=list, description="Declared medication or treatment allergies")
    suggested_treatments: list[str] = Field(default_factory=list, description="Treatments proposed before clinician verification")
    gcs: Optional[int] = Field(default=15, ge=3, le=15, description="Glasgow Coma Scale")
    source: Optional[str] = Field(default="walk-in", description="Intake source: walk-in | ambulance | transfer")

    @model_validator(mode="after")
    def validate_and_compute_flacc(self):
        flacc_items = [self.flacc_face, self.flacc_legs, self.flacc_activity, self.flacc_cry, self.flacc_consolability]
        has_flacc = any(x is not None for x in flacc_items)
        all_flacc = all(x is not None for x in flacc_items)

        if all_flacc:
            score, _ = compute_flacc_score(
                face=self.flacc_face,
                legs=self.flacc_legs,
                activity=self.flacc_activity,
                cry=self.flacc_cry,
                consolability=self.flacc_consolability,
            )
            self.pain_score = float(score)
            self.pain_assessment_method = "flacc"
        elif has_flacc:
            raise ValueError("All 5 FLACC components (face, legs, activity, cry, consolability) must be specified.")

        # If patient cannot reliably self-report (<3yo or altered consciousness)
        is_non_verbal_cohort = self.age < 3 or self.consciousness.strip().lower() != "alert"
        if is_non_verbal_cohort and self.pain_assessment_method == "self_report":
            if all_flacc:
                self.pain_assessment_method = "flacc"
            elif self.pain_score == 0:
                # Default non-verbal assessment when relaxed/asymptomatic
                self.pain_assessment_method = "proxy_caregiver_report" if self.age < 3 else "flacc"
            else:
                # Clinician provided pain_score directly without selecting method
                self.pain_assessment_method = "flacc" if self.age < 3 else "proxy_caregiver_report"

        return self


    # Conformal Prediction Configuration
    conformal_alpha: Optional[float] = Field(default=None, ge=0.01, le=0.50, description="Significance level alpha (default 0.10 for 90% coverage)")
    risk_profile: Optional[str] = Field(default="standard", description="standard (alpha=0.10) | conservative (alpha=0.05)")

    # Extended Respiratory & Early Warning Parameters (NEWS2, PEWS, ROX)
    on_supplemental_oxygen: bool = Field(default=False, description="Patient is receiving supplemental oxygen")
    fio2_fraction: float = Field(default=0.21, ge=0.21, le=1.0, description="Fraction of inspired oxygen (0.21 = room air)")
    has_hypercapnic_failure: bool = Field(default=False, description="Hypercapnic respiratory failure risk (uses NEWS2 Scale 2)")
    work_of_breathing: str = Field(default="Normal", description="Pediatric work of breathing: Normal | Mild | Moderate | Severe")
    behavior: str = Field(default="Alert", description="Pediatric behavior: Normal | Consolable | Irritable | Lethargic")
    capillary_refill_seconds: float = Field(default=2.0, ge=0.0, le=10.0, description="Capillary refill time in seconds")


class NurseValidationRequest(BaseModel):
    nurse_id: Optional[str] = Field(
        default=None,
        description="Deprecated/ignored: clinician identity is always resolved from the verified auth token.",
    )
    nurse_validated: bool = Field(default=True)
    nurse_override_level: Optional[int] = Field(default=None, ge=1, le=5)
    nurse_notes: Optional[str] = Field(default=None, description="Mandatory audit justification for overrides")


class NurseVoiceIntakeRequest(BaseModel):
    dictation_transcript: str = Field(description="Hands-free spoken voice dictation transcript")
    chief_complaint: Optional[str] = Field(default=None, description="Optional explicit complaint; if omitted, automatically extracted from dictation")
    patient_id: Optional[str] = Field(default=None)
    family_name: Optional[str] = Field(default="VoicePatient")
    given_name: Optional[str] = Field(default="Anonymous")
    pain_score: Optional[float] = Field(default=5.0, ge=0, le=10)
    consciousness: Optional[str] = Field(default="Alert")
    language: Optional[str] = Field(default="en")
    heart_rate: Optional[float] = Field(default=None, ge=20, le=260)
    systolic_bp: Optional[float] = Field(default=None, ge=40, le=300)
    diastolic_bp: Optional[float] = Field(default=None, ge=20, le=200)
    respiratory_rate: Optional[float] = Field(default=None, ge=4, le=70)
    spo2: Optional[float] = Field(default=None, ge=40, le=100)
    temperature_c: Optional[float] = Field(default=None, ge=30.0, le=45.0)


class PatientVoiceGuidanceRequest(BaseModel):
    esi_level: int = Field(ge=1, le=5, description="Acuity level")
    estimated_wait_minutes: int = Field(default=30, ge=0, description="Estimated wait time in minutes")
    language: str = Field(default="en", description="Target language: en | de | es | tr | uk | ar")


class ReassessmentRequest(BaseModel):
    heart_rate: float = Field(ge=20, le=260, description="Updated heart rate in beats per minute")
    systolic_bp: float = Field(ge=40, le=300, description="Updated systolic blood pressure in mmHg")
    diastolic_bp: float = Field(ge=20, le=200, description="Updated diastolic blood pressure in mmHg")
    respiratory_rate: float = Field(ge=4, le=70, description="Updated respiratory rate in breaths per minute")
    spo2: float = Field(ge=40, le=100, description="Updated oxygen saturation in percentage")
    temperature_c: float = Field(ge=30.0, le=45.0, description="Updated body temperature in Celsius")
    pain_score: float = Field(default=0.0, ge=0, le=10, description="Updated pain score (0-10)")
    pain_assessment_method: Literal[
        "self_report", "flacc", "wong_baker_faces", "proxy_caregiver_report"
    ] = Field(default="self_report", description="Method used for pain evaluation")
    flacc_face: Optional[int] = Field(default=None, ge=0, le=2)
    flacc_legs: Optional[int] = Field(default=None, ge=0, le=2)
    flacc_activity: Optional[int] = Field(default=None, ge=0, le=2)
    flacc_cry: Optional[int] = Field(default=None, ge=0, le=2)
    flacc_consolability: Optional[int] = Field(default=None, ge=0, le=2)
    consciousness: str = Field(default="Alert", description="Alert | Confused | Drowsy | Responds to pain | Unresponsive")
    on_supplemental_oxygen: bool = Field(default=False, description="Patient is receiving supplemental oxygen")
    fio2_fraction: float = Field(default=0.21, ge=0.21, le=1.0, description="Fraction of inspired oxygen")
    has_hypercapnic_failure: bool = Field(default=False, description="Hypercapnic respiratory failure risk")
    work_of_breathing: str = Field(default="Normal", description="Pediatric work of breathing: Normal | Mild | Moderate | Severe")
    behavior: str = Field(default="Alert", description="Pediatric behavior: Normal | Consolable | Irritable | Lethargic")
    capillary_refill_seconds: float = Field(default=2.0, ge=0.0, le=10.0, description="Capillary refill time in seconds")
    reassessment_notes: Optional[str] = Field(default=None, description="Clinical notes on patient evolution")

    @model_validator(mode="after")
    def compute_reassessment_flacc(self):
        flacc_items = [self.flacc_face, self.flacc_legs, self.flacc_activity, self.flacc_cry, self.flacc_consolability]
        if all(x is not None for x in flacc_items):
            score, _ = compute_flacc_score(
                face=self.flacc_face,
                legs=self.flacc_legs,
                activity=self.flacc_activity,
                cry=self.flacc_cry,
                consolability=self.flacc_consolability,
            )
            self.pain_score = float(score)
            self.pain_assessment_method = "flacc"
        return self

