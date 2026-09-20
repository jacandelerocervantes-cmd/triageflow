"""
Versioned Technical Registry for Clinical and Operational Parameters.
Represents proposed parameters pending formal multi-committee approval.
All parameters remain strictly disabled by default and do not influence
clinical decision making or automated inference until signed off.
"""
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List

from pydantic import BaseModel, ConfigDict, Field


class ParameterApprovalStatus(str, Enum):
    """Formal governance approval status for parameters."""
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    DEPRECATED = "deprecated"


class ParameterDomain(str, Enum):
    """Clinical or technical operational domain."""
    CLINICAL_THRESHOLD = "clinical_threshold"
    SAFETY_FLOOR_OVERRIDE = "safety_floor_override"
    TECHNICAL_TOLERANCE = "technical_tolerance"
    AUDIT_SECURITY = "audit_security"


class ClinicalParameter(BaseModel):
    """
    Versioned metadata record for a proposed clinical or technical parameter.
    Defaults to is_enabled=False and status=PENDING_APPROVAL.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    identifier: str = Field(..., description="Unique parameter code (e.g. PARAM-TTL-01)")
    name: str = Field(..., description="Human-readable parameter name")
    domain: ParameterDomain = Field(..., description="Domain classification")
    description: str = Field(..., description="Technical and clinical definition")
    version: str = Field(default="1.0.0-draft", description="Semantic version of proposed parameter")
    responsible: str = Field(..., description="Specialty lead or technical owner responsible")
    status: ParameterApprovalStatus = Field(
        default=ParameterApprovalStatus.PENDING_APPROVAL,
        description="Approval state (strictly pending_approval by default)"
    )
    registration_date: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Date and time when parameter proposal was registered"
    )
    source_or_justification: str = Field(
        ...,
        description="Documentary justification or scientific/clinical reference"
    )
    proposed_value: Any = Field(
        ...,
        description="Proposed numerical or operational value (unapproved)"
    )
    is_enabled: bool = Field(
        default=False,
        description="Must be False by default; cannot be used in inference without approval"
    )


class ParameterNotApprovedError(RuntimeError):
    """Raised when an unapproved or disabled parameter is queried for operational use."""
    pass


class ParameterRegistry:
    """
    In-memory registry of versioned parameters.
    Blocks usage of unapproved parameters and exposes audit trails.
    """

    def __init__(self) -> None:
        self._parameters: Dict[str, ClinicalParameter] = {}
        self._load_proposed_specifications()

    def register_parameter(self, param: ClinicalParameter) -> None:
        """Registers a new or versioned parameter."""
        self._parameters[param.identifier] = param

    def get_parameter_metadata(self, identifier: str) -> ClinicalParameter:
        """Returns the parameter metadata for documentation and audit purposes."""
        if identifier not in self._parameters:
            raise KeyError(f"Parameter '{identifier}' not found in registry.")
        return self._parameters[identifier]

    def get_operational_value(self, identifier: str) -> Any:
        """
        Attempts to retrieve a parameter value for operational use.
        Fail-closed: raises ParameterNotApprovedError if status is not APPROVED or is_enabled is False.
        """
        param = self.get_parameter_metadata(identifier)
        if param.status != ParameterApprovalStatus.APPROVED or not param.is_enabled:
            raise ParameterNotApprovedError(
                f"Parameter '{identifier}' is in status '{param.status.value}' (enabled={param.is_enabled}). "
                "Clinical governance strictly prohibits operational use of unapproved parameters."
            )
        return param.proposed_value

    def list_all_parameters(self) -> List[ClinicalParameter]:
        """Returns all registered parameter proposals."""
        return list(self._parameters.values())

    def _load_proposed_specifications(self) -> None:
        """Pre-populates the registry with unapproved proposals from CLINICAL_SAFETY_CASE_AND_MDS.md."""
        now = datetime.now(timezone.utc)
        proposals = [
            ClinicalParameter(
                identifier="PARAM-TTL-01",
                name="Vital Signs TTL Window",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="Maximum validity window for vital signs before recheck is required.",
                responsible="Emergency Department Direction",
                source_or_justification="Clinical triage intake freshness standard",
                proposed_value=30.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-SI-01",
                name="Shock Index Threshold",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="Heart Rate / Systolic BP ratio indicating impending shock.",
                responsible="Intensive Care & Emergency Medicine",
                source_or_justification="Liu et al. (2012) shock index stratification",
                proposed_value=0.9,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-NEWS-01",
                name="NEWS2 Severe Alert Threshold",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="Composite NEWS2 score indicating critical physiological deterioration.",
                responsible="Internal Medicine & Critical Care",
                source_or_justification="Royal College of Physicians NEWS2 Guidelines",
                proposed_value=7,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-QSOFA-01",
                name="qSOFA Rapid Sepsis Screen Threshold",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="quick SOFA score indicating high mortality risk in suspected infection.",
                responsible="Infectious Diseases & ICU",
                source_or_justification="Singer et al. JAMA (2016) Sepsis-3 Consensus",
                proposed_value=2,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-PALS-01",
                name="Pediatric Infant Tachypnea Threshold (<1y)",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="Respiratory rate cutoff for infant respiratory distress.",
                responsible="Pediatric Emergency Medicine",
                source_or_justification="Pediatric Advanced Life Support (PALS) Guidelines",
                proposed_value=50.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-PALS-02",
                name="Pediatric Infant Tachycardia Threshold (<1y)",
                domain=ParameterDomain.CLINICAL_THRESHOLD,
                description="Heart rate cutoff for infant hemodynamic instability.",
                responsible="Pediatric Emergency Medicine",
                source_or_justification="Pediatric Advanced Life Support (PALS) Guidelines",
                proposed_value=160.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-DOAC-01",
                name="Head Trauma on Anticoagulation Override",
                domain=ParameterDomain.SAFETY_FLOOR_OVERRIDE,
                description="Trauma mechanism with active anticoagulation forcing ESI-2.",
                responsible="Trauma Surgery & Hematology",
                source_or_justification="NICE Guideline CG176 Head Injury",
                proposed_value="ALL_MECHANISMS",
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-NEUTR-01",
                name="Febrile Neutropenia Threshold",
                domain=ParameterDomain.SAFETY_FLOOR_OVERRIDE,
                description="Fever threshold in immunosuppressed/oncology patients forcing ESI-2.",
                responsible="Medical Oncology & Hematology",
                source_or_justification="IDSA Guidelines for Febrile Neutropenia",
                proposed_value=38.3,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-GEST-01",
                name="Severe Gestational Hypertension Threshold",
                domain=ParameterDomain.SAFETY_FLOOR_OVERRIDE,
                description="Blood pressure threshold in pregnancy >20w forcing ESI-2.",
                responsible="Obstetrics & Gynecology",
                source_or_justification="ACOG Preeclampsia Practice Bulletin",
                proposed_value={"systolic_bp": 160.0, "diastolic_bp": 110.0},
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-STROKE-01",
                name="Stroke Code Therapeutic Window",
                domain=ParameterDomain.SAFETY_FLOOR_OVERRIDE,
                description="Time window for acute ischemic stroke reperfusion protocols.",
                responsible="Neurology & Stroke Unit",
                source_or_justification="AHA/ASA Acute Ischemic Stroke Guidelines",
                proposed_value=4.5,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-TECH-CLOCK-01",
                name="Client-Server Clock Skew Max Tolerance",
                domain=ParameterDomain.TECHNICAL_TOLERANCE,
                description="Maximum acceptable clock offset between client capture and server.",
                responsible="Infrastructure Lead & SecOps",
                source_or_justification="NTP synchronization SLA in clinical network",
                proposed_value=2.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-TECH-SESS-01",
                name="Clinical Session Inactivity Timeout",
                domain=ParameterDomain.TECHNICAL_TOLERANCE,
                description="Maximum idle time before clinical workstation session auto-revokes.",
                responsible="Cybersecurity Architect & DPO",
                source_or_justification="GDPR Art. 32 security of processing",
                proposed_value=15.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-TECH-FAILOVER-01",
                name="Fail-Closed Safe Manual Mode Switch Latency",
                domain=ParameterDomain.TECHNICAL_TOLERANCE,
                description="Maximum time to complete fail-closed degradation upon backend/DB loss.",
                responsible="Backend Lead & DevOps",
                source_or_justification="IEC 62304 fault mitigation timing",
                proposed_value=500.0,
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
            ClinicalParameter(
                identifier="PARAM-TECH-CHECKPOINT-01",
                name="External Immutable Audit Checkpoint Frequency",
                domain=ParameterDomain.AUDIT_SECURITY,
                description="Periodic frequency of cryptographic log anchoring to WORM storage.",
                responsible="Security Architect & DPO",
                source_or_justification="EU AI Act Art. 12 record-keeping requirements",
                proposed_value={"interval_minutes": 60, "max_events": 1000},
                registration_date=now,
                status=ParameterApprovalStatus.PENDING_APPROVAL,
                is_enabled=False,
            ),
        ]
        for p in proposals:
            self.register_parameter(p)
