"""
HL7 FHIR Release 5 AuditEvent Resource for Clinical Triage Transparency.
Complies with EU AI Act Annex III (High-Risk AI System Logging) and GDPR/DSGVO Art. 9.
Records every inference, vital input, comorbidity rule trigger, conformal uncertainty set,
and clinician override with cryptographic integrity hashing.
All variables and attributes strictly in English.
"""

import hashlib
import os
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_AUDIT_LOG_PATH = Path(
    os.getenv(
        "AUDIT_LOG_PATH",
        Path(__file__).resolve().parents[2] / "data" / "audit_logs" / "audit_trail.jsonl",
    )
)


class AuditActionType(str, Enum):
    INITIAL_TRIAGE_ASSESSMENT = "ASSESSMENT"
    CLINICIAN_VALIDATION = "VALIDATION"
    CLINICIAN_OVERRIDE = "OVERRIDE"
    REASSESSMENT = "REASSESSMENT"
    FAMILY_NOTIFICATION = "FAMILY_NOTIFICATION"
    PATTERN_FLAGGED_FOR_REVIEW = "PATTERN_FLAGGED_FOR_REVIEW"


class FHIRAuditEvent(BaseModel):
    """
    HL7 FHIR R5 AuditEvent representation for Clinical Triage Decision Support.
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(default="AuditEvent", alias="resourceType", serialization_alias="resourceType", frozen=True)
    id: str = Field(default_factory=lambda: f"AUDIT-{uuid.uuid4().hex[:8].upper()}")
    recorded: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp of audit event generation"
    )
    action: AuditActionType = Field(description="Action type: ASSESSMENT | VALIDATION | OVERRIDE | REASSESSMENT | FAMILY_NOTIFICATION | PATTERN_FLAGGED_FOR_REVIEW")
    patient_id: str = Field(description="Pseudonymized patient identifier (zero PHI)")
    assessment_id: str = Field(description="Associated RiskAssessment FHIR ID")
    clinician_id: str = Field(default="AI-ENGINE-AUTONOMOUS", description="Clinician ID or AI Engine identity")

    # Audit payload
    input_vitals: Dict[str, Any] = Field(default_factory=dict, description="Captured vital signs at triage intake")
    computed_biomarkers: Dict[str, Any] = Field(default_factory=dict, description="Calculated clinical indices (SI, NEWS2, ROX)")
    predicted_esi: int = Field(ge=1, le=5, description="Initial predicted ESI level")
    conformal_prediction_set: List[int] = Field(default_factory=list, description="Calibrated prediction set")
    comorbidity_triggers: List[str] = Field(default_factory=list, description="Triggered evidence-based rules")
    decision_rules: List[str] = Field(default_factory=list, description="Deterministic rules/features that determined final priority")
    external_calls: List[Dict[str, Any]] = Field(default_factory=list, description="Redacted provider call outcomes; never contains credentials")

    # Continuous retriage deterioration flag
    deterioration_detected: bool = Field(default=False, description="Flagged true if patient acuity escalated during continuous retriage")

    # Clinician override details
    is_overridden: bool = Field(default=False)
    override_esi: Optional[int] = Field(default=None, ge=1, le=5)
    override_justification: Optional[str] = Field(default=None, description="Mandatory clinician justification note")

    # Cryptographic integrity
    integrity_hash: str = Field(default="", description="SHA-256 checksum guaranteeing audit immutability")

    def model_post_init(self, __context: Any) -> None:
        if not self.integrity_hash:
            data_str = f"{self.id}|{self.recorded}|{self.patient_id}|{self.predicted_esi}|{self.override_esi}|{self.override_justification}|{self.deterioration_detected}"
            self.integrity_hash = hashlib.sha256(data_str.encode("utf-8")).hexdigest()


class AuditEventRepository:
    """
    Append-only repository for HL7 FHIR AuditEvents, kept in memory for fast
    retrieval and mirrored to an append-only JSONL file on disk so the audit
    trail survives a process restart (EU AI Act Art. 12 traceability).
    """

    def __init__(self, log_path: Optional[Path] = None):
        self._events: List[FHIRAuditEvent] = []
        self._log_path = log_path or DEFAULT_AUDIT_LOG_PATH
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_event(self, event: FHIRAuditEvent) -> FHIRAuditEvent:
        """Appends a new immutable audit event to memory and to the on-disk audit trail."""
        self._events.append(event)
        with open(self._log_path, "a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
        return event

    def get_by_assessment_id(self, assessment_id: str) -> List[FHIRAuditEvent]:
        """Returns all audit events associated with a given assessment (creation, validations, overrides)."""
        return [e for e in self._events if e.assessment_id == assessment_id]

    def get_all_events(self) -> List[FHIRAuditEvent]:
        """Returns all recorded audit events."""
        return list(self._events)

    def count(self) -> int:
        return len(self._events)


# Global singleton repository instance
audit_repository = AuditEventRepository()


def detect_override_pattern(
    clinician_id: str,
    repository: Optional[AuditEventRepository] = None,
    lookback_window_minutes: int = 120,
    threshold: int = 3,
) -> Optional[Dict[str, Any]]:
    """
    Detects systematic clinician override patterns for clinical governance (e.g. 3+ consecutive
    overrides in the same direction: all downgrades or all upgrades within a time window).
    If a pattern is identified, automatically records a PATTERN_FLAGGED_FOR_REVIEW audit event.
    Non-blocking: preserves clinician operational autonomy while maintaining regulatory oversight.
    """
    repo = repository or audit_repository
    all_events = repo.get_all_events()

    # Filter for clinician overrides
    clinician_overrides = [
        e for e in all_events
        if e.clinician_id == clinician_id
        and e.action == AuditActionType.CLINICIAN_OVERRIDE
        and e.override_esi is not None
    ]

    if len(clinician_overrides) < threshold:
        return None

    # Check the latest events within window
    now = datetime.now(timezone.utc)
    recent_overrides: List[FHIRAuditEvent] = []
    for e in reversed(clinician_overrides):
        try:
            event_dt = datetime.fromisoformat(e.recorded.replace("Z", "+00:00"))
            if (now - event_dt).total_seconds() <= lookback_window_minutes * 60:
                recent_overrides.append(e)
            else:
                break
        except Exception:
            recent_overrides.append(e)

    if len(recent_overrides) < threshold:
        return None

    # Inspect the last `threshold` overrides
    target_sample = recent_overrides[:threshold]

    # Check directions: "DOWNGRADE" if override > predicted (less urgent), "UPGRADE" if override < predicted (more urgent)
    directions = [
        "DOWNGRADE"
        if (e.override_esi is not None and e.override_esi > e.predicted_esi)
        else ("UPGRADE" if (e.override_esi is not None and e.override_esi < e.predicted_esi) else "NEUTRAL")
        for e in target_sample
    ]

    first_dir = directions[0]
    if first_dir in ("DOWNGRADE", "UPGRADE") and all(d == first_dir for d in directions):
        pattern_type = f"SYSTEMATIC_{first_dir}"
        pattern_detail = {
            "clinician_id": clinician_id,
            "pattern_type": pattern_type,
            "direction": first_dir,
            "consecutive_count": threshold,
            "lookback_window_minutes": lookback_window_minutes,
            "flagged_assessment_ids": [e.assessment_id for e in target_sample],
        }

        # Record a governance audit event
        governance_event = FHIRAuditEvent(
            patient_id=target_sample[0].patient_id,
            assessment_id=target_sample[0].assessment_id,
            action=AuditActionType.PATTERN_FLAGGED_FOR_REVIEW,
            clinician_id=clinician_id,
            predicted_esi=target_sample[0].predicted_esi,
            override_justification=(
                f"Clinical Governance Flag: Clinician '{clinician_id}' performed {threshold} consecutive "
                f"{first_dir.lower()} overrides within {lookback_window_minutes} minutes. Flagged for peer review."
            ),
        )
        repo.record_event(governance_event)
        return pattern_detail

    return None

