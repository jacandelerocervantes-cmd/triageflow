"""
In-memory clinical triage queue and assessment storage with thread-safety.
Complies with IEC 62304 / ISO 14971 concurrency mandates and AGENTS.md §3.11.
"""
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from core.fhir import RiskAssessment
from core.retriage_policy import calculate_next_reassessment_due

# Thread-safe reentrant lock protecting shared in-memory collections
_queue_lock = threading.RLock()

# In-memory storage for active triage queue and assessments
patient_queue_db: List[Dict[str, Any]] = []
assessment_db: Dict[str, RiskAssessment] = {}

# Canonical ESI Visual Metadata
ESI_LABELS: Dict[int, str] = {
    1: "ESI-1 Immediate Resuscitation",
    2: "ESI-2 Emergent",
    3: "ESI-3 Urgent",
    4: "ESI-4 Less Urgent",
    5: "ESI-5 Non-Urgent",
}

ESI_COLORS: Dict[int, str] = {
    1: "#DC2626",
    2: "#EA580C",
    3: "#EAB308",
    4: "#16A34A",
    5: "#2563EB",
}


def get_sorted_queue() -> List[Dict[str, Any]]:
    """
    Returns an immutable snapshot of the active queue sorted by ESI level (1 highest priority)
    then arrival time, protected by RLock.
    """
    with _queue_lock:
        snapshot = [item.copy() for item in patient_queue_db]
    return sorted(snapshot, key=lambda item: (item["esi_level"], item["arrival_time"]))


def get_overdue_reassessments(reference_time: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """
    Returns all queue entries whose mandatory clinical reassessment interval has expired
    relative to reference_time (default: current UTC time).
    Protected by RLock.
    """
    ref_dt = reference_time if reference_time is not None else datetime.now(timezone.utc)
    overdue: List[Dict[str, Any]] = []
    with _queue_lock:
        for item in patient_queue_db:
            due_str = item.get("next_reassessment_due_at")
            if not due_str:
                continue
            try:
                # Support ISO format parsing
                due_dt = datetime.fromisoformat(due_str.replace("Z", "+00:00"))
                if due_dt <= ref_dt:
                    overdue_item = item.copy()
                    minutes_overdue = max(0, int((ref_dt - due_dt).total_seconds() / 60))
                    overdue_item["minutes_overdue"] = minutes_overdue
                    overdue.append(overdue_item)
            except Exception:
                continue
    # Sort overdue by ESI urgency, then most overdue first
    return sorted(overdue, key=lambda x: (x.get("esi_level", 5), -x.get("minutes_overdue", 0)))


def add_queue_entry(entry: Dict[str, Any]) -> None:
    """Appends a newly triaged patient to the active ED queue under thread lock."""
    with _queue_lock:
        patient_queue_db.append(entry)


def apply_validation_to_queue(assessment_id: str, override_level: Optional[int]) -> None:
    """
    Marks a queue entry as nurse-validated and atomically updates the tuple
    (esi_level, esi_label, esi_color, is_safety_override), recalculating next reassessment.
    """
    with _queue_lock:
        for item in patient_queue_db:
            if item["assessment_id"] == assessment_id:
                item["nurse_validated"] = True
                if override_level is not None:
                    item["esi_level"] = override_level
                    item["esi_label"] = ESI_LABELS.get(override_level, f"ESI-{override_level}")
                    item["esi_color"] = ESI_COLORS.get(override_level, "#64748B")
                    item["is_safety_override"] = True
                    # Recalculate reassessment schedule on acuity change
                    now = datetime.now(timezone.utc)
                    item["next_reassessment_due_at"] = calculate_next_reassessment_due(now, override_level).isoformat()
                break


def seed_if_empty(seed_callable) -> None:
    """Double-checked locking helper to prevent race condition during server demo startup."""
    if len(patient_queue_db) == 0:
        with _queue_lock:
            if len(patient_queue_db) == 0:
                seed_callable()


def get_entry_by_ticket(ticket_number: str) -> Optional[Dict[str, Any]]:
    """
    Finds an active queue entry by short pseudonymized ticket_number without exposing internal IDs.
    Returns an immutable copy.
    """
    clean_ticket = ticket_number.strip().upper()
    with _queue_lock:
        for item in patient_queue_db:
            if item.get("ticket_number", "").strip().upper() == clean_ticket:
                return item.copy()
    return None


def get_queue_position_by_ticket(ticket_number: str) -> Optional[int]:
    """
    Computes the 1-indexed queue position based on current sorted ED queue.
    """
    clean_ticket = ticket_number.strip().upper()
    sorted_q = get_sorted_queue()
    for idx, item in enumerate(sorted_q):
        if item.get("ticket_number", "").strip().upper() == clean_ticket:
            return idx + 1
    return None


