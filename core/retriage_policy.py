"""
Continuous Clinical Re-triage Timing Policy.
Complies with Emergency Nurses Association (ENA) and ACEP Clinical Standards.
Provides mandatory re-evaluation intervals based on baseline emergency acuity.

Clinical Note: The ESI-1 5-minute interval represents a system workflow reminder
for clinical queue governance and reassessment tracking; it does NOT constitute
or replace continuous bedside physiological device telemetry.
All variables and calculations strictly in English.
"""
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

# ENA Standard Reassessment Intervals (in minutes)
ENA_REASSESSMENT_INTERVALS_MINUTES: Dict[int, int] = {
    1: 5,   # System reassessment reminder for resuscitation cases (not continuous telemetry)
    2: 15,  # Emergent cases: Mandatory reassessment at least every 15 minutes
    3: 30,  # Urgent cases: Reassessment every 30 minutes
    4: 60,  # Less urgent cases: Reassessment every 60 minutes
    5: 60,  # Non-urgent cases: Reassessment every 60 minutes
}


def get_reassessment_interval_minutes(esi_level: int) -> int:
    """
    Returns the ENA-mandated reassessment interval in minutes for a given ESI acuity level (1-5).
    Defaults to 60 minutes if out of range.
    """
    return ENA_REASSESSMENT_INTERVALS_MINUTES.get(esi_level, 60)


def calculate_next_reassessment_due(from_time: Optional[datetime], esi_level: int) -> datetime:
    """
    Calculates the exact UTC datetime when the next clinical reassessment is due
    given a base assessment time and the patient's current ESI level.
    """
    base_time = from_time if from_time is not None else datetime.now(timezone.utc)
    interval_minutes = get_reassessment_interval_minutes(esi_level)
    return base_time + timedelta(minutes=interval_minutes)

