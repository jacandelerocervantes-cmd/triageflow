"""Queue and public waiting room kiosk router for AI Clinical Triage API."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from api.auth import AuthUser, get_current_user
from api.demo_seeds import seed_demo_patients
from api.queue_service import (
    get_entry_by_ticket,
    get_overdue_reassessments,
    get_queue_position_by_ticket,
    get_sorted_queue,
    seed_if_empty,
)
from api.services.triage_service import evaluate_triage_assessment

queue_router = APIRouter(tags=["Triage Queue & Kiosk"])


@queue_router.get("/api/v1/triage/queue")
def get_triage_queue(current_user: AuthUser = Depends(get_current_user)):
    """Returns the active ED waiting queue sorted by ESI level (1 highest priority) and arrival time.

    Auto-seeds realistic clinical presentations on first request if empty.
    Requires an authenticated clinician session (queue entries contain patient names).
    """
    seed_if_empty(lambda: seed_demo_patients(evaluate_triage_assessment))
    sorted_queue = get_sorted_queue()
    return {
        "queue_count": len(sorted_queue),
        "queue": sorted_queue,
    }


@queue_router.get("/api/v1/triage/public-status/{ticket_number}")
def get_public_patient_status(ticket_number: str):
    """Public Waiting Room Kiosk status endpoint.

    Zero-PHI, Zero Clinician Auth required.
    Uses pseudonymized paper ticket_number instead of patient_id to prevent enumeration attacks.
    Returns approximate queue position, wait time band, and generic safety reassurance.
    """
    seed_if_empty(lambda: seed_demo_patients(evaluate_triage_assessment))

    clean_ticket = ticket_number.strip().upper()
    entry = get_entry_by_ticket(clean_ticket)
    if not entry:
        raise HTTPException(
            status_code=404,
            detail=(
                "Ticket number not found in active emergency queue. "
                "Please verify your printed ticket number or speak directly with the triage desk."
            ),
        )

    position = get_queue_position_by_ticket(clean_ticket) or 1
    total_waiting = len(get_sorted_queue())
    esi_level = entry.get("esi_level", 3)

    # Non-clinical wait time bands and non-sensitive status categories
    wait_bands = {
        1: ("Immediate Attention (Active Resuscitation)", "Immediate Emergency Care", "#DC2626"),
        2: ("10 - 25 minutes", "High Priority Care", "#EA580C"),
        3: ("30 - 60 minutes", "Standard Clinical Workup", "#EAB308"),
        4: ("60 - 120 minutes", "Routine Ambulatory Care", "#16A34A"),
        5: ("120 - 180 minutes", "Non-Urgent Consultation", "#2563EB"),
    }
    wait_band, category, color = wait_bands.get(
        esi_level, ("30 - 60 minutes", "Standard Care", "#EAB308")
    )

    return {
        "ticket_number": clean_ticket,
        "queue_position": position,
        "total_waiting": total_waiting,
        "estimated_wait_band": wait_band,
        "status_category": category,
        "status_color_hex": color,
        "reassurance_message": (
            "Our emergency medical team prioritizes patients continuously based on clinical acuity and urgency. "
            "If you experience worsening pain, breathing difficulty, dizziness, or new symptoms while waiting, "
            "please alert the triage nursing desk immediately."
        ),
        "last_updated": datetime.now(timezone.utc).isoformat(),
    }


@queue_router.get("/api/v1/triage/queue/overdue-reassessment")
def get_overdue_queue_reassessments(current_user: AuthUser = Depends(get_current_user)):
    """Returns active patients in the ED queue whose mandatory reassessment interval has elapsed.

    Complies with ENA and ACEP emergency department clinical standards.
    Requires an authenticated clinician session.
    """
    seed_if_empty(lambda: seed_demo_patients(evaluate_triage_assessment))
    overdue = get_overdue_reassessments()
    return {
        "overdue_count": len(overdue),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overdue_patients": overdue,
    }

