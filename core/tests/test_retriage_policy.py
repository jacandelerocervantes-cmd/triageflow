"""
Unit tests for continuous retriage timing policy (ENA standard).
"""
from datetime import datetime, timedelta, timezone

from core.retriage_policy import (
    calculate_next_reassessment_due,
    get_reassessment_interval_minutes,
)


def test_ena_reassessment_intervals():
    """Verifies that intervals strictly match ENA clinical specifications."""
    assert get_reassessment_interval_minutes(1) == 5
    assert get_reassessment_interval_minutes(2) == 15
    assert get_reassessment_interval_minutes(3) == 30
    assert get_reassessment_interval_minutes(4) == 60
    assert get_reassessment_interval_minutes(5) == 60
    # Boundary / fallback
    assert get_reassessment_interval_minutes(99) == 60


def test_calculate_next_reassessment_due():
    """Verifies calculation of next due timestamp."""
    base_time = datetime(2026, 9, 17, 12, 0, 0, tzinfo=timezone.utc)

    due_esi2 = calculate_next_reassessment_due(base_time, 2)
    assert due_esi2 == base_time + timedelta(minutes=15)

    due_esi3 = calculate_next_reassessment_due(base_time, 3)
    assert due_esi3 == base_time + timedelta(minutes=30)

    due_esi1 = calculate_next_reassessment_due(base_time, 1)
    assert due_esi1 == base_time + timedelta(minutes=5)

