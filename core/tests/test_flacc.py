"""
Unit tests for compute_flacc_score and FLACC clinical validation.
Complies with Merkel et al. (1997) and AAP standards.
"""
import pytest

from api.schemas import TriageAssessmentRequest
from core.clinical_indices import compute_flacc_score


def test_compute_flacc_score_valid_ranges():
    # Relaxed / comfortable (0)
    score, cat = compute_flacc_score(0, 0, 0, 0, 0)
    assert score == 0
    assert cat == "RELAXED"

    # Mild discomfort (1-3)
    score, cat = compute_flacc_score(1, 0, 1, 0, 0)
    assert score == 2
    assert cat == "MILD"

    # Moderate pain (4-6)
    score, cat = compute_flacc_score(1, 1, 1, 1, 1)
    assert score == 5
    assert cat == "MODERATE"

    # Severe pain (7-10)
    score, cat = compute_flacc_score(2, 2, 2, 2, 2)
    assert score == 10
    assert cat == "SEVERE"


def test_compute_flacc_score_invalid_inputs():
    with pytest.raises(ValueError):
        compute_flacc_score(3, 0, 0, 0, 0)

    with pytest.raises(ValueError):
        compute_flacc_score(-1, 0, 0, 0, 0)


def test_triage_assessment_request_flacc_auto_computation():
    # In infant age=1, FLACC components are automatically summed into pain_score
    req = TriageAssessmentRequest(
        age=1,
        chief_complaint="Inconsolable crying and fever",
        heart_rate=140.0,
        systolic_bp=90.0,
        diastolic_bp=55.0,
        respiratory_rate=28.0,
        spo2=97.0,
        temperature_c=38.8,
        flacc_face=2,
        flacc_legs=1,
        flacc_activity=2,
        flacc_cry=2,
        flacc_consolability=1,
        consciousness="Alert",
    )
    assert req.pain_score == 8.0
    assert req.pain_assessment_method == "flacc"


def test_triage_assessment_request_non_verbal_cohort_forces_flacc():
    # Patient age < 3 with self_report should be redirected to non-verbal method
    req = TriageAssessmentRequest(
        age=2,
        chief_complaint="Crying and ear tugging",
        heart_rate=110.0,
        systolic_bp=95.0,
        diastolic_bp=60.0,
        respiratory_rate=24.0,
        spo2=99.0,
        temperature_c=37.5,
        pain_score=4.0,
        consciousness="Alert",
    )
    assert req.pain_assessment_method == "flacc"

