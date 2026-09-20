"""
Tests unitarios para contratos FHIR R5 y módulo de hemodinámica.
"""
from core.fhir import (
    CodeableConcept,
    Coding,
    HumanName,
    Observation,
    Patient,
    Quantity,
)
from core.hemodynamics import (
    compute_mean_arterial_pressure,
    compute_pulse_pressure,
    compute_quick_sofa,
    compute_shock_index,
    extract_hemodynamic_profile,
)


def test_fhir_patient_creation():
    patient = Patient(
        id="MTE-001",
        name=[HumanName(family="Müller", given=["Hans"])],
        gender="male",
        age=58
    )
    assert patient.resource_type == "Patient"
    assert patient.name[0].family == "Müller"
    assert patient.age == 58


def test_fhir_observation_vitals():
    obs = Observation(
        id="OBS-HR-001",
        code=CodeableConcept(coding=[Coding(system="http://loinc.org", code="8867-4", display="Heart rate")]),
        subject_id="MTE-001",
        effective_datetime="2026-09-16T16:00:00Z",
        value_quantity=Quantity(value=115.0, unit="bpm")
    )
    assert obs.resource_type == "Observation"
    assert obs.value_quantity.value == 115.0
    assert obs.value_quantity.unit == "bpm"


def test_hemodynamics_calculations():
    # Shock Index: 120 bpm / 80 mmHg = 1.5 (shock severo)
    si = compute_shock_index(120, 80)
    assert si == 1.5

    # MAP: (2 * 60 + 90) / 3 = 70.0 mmHg
    map_val = compute_mean_arterial_pressure(90, 60)
    assert map_val == 70.0

    # PP: 120 - 80 = 40 mmHg
    pp = compute_pulse_pressure(120, 80)
    assert pp == 40.0

    # qSOFA: RR=24 (+1), SBP=95 (+1), consciousness='Confused' (+1) => score=3
    qsofa = compute_quick_sofa(24, 95, "Confused")
    assert qsofa == 3


def test_hemodynamic_profile_extraction():
    profile = extract_hemodynamic_profile(
        heart_rate=125,
        systolic_bp=85,
        diastolic_bp=50,
        respiratory_rate=26,
        spo2=88.5,
        consciousness="Drowsy"
    )
    assert profile["shock_index"] > 1.0
    assert profile["mean_arterial_pressure"] < 65.0
    assert profile["flags"]["critical_hypoperfusion"] is True
    assert profile["flags"]["high_shock_risk"] is True
    assert profile["flags"]["hypoxia_flag"] is True
