"""
Tests for global triage protocol harmonization and international unit conversions.
All variables strictly in English.
"""
from core.protocols import (
    TriageProtocol,
    convert_glucose_mmol_to_mgdl,
    convert_pressure_kpa_to_mmhg,
    convert_temperature_f_to_c,
    harmonize_triage_acuity,
)


def test_harmonize_level_1_resuscitation():
    # Canonical level 1 with MTS primary protocol (Germany/Bavaria)
    result = harmonize_triage_acuity(canonical_acuity_level=1, target_protocol=TriageProtocol.MTS)
    assert result.primary_protocol == TriageProtocol.MTS
    assert result.primary_output.level == "RED"
    assert "Schockraum" in result.primary_output.recommended_area

    # Check cross-protocol equivalencies
    assert "ESI" in result.equivalencies
    assert result.equivalencies["ESI"].level == 1
    assert "CTAS" in result.equivalencies
    assert result.equivalencies["CTAS"].level == 1
    assert "ATS" in result.equivalencies
    assert result.equivalencies["ATS"].level == 1
    assert "WHO_IITT" in result.equivalencies
    assert result.equivalencies["WHO_IITT"].level == "EMERGENCY"


def test_harmonize_level_2_emergent():
    # Canonical level 2 with ESI primary protocol
    result = harmonize_triage_acuity(canonical_acuity_level=2, target_protocol=TriageProtocol.ESI)
    assert result.primary_output.level == 2
    assert result.primary_output.target_time_minutes == 10

    # MTS equivalent must be ORANGE with 10 min target
    mts_equiv = result.equivalencies["MTS"]
    assert mts_equiv.level == "ORANGE"
    assert mts_equiv.target_time_minutes == 10


def test_unit_conversions_international():
    # 13.3 kPa ~ 100 mmHg
    mmhg = convert_pressure_kpa_to_mmhg(13.3)
    assert 99.0 <= mmhg <= 101.0

    # 102.2 F ~ 39.0 C (fever in US units)
    temp_c = convert_temperature_f_to_c(102.2)
    assert temp_c == 39.0

    # 5.5 mmol/L ~ 99.1 mg/dL (normal blood glucose)
    glucose_mgdl = convert_glucose_mmol_to_mgdl(5.5)
    assert 98.0 <= glucose_mgdl <= 100.0

