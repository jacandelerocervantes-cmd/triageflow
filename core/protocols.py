"""
Universal Triage Protocol Harmonizer and Cross-System Adapter.
Enables seamless scaling across global triage frameworks:
- ESI (Emergency Severity Index - USA, International)
- MTS (Manchester Triage System - Germany/Bavaria, UK, EU, Brazil)
- CTAS (Canadian Triage and Acuity Scale - Canada)
- ATS (Australasian Triage Scale - Australia, New Zealand)
- WHO-IITT (WHO Interagency Integrated Triage Tool - Global Health)
All variables and calculations strictly in English.
"""

from enum import Enum
from typing import Any, Dict

from pydantic import BaseModel


class TriageProtocol(str, Enum):
    ESI = "ESI"
    MTS = "MTS"
    CTAS = "CTAS"
    ATS = "ATS"
    WHO_IITT = "WHO_IITT"


class ProtocolOutput(BaseModel):
    protocol: TriageProtocol
    level: int | str
    display_name: str
    color_hex: str
    target_time_minutes: int
    recommended_area: str


class HarmonizedTriageResult(BaseModel):
    primary_protocol: TriageProtocol
    primary_output: ProtocolOutput
    equivalencies: Dict[str, ProtocolOutput]


# Cross-Protocol Canonical Mapping Database
PROTOCOL_MAPPINGS: Dict[int, Dict[TriageProtocol, Dict[str, Any]]] = {
    1: {
        TriageProtocol.ESI: {
            "level": 1,
            "display_name": "ESI-1 Immediate Resuscitation",
            "color_hex": "#DC2626",
            "target_time_minutes": 0,
            "recommended_area": "Resuscitation Bay / Shock Room"
        },
        TriageProtocol.MTS: {
            "level": "RED",
            "display_name": "MTS Rot (Sofort)",
            "color_hex": "#DC2626",
            "target_time_minutes": 0,
            "recommended_area": "Schockraum"
        },
        TriageProtocol.CTAS: {
            "level": 1,
            "display_name": "CTAS Level 1 (Resuscitation)",
            "color_hex": "#DC2626",
            "target_time_minutes": 0,
            "recommended_area": "Resuscitation Room"
        },
        TriageProtocol.ATS: {
            "level": 1,
            "display_name": "ATS Category 1 (Resuscitation)",
            "color_hex": "#DC2626",
            "target_time_minutes": 0,
            "recommended_area": "Resuscitation Bay"
        },
        TriageProtocol.WHO_IITT: {
            "level": "EMERGENCY",
            "display_name": "WHO Emergency (Immediate)",
            "color_hex": "#DC2626",
            "target_time_minutes": 0,
            "recommended_area": "Emergency Resuscitation Area"
        },
    },
    2: {
        TriageProtocol.ESI: {
            "level": 2,
            "display_name": "ESI-2 Emergent",
            "color_hex": "#EA580C",
            "target_time_minutes": 10,
            "recommended_area": "Monitored Acute Bed"
        },
        TriageProtocol.MTS: {
            "level": "ORANGE",
            "display_name": "MTS Orange (Sehr Dringend)",
            "color_hex": "#EA580C",
            "target_time_minutes": 10,
            "recommended_area": "Überwachungsbereich / Akutbett"
        },
        TriageProtocol.CTAS: {
            "level": 2,
            "display_name": "CTAS Level 2 (Emergent)",
            "color_hex": "#EA580C",
            "target_time_minutes": 15,
            "recommended_area": "Acute Care Bed"
        },
        TriageProtocol.ATS: {
            "level": 2,
            "display_name": "ATS Category 2 (Emergency)",
            "color_hex": "#EA580C",
            "target_time_minutes": 10,
            "recommended_area": "Acute Assessment Bay"
        },
        TriageProtocol.WHO_IITT: {
            "level": "PRIORITY_1",
            "display_name": "WHO Priority 1 (Very Urgent)",
            "color_hex": "#EA580C",
            "target_time_minutes": 15,
            "recommended_area": "Priority Examination Area"
        },
    },
    3: {
        TriageProtocol.ESI: {
            "level": 3,
            "display_name": "ESI-3 Urgent",
            "color_hex": "#CA8A04",
            "target_time_minutes": 60,
            "recommended_area": "Observation & Diagnostic Workup"
        },
        TriageProtocol.MTS: {
            "level": "YELLOW",
            "display_name": "MTS Gelb (Dringend)",
            "color_hex": "#CA8A04",
            "target_time_minutes": 30,
            "recommended_area": "Allgemeine Behandlungszone"
        },
        TriageProtocol.CTAS: {
            "level": 3,
            "display_name": "CTAS Level 3 (Urgent)",
            "color_hex": "#CA8A04",
            "target_time_minutes": 30,
            "recommended_area": "Sub-acute Bed"
        },
        TriageProtocol.ATS: {
            "level": 3,
            "display_name": "ATS Category 3 (Urgent)",
            "color_hex": "#CA8A04",
            "target_time_minutes": 30,
            "recommended_area": "General Treatment Area"
        },
        TriageProtocol.WHO_IITT: {
            "level": "PRIORITY_2",
            "display_name": "WHO Priority 2 (Urgent)",
            "color_hex": "#CA8A04",
            "target_time_minutes": 60,
            "recommended_area": "Priority Care Room"
        },
    },
    4: {
        TriageProtocol.ESI: {
            "level": 4,
            "display_name": "ESI-4 Less Urgent",
            "color_hex": "#16A34A",
            "target_time_minutes": 120,
            "recommended_area": "Fast Track / Minor Injuries"
        },
        TriageProtocol.MTS: {
            "level": "GREEN",
            "display_name": "MTS Grün (Normal)",
            "color_hex": "#16A34A",
            "target_time_minutes": 90,
            "recommended_area": "Ambulante Notfallpraxis / Fast Track"
        },
        TriageProtocol.CTAS: {
            "level": 4,
            "display_name": "CTAS Level 4 (Less Urgent)",
            "color_hex": "#16A34A",
            "target_time_minutes": 60,
            "recommended_area": "Minor Treatment Area"
        },
        TriageProtocol.ATS: {
            "level": 4,
            "display_name": "ATS Category 4 (Semi-urgent)",
            "color_hex": "#16A34A",
            "target_time_minutes": 60,
            "recommended_area": "Consultation Room"
        },
        TriageProtocol.WHO_IITT: {
            "level": "NON_URGENT",
            "display_name": "WHO Queue (Non-Urgent)",
            "color_hex": "#16A34A",
            "target_time_minutes": 120,
            "recommended_area": "General Outpatient Queue"
        },
    },
    5: {
        TriageProtocol.ESI: {
            "level": 5,
            "display_name": "ESI-5 Non-Urgent",
            "color_hex": "#2563EB",
            "target_time_minutes": 240,
            "recommended_area": "Primary Care / Outpatient Clinic"
        },
        TriageProtocol.MTS: {
            "level": "BLUE",
            "display_name": "MTS Blau (Nicht Dringend)",
            "color_hex": "#2563EB",
            "target_time_minutes": 120,
            "recommended_area": "KV-Notfallpraxis / Hausarzt"
        },
        TriageProtocol.CTAS: {
            "level": 5,
            "display_name": "CTAS Level 5 (Non-Urgent)",
            "color_hex": "#2563EB",
            "target_time_minutes": 120,
            "recommended_area": "Waiting Area / Primary Care"
        },
        TriageProtocol.ATS: {
            "level": 5,
            "display_name": "ATS Category 5 (Non-urgent)",
            "color_hex": "#2563EB",
            "target_time_minutes": 120,
            "recommended_area": "Outpatient Waiting Area"
        },
        TriageProtocol.WHO_IITT: {
            "level": "NON_URGENT",
            "display_name": "WHO Queue (Routine Care)",
            "color_hex": "#2563EB",
            "target_time_minutes": 240,
            "recommended_area": "Primary Care Consultation"
        },
    },
}


def harmonize_triage_acuity(
    canonical_acuity_level: int,
    target_protocol: TriageProtocol = TriageProtocol.ESI
) -> HarmonizedTriageResult:
    """
    Takes a canonical physiological acuity level (1 to 5) and returns the full
    harmonized classification mapped across ESI, MTS, CTAS, ATS, and WHO protocols.
    """
    level = max(1, min(5, canonical_acuity_level))
    protocol_entries = PROTOCOL_MAPPINGS[level]

    primary_data = protocol_entries[target_protocol]
    primary_output = ProtocolOutput(
        protocol=target_protocol,
        level=primary_data["level"],
        display_name=primary_data["display_name"],
        color_hex=primary_data["color_hex"],
        target_time_minutes=primary_data["target_time_minutes"],
        recommended_area=primary_data["recommended_area"],
    )

    equivalencies: Dict[str, ProtocolOutput] = {}
    for proto, data in protocol_entries.items():
        if proto != target_protocol:
            equivalencies[proto.value] = ProtocolOutput(
                protocol=proto,
                level=data["level"],
                display_name=data["display_name"],
                color_hex=data["color_hex"],
                target_time_minutes=data["target_time_minutes"],
                recommended_area=data["recommended_area"],
            )

    return HarmonizedTriageResult(
        primary_protocol=target_protocol,
        primary_output=primary_output,
        equivalencies=equivalencies,
    )


# Clinical Unit Conversion Utilities for Global Deployment
def convert_pressure_kpa_to_mmhg(pressure_kpa: float) -> float:
    """Converts blood pressure from kPa (used in parts of Europe/China) to mmHg."""
    return round(pressure_kpa * 7.50062, 1)


def convert_temperature_f_to_c(temp_fahrenheit: float) -> float:
    """Converts body temperature from Fahrenheit (USA) to Celsius."""
    return round((temp_fahrenheit - 32.0) * 5.0 / 9.0, 1)


def convert_glucose_mmol_to_mgdl(glucose_mmol: float) -> float:
    """Converts blood glucose from mmol/L (UK, Canada, Europe) to mg/dL (USA, Germany)."""
    return round(glucose_mmol * 18.0182, 1)


def get_protocol_display(esi_level: int, protocol: str = "ESI") -> Dict[str, Any]:
    """
    Returns display metadata (level, display_name, color_hex, target_time_minutes, recommended_area)
    for a given ESI acuity level (1-5) and target protocol string (ESI, MTS, CTAS, ATS, WHO_IITT).
    """
    proto_key = protocol.strip().upper()
    # Normalize common abbreviations
    if proto_key.startswith("MTS"):
        target_proto = TriageProtocol.MTS
    elif proto_key.startswith("CTAS"):
        target_proto = TriageProtocol.CTAS
    elif proto_key.startswith("ATS"):
        target_proto = TriageProtocol.ATS
    elif proto_key.startswith("WHO"):
        target_proto = TriageProtocol.WHO_IITT
    else:
        target_proto = TriageProtocol.ESI

    level = max(1, min(5, esi_level))
    return PROTOCOL_MAPPINGS[level][target_proto]


