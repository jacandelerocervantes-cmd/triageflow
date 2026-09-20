"""Clinical dictation parser for hands-free nurse voice intake.

Extracts vital signs and chief complaints from natural language speech transcripts
across English, German, and Spanish.
"""
import re
from typing import Any, Dict

SENTINEL_PATTERNS = [
    r"(?:crushing chest pain|severe chest pain|chest pain|chest tightness)",
    r"(?:dolor tor[aá]cico opresivo|dolor tor[aá]cico|opresi[oó]n tor[aá]cica|infarto)",
    r"(?:brustschmerzen|dr[uü]ckende brustschmerzen|herzinfarkt)",
    r"(?:respiratory distress|shortness of breath|dyspnea|stridor|asthma)",
    r"(?:dificultad respiratoria|disnea|falta de aire|estridor|asfixia)",
    r"(?:atemnot|dyspnoe|kehlkopfschwellung|stridor)",
    r"(?:stroke|acute stroke|facial droop|slurred speech|hemiparesis|aphasia)",
    r"(?:ictus|ictus agudo|asimetr[ií]a facial|p[eé]rdida de fuerza|afasia)",
    r"(?:schlaganfall|gesichtsl[aä]hmung|halbseitenl[aä]hmung|sprachst[oö]rung)",
    r"(?:anaphylaxis|anafilaxia|allergic reaction|reacci[oó]n al[eé]rgica)",
    r"(?:cardiac arrest|paro card[ií]aco|herzstillstand|unresponsive|inconsciente|bewusstlos)",
    r"(?:abdominal pain|dolor abdominal|bauchschmerzen|severe headache|cefalea intensa)",
    r"(?:fever|fiebre|hohes fieber|sepsis|fracture|fractura|knochenbruch)",
]


def parse_hands_free_nurse_dictation(speech_transcript: str) -> Dict[str, Any]:
    """Parses hands-free spoken nurse dictations into structured clinical parameters.

    Extracts both physiological vital signs and clinical chief complaints/symptoms.
    Example input: "Patient Weber, 64 years old, chest pain, BP 140 over 90, pulse 115, saturation 92 percent"
    """
    parsed_data: Dict[str, Any] = {
        "raw_transcript": speech_transcript,
        "extracted_vitals": {},
        "extracted_complaint": None,
        "chief_complaint": None,
    }

    text = speech_transcript.lower()

    # Blood pressure regex (e.g. "140 over 90" or "140/90")
    bp_match = re.search(r"(\d{2,3})\s*(?:over|/)\s*(\d{2,3})", text)
    if bp_match:
        parsed_data["extracted_vitals"]["systolic_bp"] = float(bp_match.group(1))
        parsed_data["extracted_vitals"]["diastolic_bp"] = float(bp_match.group(2))

    # Heart rate / pulse regex
    hr_match = re.search(r"(?:pulse|heart rate|puls|herzfrequenz)\s*(?:is|of|von)?\s*(\d{2,3})", text)
    if hr_match:
        parsed_data["extracted_vitals"]["heart_rate"] = float(hr_match.group(1))

    # SpO2 / Saturation regex
    spo2_match = re.search(r"(?:saturation|spo2|sauerstoffsättigung)\s*(?:is|of|von)?\s*(\d{2,3})", text)
    if spo2_match:
        parsed_data["extracted_vitals"]["spo2"] = float(spo2_match.group(1))

    # Respiratory rate regex
    rr_match = re.search(r"(?:respiratory rate|breathing rate|atemfrequenz|rr)\s*(?:is|of|von)?\s*(\d{1,2})", text)
    if rr_match:
        parsed_data["extracted_vitals"]["respiratory_rate"] = float(rr_match.group(1))

    # Temperature regex
    temp_match = re.search(r"(?:temperature|temp|temperatur)\s*(?:is|of|von)?\s*(\d{2}(?:\.\d)?)", text)
    if temp_match:
        parsed_data["extracted_vitals"]["temperature_c"] = float(temp_match.group(1))

    # Age regex
    age_match = re.search(r"(\d{1,3})\s*(?:years old|jahre alt|yo|años|anos)", text)
    if age_match:
        parsed_data["extracted_vitals"]["age"] = int(age_match.group(1))

    # Chief complaint / symptom extraction
    extracted_complaint = None

    for pattern in SENTINEL_PATTERNS:
        match = re.search(pattern, text)
        if match:
            extracted_complaint = match.group(0).strip()
            break

    # If no explicit sentinel match, attempt delimiter-based extraction
    if not extracted_complaint:
        delim_match = re.search(
            r"(?:complaint|complaining of|presenting with|klagt [uü]ber|beschwerden|motivo|con dolor|presenta):?\s*([^,;.]+)",
            text,
        )
        if delim_match:
            extracted_complaint = delim_match.group(1).strip()

    # If still none, isolate non-vital narrative clauses
    if not extracted_complaint:
        clauses = [c.strip() for c in speech_transcript.split(",") if len(c.strip()) > 3]
        for clause in clauses:
            cl_low = clause.lower()
            is_vital_clause = any(k in cl_low for k in [
                "bp", "over", "/", "pulse", "puls", "saturation", "spo2", "breathing",
                "rate", "temp", "years old", "jahre alt", "yo", "patient", "child", "niño", "kind"
            ])
            if not is_vital_clause:
                extracted_complaint = clause
                break

    # Fallback to sanitized narrative snippet rather than generic benign string
    final_complaint = extracted_complaint or speech_transcript.strip()
    parsed_data["extracted_complaint"] = final_complaint
    parsed_data["chief_complaint"] = final_complaint

    return parsed_data

