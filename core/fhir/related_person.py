"""
HL7 FHIR Release 5 RelatedPerson Resource for Clinical Triage.
Complies with HL7 FHIR R5 standard specifications for patient emergency contacts,
kinship representation, and legal guardians in emergency care.
All variables strictly in English.
"""
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from .observation import CodeableConcept, Coding
from .patient import HumanName


class RelatedPerson(BaseModel):
    """
    HL7 FHIR R5 RelatedPerson Resource.
    Information about a person that is involved in the care for a patient,
    such as family emergency contact, next of kin, or legal guardian.
    """
    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)
    resource_type: str = Field(
        default="RelatedPerson",
        alias="resourceType",
        serialization_alias="resourceType",
        frozen=True,
    )
    id: str = Field(description="Unique alfanumeric FHIR resource ID")
    active: bool = Field(default=True, description="Whether this related person's record is in active use")
    patient: Dict[str, str] = Field(description="FHIR Reference to the associated Patient (e.g. Patient/{id})")
    relationship: List[CodeableConcept] = Field(
        default_factory=list,
        description="The nature of the personal relationship between the patient and the related person",
    )
    name: List[HumanName] = Field(
        default_factory=list,
        description="A name associated with the person",
    )
    telecom: List[Dict[str, str]] = Field(
        default_factory=list,
        description="A contact detail for the person (e.g. phone, email)",
    )
    notified_at: Optional[str] = Field(
        default=None,
        description="ISO-8601 UTC timestamp recording when family was contacted regarding triage admission",
    )


def create_fhir_related_person(
    patient_id: str,
    name: str,
    relationship_code: str,
    phone: str,
    notified_at: Optional[str] = None,
    related_person_id: Optional[str] = None,
) -> RelatedPerson:
    """
    Factory helper that maps intake contact details into a compliant FHIR R5 RelatedPerson resource.
    """
    rp_id = related_person_id or f"RP-{patient_id}"

    # Split name into given and family
    parts = name.strip().split(" ", 1)
    given = [parts[0]] if parts else ["Emergency"]
    family = parts[1] if len(parts) > 1 else "Contact"

    return RelatedPerson(
        id=rp_id,
        patient={"reference": f"Patient/{patient_id}"},
        relationship=[
            CodeableConcept(
                coding=[
                    Coding(
                        system="http://terminology.hl7.org/CodeSystem/v3-RoleCode",
                        code=relationship_code.lower(),
                        display=relationship_code.capitalize(),
                    )
                ],
                text=relationship_code,
            )
        ],
        name=[HumanName(family=family, given=given)],
        telecom=[{"system": "phone", "value": phone, "use": "mobile"}],
        notified_at=notified_at,
    )

