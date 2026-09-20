"""
Clinical Capture and Minimum Data Set (MDS) Package.
Implements Phase 1 Clinical Safety Case contracts, fail-closed validators,
and state machine evaluation.
"""
from core.clinical_capture.deduplication import (
    FailClosedDeduplicationRepository,
    IDeduplicationRepository,
)
from core.clinical_capture.encounter_verifier import (
    EncounterVerificationResult,
    EncounterVerificationStatus,
    FailClosedEncounterVerifier,
    IEncounterVerifier,
)
from core.clinical_capture.indices_contract import (
    ClinicalIndicesAvailabilityContract,
    IndexAvailabilityResult,
    IndexAvailabilityStatus,
)
from core.clinical_capture.models import (
    AVPULevel,
    CaptureSource,
    ClinicalCaptureMDS,
    ConsciousnessObservation,
    PainScoreObservation,
    SupplementalOxygenObservation,
    SupplementalOxygenType,
    VitalObservation,
    VitalSignQuality,
    freeze_deep,
)
from core.clinical_capture.policy import (
    IClinicalSafetyPolicy,
    PolicyApprovalStatus,
    UnapprovedDraftSafetyPolicy,
)
from core.clinical_capture.states import (
    TriageEligibilityResult,
    TriageEligibilityState,
)
from core.clinical_capture.validators import (
    evaluate_clinical_capture_mds,
    validate_timestamp_temporal,
    validate_vital_observation,
)

__all__ = [
    "VitalSignQuality",
    "CaptureSource",
    "AVPULevel",
    "SupplementalOxygenType",
    "VitalObservation",
    "ConsciousnessObservation",
    "SupplementalOxygenObservation",
    "PainScoreObservation",
    "ClinicalCaptureMDS",
    "freeze_deep",
    "EncounterVerificationStatus",
    "EncounterVerificationResult",
    "IEncounterVerifier",
    "FailClosedEncounterVerifier",
    "IDeduplicationRepository",
    "FailClosedDeduplicationRepository",
    "PolicyApprovalStatus",
    "IClinicalSafetyPolicy",
    "UnapprovedDraftSafetyPolicy",
    "TriageEligibilityState",
    "TriageEligibilityResult",
    "validate_vital_observation",
    "validate_timestamp_temporal",
    "evaluate_clinical_capture_mds",
    "IndexAvailabilityStatus",
    "IndexAvailabilityResult",
    "ClinicalIndicesAvailabilityContract",
]
