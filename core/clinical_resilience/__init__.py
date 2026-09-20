"""
Clinical Resilience and Local Degradation Package.
Implements Phase 2 Clinical Safety Case contracts: local resilience core,
external dependency isolation, technical kill switch, and sanitized observability.
"""
from core.clinical_resilience.dependencies import (
    DependencyClassification,
    DependencyHealthStatus,
    DisabledLinguisticServiceAdapter,
    DisabledNarrativeGenerationAdapter,
    DisabledRemoteIntegrationAdapter,
    DisabledVoiceSynthesisAdapter,
    DisabledVoiceTranscriptionAdapter,
    ILinguisticServiceAdapter,
    INarrativeGenerationAdapter,
    IOptionalExternalDependency,
    IRemoteIntegrationAdapter,
    IVoiceSynthesisAdapter,
    IVoiceTranscriptionAdapter,
)
from core.clinical_resilience.engine import LocalResilienceEvaluator
from core.clinical_resilience.events import (
    STATIC_TECHNICAL_MESSAGES,
    AllowlistedEventMetadata,
    DependencyType,
    SanitizedTechnicalEvent,
    TechnicalReasonCode,
    TechnicalSeverity,
)
from core.clinical_resilience.infrastructure import (
    FailClosedLocalAuthenticationHealth,
    FailClosedLocalPersistenceHealth,
    ILocalAuthenticationHealth,
    ILocalPersistenceHealth,
    InfrastructureHealthState,
)
from core.clinical_resilience.kill_switch import (
    FailClosedKillSwitchAuthority,
    IKillSwitchAuthority,
    KillSwitchAuditMetadata,
    KillSwitchStatus,
)
from core.clinical_resilience.states import (
    ResilienceEvaluationResult,
    ResilienceTechnicalEvidence,
    ResilienceTechnicalState,
)

__all__ = [
    "AllowlistedEventMetadata",
    "DependencyClassification",
    "DependencyHealthStatus",
    "DependencyType",
    "DisabledLinguisticServiceAdapter",
    "DisabledNarrativeGenerationAdapter",
    "DisabledRemoteIntegrationAdapter",
    "DisabledVoiceSynthesisAdapter",
    "DisabledVoiceTranscriptionAdapter",
    "FailClosedKillSwitchAuthority",
    "FailClosedLocalAuthenticationHealth",
    "FailClosedLocalPersistenceHealth",
    "IKillSwitchAuthority",
    "ILinguisticServiceAdapter",
    "ILocalAuthenticationHealth",
    "ILocalPersistenceHealth",
    "INarrativeGenerationAdapter",
    "IOptionalExternalDependency",
    "IRemoteIntegrationAdapter",
    "IVoiceSynthesisAdapter",
    "IVoiceTranscriptionAdapter",
    "InfrastructureHealthState",
    "KillSwitchAuditMetadata",
    "KillSwitchStatus",
    "LocalResilienceEvaluator",
    "ResilienceEvaluationResult",
    "ResilienceTechnicalEvidence",
    "ResilienceTechnicalState",
    "STATIC_TECHNICAL_MESSAGES",
    "SanitizedTechnicalEvent",
    "TechnicalReasonCode",
    "TechnicalSeverity",
]

