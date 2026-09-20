"""
Optional External Dependency Contracts and Offline Fail-Safe Adapters.
Defines interfaces for voice transcription, narrative generation, voice synthesis,
linguistic services, and remote integrations without network calls or third-party SDKs.
"""
from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional

from core.clinical_resilience.events import DependencyType, TechnicalReasonCode


class DependencyHealthStatus(str, Enum):
    """Health and responsiveness status for external services."""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    AUTH_ERROR = "auth_error"
    MALFORMED_RESPONSE = "malformed_response"


class DependencyClassification(str, Enum):
    """Classification of system dependencies."""
    OPTIONAL_EXTERNAL = "optional_external"


class IOptionalExternalDependency(ABC):
    """Abstract interface for optional external service integrations."""

    @property
    @abstractmethod
    def dependency_name(self) -> str:
        """Sanitized unique name of the external dependency."""
        pass

    @property
    @abstractmethod
    def dependency_type(self) -> DependencyType:
        """Standardized classification of the dependency."""
        pass

    @property
    def classification(self) -> DependencyClassification:
        """Returns classification; always OPTIONAL_EXTERNAL."""
        return DependencyClassification.OPTIONAL_EXTERNAL

    @abstractmethod
    def check_health(self) -> DependencyHealthStatus:
        """Evaluates health status without performing unmanaged blocking calls."""
        pass

    @abstractmethod
    def get_last_reason_code(self) -> TechnicalReasonCode:
        """Returns the most recent sanitized technical reason code."""
        pass

    @property
    @abstractmethod
    def allows_local_continuation(self) -> bool:
        """True if the system can continue local workflow when dependency is degraded."""
        pass

    @property
    @abstractmethod
    def timeout_policy_seconds(self) -> Optional[float]:
        """Externally configured timeout in seconds. None if not applicable."""
        pass


class IVoiceTranscriptionAdapter(IOptionalExternalDependency, ABC):
    """Interface for optional voice transcription (Speech-to-Text)."""

    @property
    def dependency_type(self) -> DependencyType:
        return DependencyType.VOICE_TRANSCRIPTION


class INarrativeGenerationAdapter(IOptionalExternalDependency, ABC):
    """Interface for optional narrative translation/explanation generation."""

    @property
    def dependency_type(self) -> DependencyType:
        return DependencyType.NARRATIVE_GENERATION


class IVoiceSynthesisAdapter(IOptionalExternalDependency, ABC):
    """Interface for optional voice synthesis (Text-to-Speech)."""

    @property
    def dependency_type(self) -> DependencyType:
        return DependencyType.VOICE_SYNTHESIS


class ILinguisticServiceAdapter(IOptionalExternalDependency, ABC):
    """Interface for optional linguistic/translation services."""

    @property
    def dependency_type(self) -> DependencyType:
        return DependencyType.LINGUISTIC_SERVICE


class IRemoteIntegrationAdapter(IOptionalExternalDependency, ABC):
    """Interface for optional remote telemetry / upstream sync."""

    @property
    def dependency_type(self) -> DependencyType:
        return DependencyType.REMOTE_INTEGRATION


class DisabledVoiceTranscriptionAdapter(IVoiceTranscriptionAdapter):
    """Production offline default for voice transcription."""

    @property
    def dependency_name(self) -> str:
        return "voice_transcription_disabled"

    def check_health(self) -> DependencyHealthStatus:
        return DependencyHealthStatus.UNAVAILABLE

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return None


class DisabledNarrativeGenerationAdapter(INarrativeGenerationAdapter):
    """Production offline default for narrative generation."""

    @property
    def dependency_name(self) -> str:
        return "narrative_generation_disabled"

    def check_health(self) -> DependencyHealthStatus:
        return DependencyHealthStatus.UNAVAILABLE

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return None


class DisabledVoiceSynthesisAdapter(IVoiceSynthesisAdapter):
    """Production offline default for voice synthesis."""

    @property
    def dependency_name(self) -> str:
        return "voice_synthesis_disabled"

    def check_health(self) -> DependencyHealthStatus:
        return DependencyHealthStatus.UNAVAILABLE

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return None


class DisabledLinguisticServiceAdapter(ILinguisticServiceAdapter):
    """Production offline default for linguistic services."""

    @property
    def dependency_name(self) -> str:
        return "linguistic_service_disabled"

    def check_health(self) -> DependencyHealthStatus:
        return DependencyHealthStatus.UNAVAILABLE

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return None


class DisabledRemoteIntegrationAdapter(IRemoteIntegrationAdapter):
    """Production offline default for remote telemetry/sync."""

    @property
    def dependency_name(self) -> str:
        return "remote_integration_disabled"

    def check_health(self) -> DependencyHealthStatus:
        return DependencyHealthStatus.UNAVAILABLE

    def get_last_reason_code(self) -> TechnicalReasonCode:
        return TechnicalReasonCode.EXTERNAL_DEPENDENCY_UNAVAILABLE

    @property
    def allows_local_continuation(self) -> bool:
        return True

    @property
    def timeout_policy_seconds(self) -> Optional[float]:
        return None

