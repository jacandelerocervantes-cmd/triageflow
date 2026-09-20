"""
External clinical AI services module (Featherless.ai and ElevenLabs).
"""
from .elevenlabs_service import AdvancedElevenLabsClient, VoicePersona
from .featherless_service import FeatherlessClient

# Backward compatibility alias
ElevenLabsClient = AdvancedElevenLabsClient

__all__ = ["FeatherlessClient", "AdvancedElevenLabsClient", "ElevenLabsClient", "VoicePersona"]
