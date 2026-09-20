"""Advanced ElevenLabs Clinical Voice AI Engine for Emergency Department Triage.

Features:
1. Multi-Persona Voice Modulation (Critical Emergency vs Clinical Briefing vs Patient Reassurance).
2. Ultra-Low Latency Audio Streaming (Chunked transfer encoding).
3. Hands-Free Nurse Voice Intake & Transcription Parsing.
4. Multilingual Empathic Patient Communications.
All variables and functions strictly in English.
"""
import logging
import os
from enum import Enum
from typing import Any, Dict, Generator, Optional

import httpx

from services.voice_parser import parse_hands_free_nurse_dictation

logger = logging.getLogger(__name__)


class VoicePersona(str, Enum):
    CRITICAL_RESUSCITATION = "CRITICAL_RESUSCITATION"  # Sharp, authoritative, rapid (Schockraum alarm)
    CLINICAL_BRIEFING = "CLINICAL_BRIEFING"            # Professional, neutral, fast cadence for nurses
    PATIENT_REASSURANCE = "PATIENT_REASSURANCE"        # Warm, calming, empathetic for waiting room / intake


# Voice settings tuned for clinical contexts
PERSONA_CONFIGS: Dict[VoicePersona, Dict[str, Any]] = {
    VoicePersona.CRITICAL_RESUSCITATION: {
        "stability": 0.40,
        "similarity_boost": 0.90,
        "style": 0.30,
        "use_speaker_boost": True,
    },
    VoicePersona.CLINICAL_BRIEFING: {
        "stability": 0.70,
        "similarity_boost": 0.80,
        "style": 0.05,
        "use_speaker_boost": True,
    },
    VoicePersona.PATIENT_REASSURANCE: {
        "stability": 0.85,
        "similarity_boost": 0.75,
        "style": 0.00,
        "use_speaker_boost": False,
    },
}

# Configured Voice IDs (customizable via environment)
DEFAULT_VOICES: Dict[VoicePersona, str] = {
    VoicePersona.CRITICAL_RESUSCITATION: os.getenv("ELEVENLABS_CRITICAL_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"),
    VoicePersona.CLINICAL_BRIEFING: os.getenv("ELEVENLABS_BRIEFING_VOICE_ID", "AZnzlk1XvdvUeBnXmlld"),
    VoicePersona.PATIENT_REASSURANCE: os.getenv("ELEVENLABS_PATIENT_VOICE_ID", "EXAVITQu4vr4xnSDxMaL"),
}


class AdvancedElevenLabsClient:
    """Advanced ElevenLabs Client for Emergency Department Voice Operations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: str = "eleven_multilingual_v2",
        timeout_seconds: float = 12.0,
    ):
        self.api_key = api_key or os.getenv("ELEVENLABS_API_KEY")
        self.model_id = model_id
        self.base_url = "https://api.elevenlabs.io/v1/text-to-speech"
        self.timeout_seconds = timeout_seconds

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and len(self.api_key.strip()) > 5)

    @property
    def voice_id(self) -> str:
        return DEFAULT_VOICES[VoicePersona.CLINICAL_BRIEFING]

    def select_persona_for_triage(self, esi_level: int, audience: str = "nurse") -> VoicePersona:
        """Dynamically selects the vocal persona based on acuity level and target audience."""
        if audience == "patient":
            return VoicePersona.PATIENT_REASSURANCE
        if esi_level == 1:
            return VoicePersona.CRITICAL_RESUSCITATION
        return VoicePersona.CLINICAL_BRIEFING

    def build_triage_alert_message(
        self,
        patient_id: str,
        esi_level: int,
        chief_complaint: str,
        recommended_action: str,
        language: str = "en",
    ) -> str:
        """Creates a structured, concise auditory alert text for emergency department nurses."""
        if language == "de":
            if esi_level == 1:
                return (
                    f"Achtung: Patient {patient_id}. ESI Stufe 1, Reanimation erforderlich. "
                    f"Symptom: {chief_complaint}. Sofortiges Schockraum-Team aktivieren."
                )
            if esi_level == 2:
                return (
                    f"Dringende Meldung: Patient {patient_id}. ESI Stufe 2, Notfall. "
                    f"Symptom: {chief_complaint}. Ärztliche Zuweisung in unter zehn Minuten erforderlich."
                )
            return f"Triage-Aktualisierung: Patient {patient_id} als ESI Stufe {esi_level} eingestuft. {recommended_action}"

        if esi_level == 1:
            return (
                f"Attention: Patient {patient_id}. ESI Level 1, immediate resuscitation required. "
                f"Presentation: {chief_complaint}. Activate resuscitation bay team immediately."
            )
        if esi_level == 2:
            return (
                f"Urgent alert: Patient {patient_id}. ESI Level 2, emergent priority. "
                f"Presentation: {chief_complaint}. Clinical review required in under 10 minutes."
            )

        return f"Triage update: Patient {patient_id} categorized as ESI Level {esi_level}. {recommended_action}"

    def generate_audio_alert(self, text: str, persona: Optional[VoicePersona] = None) -> Optional[bytes]:
        """Convenience alias for speech synthesis using selected or default persona."""
        chosen_persona = persona or VoicePersona.CLINICAL_BRIEFING
        return self.synthesize_speech(text, persona=chosen_persona)

    def synthesize_speech(
        self,
        text: str,
        persona: VoicePersona = VoicePersona.CLINICAL_BRIEFING,
        voice_id: Optional[str] = None,
    ) -> Optional[bytes]:
        """Synthesizes complete MP3 audio with targeted prosody modulation."""
        if not self.is_configured or not self.api_key:
            logger.info("ElevenLabs API key is unconfigured. Skipping audio synthesis.")
            return None

        api_key: str = self.api_key
        target_voice = voice_id or DEFAULT_VOICES.get(persona, DEFAULT_VOICES[VoicePersona.CLINICAL_BRIEFING])
        url = f"{self.base_url}/{target_voice}"
        headers: Dict[str, str] = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": PERSONA_CONFIGS.get(persona, PERSONA_CONFIGS[VoicePersona.CLINICAL_BRIEFING]),
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, headers=headers, json=payload)
                if response.status_code == 200:
                    return response.content
                logger.warning(f"ElevenLabs TTS returned status {response.status_code}: {response.text}")
        except Exception as error:
            logger.error(f"ElevenLabs synthesis failed: {error}")

        return None

    def stream_speech(
        self,
        text: str,
        persona: VoicePersona = VoicePersona.CRITICAL_RESUSCITATION,
        voice_id: Optional[str] = None,
    ) -> Generator[bytes, None, None]:
        """Ultra-low latency streaming generator yielding audio chunks as they arrive.

        Enables sub-250ms time-to-first-sound in emergency alerts.
        """
        if not self.is_configured or not self.api_key:
            return

        api_key: str = self.api_key
        target_voice = voice_id or DEFAULT_VOICES.get(persona, DEFAULT_VOICES[VoicePersona.CRITICAL_RESUSCITATION])
        url = f"{self.base_url}/{target_voice}/stream"
        headers: Dict[str, str] = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/mpeg",
        }
        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": PERSONA_CONFIGS.get(persona, PERSONA_CONFIGS[VoicePersona.CRITICAL_RESUSCITATION]),
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                with client.stream("POST", url, headers=headers, json=payload) as stream_response:
                    if stream_response.status_code == 200:
                        for chunk in stream_response.iter_bytes(chunk_size=1024):
                            yield chunk
                    else:
                        logger.warning(f"ElevenLabs streaming returned status {stream_response.status_code}")
        except Exception as error:
            logger.error(f"ElevenLabs streaming failed: {error}")

    def parse_hands_free_nurse_dictation(self, speech_transcript: str) -> Dict[str, Any]:
        """Parses hands-free spoken nurse dictations into structured clinical parameters."""
        return parse_hands_free_nurse_dictation(speech_transcript)

    def isolate_audio(self, audio_bytes: bytes) -> Optional[bytes]:
        """Removes emergency department ambient background noise from microphone audio."""
        if not self.is_configured or not self.api_key:
            logger.info("ElevenLabs API key is unconfigured. Returning raw audio.")
            return audio_bytes

        api_key: str = self.api_key
        url = "https://api.elevenlabs.io/v1/audio-isolation"
        headers: Dict[str, str] = {
            "xi-api-key": api_key,
        }
        files = {
            "audio": ("input.mp3", audio_bytes, "audio/mpeg"),
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.post(url, headers=headers, files=files)
                if response.status_code == 200:
                    return response.content
                logger.warning(f"ElevenLabs audio isolation returned status {response.status_code}: {response.text}")
        except Exception as error:
            logger.error(f"ElevenLabs audio isolation failed: {error}")

        return audio_bytes

    def build_patient_reassurance_message(
        self,
        esi_level: int,
        estimated_wait_minutes: int,
        language: str = "en",
    ) -> str:
        """Creates an empathetic, clinically sound message for patients in waiting areas."""
        reassurance_templates = {
            "de": (
                "Guten Tag. Ihre Vitalwerte wurden erfasst und Sie sind sicher in unserem Notaufnahme-System registriert. "
                f"Ihre Dringlichkeitseinstufung ist Stufe {esi_level}. "
                "Die Wartezeit und Behandlung erfolgt streng nach medizinischer Dringlichkeit und nicht nach Ankunftszeit. "
                "Sollten sich Ihre Beschwerden verstärken, Atemnot, Schwindel oder stärkere Schmerzen auftreten, "
                "informieren Sie bitte sofort das Pflegepersonal am Triagetresen zur sofortigen Neueinschätzung."
            ),
            "en": (
                "Hello. Your vital signs have been securely recorded in our emergency triage system. "
                f"Your clinical priority is Category {esi_level}. "
                "Medical attention is prioritized strictly by clinical urgency rather than arrival time. "
                "Important: If your symptoms worsen at any moment, or if you experience increased pain, shortness of breath, "
                "or dizziness, please notify the triage nursing desk immediately for urgent re-evaluation."
            ),
            "es": (
                "Hola. Sus signos vitales han sido registrados en nuestro sistema de triaje de urgencias. "
                f"Su nivel de prioridad asignado es Categoría {esi_level}. "
                "La atención médica se prioriza estrictamente por gravedad y urgencia clínica, no por orden de llegada. "
                "Aviso importante: Si en cualquier momento siente mayor dolor, dificultad para respirar, mareo o cualquier empeoramiento, "
                "acuda de inmediato al mostrador de enfermería para una reevaluación urgente."
            ),
            "tr": (
                "Merhaba. Yaşamsal bulgularınız acil servis sistemimize güvenle kaydedildi. "
                f"Öncelik dereceniz Kategori {esi_level}. "
                "Tedavi sırası başvuru zamanına göre değil, tıbbi aciliyet ve hayati risk durumuna göre belirlenir. "
                "Önemli uyarı: Kendinizi daha kötü hissederseniz, ağrınız artarsa veya nefes darlığı yaşarsanız, "
                "lütfen derhal triyaj hemşiresine bildiriniz."
            ),
            "uk": (
                "Доброго дня. Ваші життєві показники успішно зареєстровані в системі невідкладної допомоги. "
                f"Ваша категорія терміновості — {esi_level}. "
                "Черговість огляду визначається виключно тяжкістю медичного стану, а не часом прибуття. "
                "Важливо: якщо ваше самопочуття погіршиться, з'явиться біль у грудях чи задишка, "
                "негайно зверніться до медичного персоналу на посаді сортування."
            ),
            "ar": (
                "مرحباً. تم تسجيل علاماتك الحيوية بنجاح في نظام طوارئ المستشفى. "
                f"مستوى الأولوية الخاص بك هو الفئة {esi_level}. "
                "يتم ترتيب أولوية العلاج وفقاً للحالات الطبية الأكثر حرجاً وليس بأسبقية الحضور. "
                "تنبيه هام: إذا شعرت بأي تدهور في حالتك أو زيادة في الألم أو ضيق في التنفس، "
                "يرجى إبلاغ مكتب التمريض فوراً لإعادة التقييم الطبي العاجل."
            ),
        }
        return reassurance_templates.get(language, reassurance_templates["en"])

    def get_conversational_agent_manifest(self, language: str = "de") -> Dict[str, Any]:
        """Exports complete manifest and schema for ElevenLabs Conversational AI Agent."""
        return {
            "agent_name": "Emergency Clinical Triage Assistant",
            "language": language,
            "voice_settings": PERSONA_CONFIGS[VoicePersona.PATIENT_REASSURANCE],
            "first_message": (
                "Willkommen in der Notaufnahme. Ich helfe Ihnen bei der Ersteinschätzung Ihrer Beschwerden. "
                "Was führt Sie heute zu uns?" if language == "de" else
                "Welcome to the emergency department intake. I will assist with your initial assessment. "
                "What brings you to the emergency room today?"
            ),
            "system_prompt": (
                "You are an empathetic, clinical triage intake assistant for emergency departments. "
                "Guide the patient through chief complaint identification, symptom onset, pain intensity (0-10), "
                "and red flag screening (chest pain, dyspnea, stroke signs, severe hemorrhage). "
                "Never diagnose. Extract vitals and pass them to the deterministic EBM evaluation pipeline."
            ),
            "tools": [
                {
                    "name": "record_vitals",
                    "description": "Records patient vital signs into HL7 FHIR Observation format",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "heart_rate": {"type": "number", "description": "Heart rate in bpm"},
                            "systolic_bp": {"type": "number", "description": "Systolic blood pressure in mmHg"},
                            "diastolic_bp": {"type": "number", "description": "Diastolic blood pressure in mmHg"},
                            "spo2": {"type": "number", "description": "Oxygen saturation in percent"},
                            "respiratory_rate": {"type": "number", "description": "Breathing rate in breaths/min"},
                            "pain_score": {"type": "number", "description": "Pain scale from 0 to 10"},
                        },
                        "required": ["heart_rate", "systolic_bp", "spo2"],
                    },
                },
                {
                    "name": "trigger_emergency_resuscitation",
                    "description": "Immediately summons the Schockraum trauma team for ESI-1 critical presentations",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "reason": {"type": "string", "description": "Clinical justification (e.g. cardiac arrest, unresponsive)"},
                        },
                        "required": ["reason"],
                    },
                },
            ],
        }


# Backward compatibility alias
ElevenLabsClient = AdvancedElevenLabsClient
