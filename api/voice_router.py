"""FastAPI Router for Voice and External Integrations (ElevenLabs & Featherless).

Enforces mandatory authentication on clinical voice operations (EU AI Act & GDPR Art. 9).
Zero-leakage public status endpoint.
"""

import uuid
from typing import Dict, Protocol

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response, StreamingResponse

from api.auth import AuthUser, get_current_user
from api.schemas import NurseVoiceIntakeRequest, PatientVoiceGuidanceRequest, TriageAssessmentRequest
from core.fhir import RiskAssessment
from services.elevenlabs_service import ElevenLabsClient, VoicePersona
from services.featherless_service import FeatherlessClient

router = APIRouter(tags=["Voice & Integrations"])

elevenlabs_client = ElevenLabsClient()


class ClinicalEvaluator(Protocol):
    """Typed clinical service boundary used by voice intake."""

    def __call__(
        self,
        request: TriageAssessmentRequest,
        *,
        current_user: AuthUser,
        featherless_client: FeatherlessClient,
    ) -> object:
        """Evaluate a verified intake request through the clinical service."""


def create_voice_router(
    assessment_db: Dict[str, RiskAssessment],
    clinical_evaluator: ClinicalEvaluator,
    featherless_client: FeatherlessClient,
) -> APIRouter:
    """Factory creating the voice and integrations APIRouter with injected database references."""

    @router.get("/api/v1/triage/voice-alert/{assessment_id}")
    def get_triage_voice_alert(
        assessment_id: str,
        language: str = "en",
        current_user: AuthUser = Depends(get_current_user),
    ):
        """Generates auditory clinical triage alert. Requires authenticated clinician."""
        if assessment_id not in assessment_db:
            raise HTTPException(status_code=404, detail="Assessment ID not found.")

        assessment = assessment_db[assessment_id]
        alert_message = elevenlabs_client.build_triage_alert_message(
            patient_id=assessment.subject_id,
            esi_level=assessment.prediction.esi_level,
            chief_complaint=assessment.prediction.clinical_rationale,
            recommended_action=assessment.prediction.recommended_action,
            language=language,
        )

        audio_bytes = elevenlabs_client.generate_audio_alert(alert_message)
        if audio_bytes:
            return Response(content=audio_bytes, media_type="audio/mpeg")

        return {
            "assessment_id": assessment_id,
            "patient_id": assessment.subject_id,
            "esi_level": assessment.prediction.esi_level,
            "alert_message": alert_message,
            "audio_available": False,
            "notice": "ElevenLabs API key is not configured. Returning textual voice alert briefing.",
        }

    @router.get("/api/v1/integrations/status")
    def get_integrations_status():
        """Public status endpoint for external integrations.

        Strictly sanitized: no base URLs, internal paths, voice IDs, keys, or credentials.
        """
        return {
            "featherless": {
                "configured": featherless_client.is_configured,
                "remote_enabled": featherless_client.remote_enabled,
                "model": featherless_client.model,
                "role": "Serverless Open-Source LLM Semantic Translator (temperature=0)",
                "local_fallback_available": True,
            },
            "elevenlabs": {
                "configured": elevenlabs_client.is_configured,
                "model_id": elevenlabs_client.model_id,
                "role": "Multilingual Clinical Voice Alert Synthesizer",
            },
        }

    @router.get("/api/v1/triage/voice-alert/{assessment_id}/stream")
    def stream_triage_voice_alert(
        assessment_id: str,
        language: str = "en",
        current_user: AuthUser = Depends(get_current_user),
    ):
        """Streams real-time audio triage briefing. Requires authenticated clinician."""
        if assessment_id not in assessment_db:
            raise HTTPException(status_code=404, detail="Assessment ID not found.")

        assessment = assessment_db[assessment_id]
        alert_message = elevenlabs_client.build_triage_alert_message(
            patient_id=assessment.subject_id,
            esi_level=assessment.prediction.esi_level,
            chief_complaint=assessment.prediction.clinical_rationale,
            recommended_action=assessment.prediction.recommended_action,
            language=language,
        )

        if not elevenlabs_client.is_configured:
            raise HTTPException(
                status_code=503,
                detail="ElevenLabs API key is not configured for real-time audio streaming.",
            )

        persona = elevenlabs_client.select_persona_for_triage(
            esi_level=assessment.prediction.esi_level, audience="nurse"
        )
        return StreamingResponse(
            elevenlabs_client.stream_speech(alert_message, persona=persona),
            media_type="audio/mpeg",
        )

    @router.post("/api/v1/triage/voice-intake", response_model=RiskAssessment)
    def hands_free_nurse_voice_intake(
        request: NurseVoiceIntakeRequest,
        current_user: AuthUser = Depends(get_current_user),
    ):
        """Processes nurse voice dictation into clinical assessment. Requires authenticated clinician."""
        transcript_clean = request.dictation_transcript.strip()
        if not transcript_clean:
            raise HTTPException(status_code=422, detail="Voice dictation transcript cannot be empty.")

        parsed = elevenlabs_client.parse_hands_free_nurse_dictation(transcript_clean)
        vitals = parsed.get("extracted_vitals", {})

        # Merge any explicitly specified vitals from request payload
        for v_field in ("heart_rate", "systolic_bp", "diastolic_bp", "respiratory_rate", "spo2", "temperature_c"):
            req_val = getattr(request, v_field, None)
            if req_val is not None and v_field not in vitals:
                vitals[v_field] = req_val

        resolved_complaint = request.chief_complaint
        if not resolved_complaint or resolved_complaint.strip().lower() in [
            "hands-free voice intake", "clinical voice intake", "hands free voice intake"
        ]:
            resolved_complaint = parsed.get("extracted_complaint") or parsed.get("chief_complaint") or transcript_clean

        required_vitals = ("heart_rate", "systolic_bp", "diastolic_bp", "respiratory_rate", "spo2", "temperature_c")
        missing_vitals = [name for name in required_vitals if name not in vitals]
        if missing_vitals:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "Voice intake requires clinician confirmation of missing vital signs; no values were assumed.",
                    "missing": missing_vitals,
                },
            )

        pain_score = request.pain_score
        if pain_score is None:
            raise HTTPException(
                status_code=422,
                detail="Voice intake requires a verified pain_score; no value was assumed.",
            )

        consciousness = request.consciousness
        if consciousness is None:
            raise HTTPException(
                status_code=422,
                detail="Voice intake requires a verified consciousness state; no value was assumed.",
            )

        language = request.language
        if language is None:
            raise HTTPException(
                status_code=422,
                detail="Voice intake requires a verified language code; no value was assumed.",
            )

        assessment_payload = TriageAssessmentRequest(
            patient_id=request.patient_id or f"VOICE-{uuid.uuid4().hex[:6].upper()}",
            family_name=request.family_name,
            given_name=request.given_name,
            age=vitals.get("age", 45),
            gender="Unknown",
            chief_complaint=resolved_complaint,
            heart_rate=vitals["heart_rate"],
            systolic_bp=vitals["systolic_bp"],
            diastolic_bp=vitals["diastolic_bp"],
            respiratory_rate=vitals["respiratory_rate"],
            spo2=vitals["spo2"],
            temperature_c=vitals["temperature_c"],
            pain_score=pain_score,
            consciousness=consciousness,
            language=language,
        )
        return clinical_evaluator(
            assessment_payload,
            current_user=current_user,
            featherless_client=featherless_client,
        )

    @router.get("/api/v1/triage/conversational-agent-config")
    def get_conversational_agent_config(
        language: str = "de",
        current_user: AuthUser = Depends(get_current_user),
    ):
        """Returns conversational intake assistant schema. Requires authenticated clinician."""
        return elevenlabs_client.get_conversational_agent_manifest(language=language)

    @router.post("/api/v1/triage/patient-voice-guidance")
    def generate_patient_voice_guidance(
        payload: PatientVoiceGuidanceRequest,
        current_user: AuthUser = Depends(get_current_user),
    ):
        """Synthesizes clinical reassurance for waiting room kiosk. Requires authenticated session."""
        message = elevenlabs_client.build_patient_reassurance_message(
            esi_level=payload.esi_level,
            estimated_wait_minutes=payload.estimated_wait_minutes,
            language=payload.language,
        )

        audio_bytes = elevenlabs_client.synthesize_speech(
            text=message,
            persona=VoicePersona.PATIENT_REASSURANCE,
        )

        if audio_bytes:
            return Response(content=audio_bytes, media_type="audio/mpeg")

        return {
            "esi_level": payload.esi_level,
            "language": payload.language,
            "message": message,
            "audio_available": False,
            "notice": "ElevenLabs API key is unconfigured. Returning reassurance text.",
        }

    return router
