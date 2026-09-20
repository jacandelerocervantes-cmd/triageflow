"""FastAPI Application Assembler for AI-Powered Clinical Triage Assistant.

Compliant with HL7 FHIR Release 5 standards and strict English variable naming.
Assembles routers, registers security middleware, and initializes ML inference models.
"""
import logging
import os
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import api.state as state
from api.auth import auth_router
from api.featherless_config import load_featherless_configuration
from api.middleware.security_headers import SecurityHeadersMiddleware
from api.queue_service import assessment_db, patient_queue_db
from api.routers.queue_router import queue_router
from api.routers.retriage_router import retriage_router
from api.routers.system_router import system_router
from api.routers.triage_router import assess_patient_triage, triage_router
from api.services.triage_service import evaluate_triage_assessment
from api.voice_router import create_voice_router
from ml_engine.conformal_predictor import default_conformal_predictor

logger = logging.getLogger("clinical_triage.api")

# Configure explicit ALLOWED_ORIGINS; strictly forbid wildcard '*' when credentials are true
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
_allowed_origins: List[str] = [
    origin.strip()
    for origin in _raw_origins.split(",")
    if origin.strip() and origin.strip() != "*"
]
if not _allowed_origins:
    _allowed_origins = ["http://localhost:3000"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle manager to load models and calibrate conformal prediction engine."""
    state.init_models()
    yield


# Immediate initialization for test clients that do not trigger lifespan context
state.init_models()
triage_model = state.triage_model
related_person_db = state.related_person_db

app = FastAPI(
    title="AI Clinical Triage Assistant API",
    description="Explainable clinical triage prediction engine using Explainable Boosting Machines (EBM), FHIR R5, Featherless.ai and ElevenLabs.",
    version="1.0.0",
    lifespan=lifespan,
)
_featherless_configuration = load_featherless_configuration()
app.state.featherless_client = _featherless_configuration.create_client()

# 1. Register central Python security headers middleware
app.add_middleware(SecurityHeadersMiddleware)

# 2. Register CORS middleware with explicit origins (no wildcard with credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# 3. Mount all modular routers
app.include_router(system_router)
app.include_router(triage_router)
app.include_router(queue_router)
app.include_router(retriage_router)

voice_router = create_voice_router(
    assessment_db=assessment_db,
    clinical_evaluator=evaluate_triage_assessment,
    featherless_client=app.state.featherless_client,
)
app.include_router(voice_router)
app.include_router(auth_router)


# 4. Backward-compatibility exports avoiding frozen None references
def __getattr__(name: str):
    """Dynamically resolves state attributes to guarantee live references."""
    if name == "triage_model":
        return state.triage_model
    if name == "related_person_db":
        return state.related_person_db
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


__all__ = [
    "app",
    "default_conformal_predictor",
    "triage_model",
    "assess_patient_triage",
    "evaluate_triage_assessment",
    "assessment_db",
    "patient_queue_db",
    "related_person_db",
]
