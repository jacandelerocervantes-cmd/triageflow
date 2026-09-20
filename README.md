# TriageFlow

**Explainable, clinician-reviewed triage decision support for emergency departments.**  
Built for the [MunichTech EXPO 2026 AI-Powered Clinical Triage Assistant challenge](https://munichtechexpo.com/challenges).

> TriageFlow is a hackathon prototype, not a medical device. It does not diagnose, prescribe, discharge, or autonomously make clinical decisions. Every suggested priority requires clinician review.

## Why it exists

Emergency departments must identify time-critical patients quickly while working with incomplete intake information. Manual triage workflows can vary across staff and shifts. TriageFlow provides a structured, explainable suggestion that a nurse can inspect in seconds.

## What the prototype demonstrates

- **Local, interpretable EBM inference:** a glass-box Explainable Boosting Machine produces an ESI suggestion from structured intake data.
- **Separate deterministic safety guardrails:** critical physiology and red-flag context cannot be silently downgraded by the model.
- **Explainability:** locally calculated contributing factors and a clinician-readable rationale accompany the suggestion.
- **Fail-closed behavior:** missing, ambiguous, stale, unverified, or unsafe measurements require manual triage instead of invented values.
- **Priority queue:** ESI 1 and ESI 2 cases are surfaced with reassessment and safety status.
- **Voice-assisted intake:** ElevenLabs supports the interaction layer; voice input never independently assigns ESI.
- **Optional Featherless explanation:** only translates already-computed local factors when explicitly enabled; it never receives PHI and never sets a clinical priority.

## Demo flow

1. A clinician starts a voice-assisted or manual intake.
2. The nurse confirms patient observations and units.
3. TriageFlow runs its local safety checks and interpretable model.
4. The clinician reviews the suggested ESI, explanation, and guardrails.
5. High-acuity cases appear in the prioritised queue for clinical follow-up.

## Architecture

```text
frontend/       Next.js 16 clinical workspace
api/            FastAPI transport, authentication and orchestration
core/           FHIR R5 contracts, clinical calculations and safety governance
ml_engine/      Local EBM runtime, calibration and training contracts
services/       Voice and optional provider boundaries
data/           Hackathon synthetic dataset and approved manifests
```

The clinical decision path is local-first. External services are supplementary and cannot override safety guardrails, the local EBM, or clinician judgment.

## Data and evaluation scope

This repository uses the 400-row **synthetic ESI triage dataset** supplied for the hackathon. It contains no real patient records or PHI.

The synthetic labels and complaint patterns can be deterministic. Therefore, perfect or near-perfect internal scores are **not evidence of real-world clinical performance**, clinical validation, regulatory clearance, or production readiness. Real deployment would require approved governance, prospective clinical evaluation, bias assessment, privacy controls, and formal safety review.

## Run locally

### Backend

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Keep `FEATHERLESS_REMOTE_ENABLED=false` unless you have explicitly configured the optional supplementary explanation boundary. Never commit `.env`.

### Frontend

```powershell
Set-Location frontend
npm install
npm run dev
```

Open `http://localhost:3000`.

### Verification

```powershell
powershell -ExecutionPolicy Bypass -File scripts/verify.ps1
```

The optional external-validation path is intentionally excluded by default because it can produce validation artefacts.

## Technology

Python · FastAPI · Pydantic · InterpretML EBM · conformal calibration contracts · HL7 FHIR R5 · Next.js · React · TypeScript · Vitest · ElevenLabs · Featherless AI

## Safety and privacy

- No autonomous diagnosis or treatment recommendation.
- No automatic downgrade of a critical safety signal.
- Local calculations remain available when optional providers fail.
- Patient-facing capture is research/demo-only and does not return ESI, treatment, or waiting time.
- External providers are isolated from protected health information by contract.

See [docs/CLINICAL_SAFETY_CASE_AND_MDS.md](docs/CLINICAL_SAFETY_CASE_AND_MDS.md) and [REGULATORY_AND_PRIVACY.md](REGULATORY_AND_PRIVACY.md) for the current safety case and limits.

## License

Copyright (c) 2026 Juan Antonio Candelero Cervantes. Released under the [MIT License](LICENSE).

Third-party services and dependencies retain their respective terms and licenses.
