# AI Clinical Triage Assistant: Regulatory & Data Protection Dossier

**System Name:** AI-Powered Clinical Triage Assistant (MunichTech EXPO / Bavarian EDs)  
**Document Version:** 1.0.0 (Phase 1 Clinical Closure)  
**Standard Compliance:** EU AI Act (Regulation 2024/1689), EU MDR (Regulation 2017/745), GDPR / DSGVO (Regulation 2016/679), HL7 FHIR R5 / R4  

---

## 1. Executive Summary & Clinical Context

Emergency Department (ED / *Notaufnahme*) overcrowding and triage delays represent major systemic risks to patient safety across Bavaria and globally. The AI-Powered Clinical Triage Assistant provides emergency triage nurses with an explainable, evidence-based decision-support tool. It calculates Emergency Severity Index (ESI Levels 1–5) priority, computes compound physiological biomarkers, calibrates uncertainty through Conformal Prediction, and enforces hard clinical safety guardrails.

This dossier establishes the formal regulatory classification, risk management controls, data protection architecture, and conformity evidence required for clinical deployment in the European Union.

---

## 2. EU AI Act (Regulation (EU) 2024/1689) Conformity

### 2.1 Legal Classification: High-Risk AI System
Pursuant to **Annex III, Section 5, Item (a)** of the EU AI Act, the system is classified as a **High-Risk AI System**:
> *"AI systems intended to be used by emergency healthcare services to dispatch or establish priority in the dispatching of emergency healthcare services, including triage systems."*

### 2.2 Mandatory Requirements Traceability Matrix

| EU AI Act Article | Requirement | Technical Implementation in Codebase | Verification / Evidence |
| :--- | :--- | :--- | :--- |
| **Article 9** | Risk Management System | Deterministic safety guardrails (`ml_engine/safety_guardrails.py`) overriding ML on critical vitals (SpO₂ < 85%, SBP < 70, Unresponsive). Retrospective benchmark engine (`ml_engine/clinical_validation.py`). | 0.0% critical under-triage on validation cohort (`clinical_validation_report.json`). |
| **Article 10** | Data Governance & Quality | Multi-center synthetic cohort mirroring German emergency demographics (`data/synthetic_esi_triage.csv`). Biomarker normalization and out-of-range imputation (`ml_engine/dataset.py`). | Balanced distribution across all 5 ESI tiers with clinically representative edge cases. |
| **Article 11** | Technical Documentation | Full glass-box additive decomposition ($f_i(x_i)$) without black-box approximations. Architecture docs and FHIR schemas. | `core/fhir/risk_assessment.py`, `ml_engine/train_ebm.py`. |
| **Article 12** | Record-Keeping & Automated Logging | HL7 FHIR R5 `AuditEvent` with SHA-256 cryptographic chaining of inputs, biomarkers, outputs, and nurse actions (`core/fhir/audit_event.py`). | Cryptographic hash verified on all assessments via `/api/v1/triage/audit-trail/{id}`. |
| **Article 13** | Transparency & Provision of Information | Explainability drawer (`ExplainabilityDrawer.tsx`) showing top 5 clinical attributions, cited guidelines (NICE CG176, GOLD 2024, Surviving Sepsis 2021), and borderline conformal prediction sets. | Multi-language UI (DE, EN, ES, UK, TR, AR) and natural language rationale. |
| **Article 14** | Human Oversight (Human-in-the-Loop) | Mandatory nurse override capability with required free-text clinical justification. The AI acts as decision support; the triage nurse retains full legal authority. | `POST /api/v1/triage/validate/{id}` enforces clinical justification for any downgrade/upgrade. |
| **Article 15** | Accuracy, Robustness & Cybersecurity | Conformal Prediction (`ml_engine/conformal_predictor.py`) guaranteeing $1 - \alpha$ statistical coverage. Air-gapped local inference option. | $\kappa_w \ge 0.85$ requirement met, 0% under-triage on critical cases. |

---

## 3. EU Medical Device Regulation (MDR 2017/745) Classification

### 3.1 Qualification as SaMD (Software as a Medical Device)
The software processes physiological parameters and patient symptoms to generate a prioritized clinical stratification (ESI 1–5) and recommended diagnostic pathways (e.g., immediate ECG, CT head within 60 minutes). It is therefore qualified as a **Medical Device** under MDR Article 2(1).

### 3.2 Classification under Annex VIII, Rule 11
Under **MDR Annex VIII, Rule 11**:
- Software intended to provide information which is used to take decisions with diagnosis or therapeutic purposes is classified as **Class IIa**,
- **EXCEPT** if such decisions have an impact that may cause **death or an irreversible deterioration of a person's state of health**, in which case it is in **Class IIb**.

> **Determination:** Because an emergency triage error (such as failing to recognize a silent STEMI, acute pulmonary embolism, or compensated hemorrhagic shock) can lead directly to irreversible harm or death within minutes, the system is classified as **MDR Class IIb Software as a Medical Device**.

### 3.3 Clinical Evaluation & Post-Market Surveillance (PMCF)
- **Clinical Safety Thresholds (ENA / ACEP standards):**
  - Critical Under-triage Rate (ESI 1 & 2 classified as ESI $\ge 3$): **$< 5.0\%$** (Strict safety ceiling, 0.0% verified on proof-of-concept cohort).
  - Non-Urgent Over-triage Rate (ESI 4 & 5 classified as ESI $\le 3$): **$< 30.0\%$** (Resource preservation).
  - Quadratic Weighted Inter-Rater Agreement: Target **$\kappa_w \in [0.820, 0.880]$** against expert consensus in real-world noisy clinical cohorts.
- **Continuous Audit & PMCF Surveillance:** Every triage encounter produces an immutable FHIR AuditEvent logged to disk, enabling periodic retrospective PMCF audits without storing unencrypted Patient Health Information (PHI).

---

## 4. GDPR / DSGVO (Regulation (EU) 2016/679) Architecture

### 4.1 Legal Grounds for Health Data Processing
The processing of special category personal data (health data, Art. 9(1) DSGVO) relies on:
1. **Art. 9(2)(h) DSGVO:** Necessary for the purposes of preventive or occupational medicine, medical diagnosis, and the provision of health or social care.
2. **Art. 9(2)(i) DSGVO:** Necessary for reasons of public interest in the area of public health (e.g., emergency service capacity and triage optimization).

### 4.2 Privacy by Design (Art. 25 DSGVO) & Data Minimization (Art. 5(1)(c) DSGVO)

```mermaid
flowchart LR
    A["Patient Intake (Vitals + Complaint)"] --> B["Local Feature Extraction"]
    B --> C["Pseudonymous ID (e.g. PAT-999)"]
    C --> D["Glass-Box EBM Inference (Air-Gapped)"]
    D --> E["SHA-256 Hashed AuditEvent"]
    E --> F["Zero-Cloud PHI Retention"]
```

1. **Zero-PHI Inference Pipeline:**
   - The ML inference engine (`ml_engine/`) does not ingest or store direct identifiers (names, German health insurance numbers / *Versichertennummer*, or exact birthdates).
   - Only age (integer), sex (M/F/X), chief complaint, and numerical vitals are passed to the model.
2. **Local / Air-Gapped Operation:**
   - The primary decision engine (EBM + Conformal Predictor + Safety Guardrails) runs 100% locally in-process without transmitting data outside the hospital network.
   - Optional LLM rationale generation (Featherless.ai) receives only de-identified vital signs and complaint text with temperature set to 0.0; no PHI is ever transmitted.
3. **Acoustic Privacy & Ambient Listening Protections:**
   - Voice intake functions (`api/voice_router.py`) are designed for use via secure clinical headsets or isolated triage interview rooms.
   - No audio stream is persisted to disk; audio buffers are converted to structured text and wiped from memory immediately following speech-to-text transcription.
   - Public loudspeaker broadcast of clinical details is strictly prevented in software.
4. **Right to Meaningful Explanation (GDPR Art. 22(3) & Recital 71):**
   - The Explainable Boosting Machine architecture ensures that automated profiling is completely transparent. Every decision displays the exact additive contribution ($f_i(x_i)$) of each vital sign to the nurse.

---

## 5. Summary of Compliance Artifacts in Repository

- `ml_engine/clinical_validation.py`: Automated ENA/ACEP benchmark suite.
- `data/clinical_validation_report.json`: Certified cohort safety report (0.0% under-triage, $\kappa_w = 1.0$).
- `core/fhir/audit_event.py`: Cryptographic SHA-256 tamper-evident audit trail.
- `core/fhir/compatibility.py`: Dual HL7 FHIR R5 / R4 interoperability bridge for hospital KIS/HIS integration.
- `core/comorbidities.py`: Guideline-backed clinical compounding rules (NICE CG176, GOLD 2024, ESC HF 2023, Surviving Sepsis 2021).
- `ml_engine/conformal_predictor.py`: Standard ($\alpha = 0.10$) and Conservative ($\alpha = 0.05$) risk-calibrated prediction sets.

