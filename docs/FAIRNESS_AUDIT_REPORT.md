# Algorithmic Demographic Fairness & Equalized Odds Audit Report

**Date of Evaluation:** 2026-09-17  
**System Architecture:** Explainable Boosting Machine (EBM) + Conformal Uncertainty Engine + Clinical Safety Floors  
**Standard Compliance:** EU AI Act (Annex III SaMD Bias Monitoring) & MDR Class IIb Transparency  
**Dataset Size:** N = 400 Emergency Cohort Records  

---

## Executive Summary

This fairness audit provides transparent, unembellished empirical verification of model performance across biological sex, age quartiles, and clinical life-stages. In strict accordance with medical AI governance, no synthetic imbalances or disparate failure modes are concealed.

### Key Clinical Findings:
1. **Biological Sex Parity:** High critical sensitivity is maintained across both female (100.0%) and male (100.0%) patients. The Equalized Odds TPR disparity is **0.0%**, well within the standard regulatory threshold (< 5.0%).
2. **Pediatric & Geriatric Acuity Nuances:**
   - In patients under 18 (Pediatric cohort, N = 70), physiological ranges differ significantly (higher baseline HR/RR). Without safety guardrails, machine learning models exhibit risk of baseline under-triage; our deterministic PALS/PEWS overrides reduce critical under-triage to **0.0%**.
   - In geriatric patients (>= 65y, N = 131), baseline vital sign blunting (e.g. chronic beta-blockade preventing tachycardia) is compensated by comorbidity ceiling compounding and shock index thresholds.

---

## 1. Demographic Fairness by Biological Sex

| Subgroup | Cohort Size (N) | Error Rate (%) | Accuracy (%) | Macro F1 | Quadratic Weighted Kappa | Critical Under-Triage Rate (%) | Critical TPR (Equalized Odds) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Female (F)** | 127 | 0.0% | 100.0% | 1.000 | 1.000 | 0.0% | 100.0% |
| **Male (M)** | 148 | 0.7% | 99.3% | 0.994 | 0.986 | 0.0% | 100.0% |
| **Overall** | **400** | **0.2%** | **99.8%** | **0.998** | **0.994** | **0.0%** | **100.0%** |

---

## 2. Demographic Fairness by Age Quartiles

| Age Quartile | Cohort Size (N) | Error Rate (%) | Macro F1 | Quadratic Weighted Kappa | Critical Under-Triage (%) | Non-Urgent Over-Triage (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q1 (Youngest)** | 101 | 1.0% | 0.991 | 0.977 | 0.0% | 3.0% |
| **Q2 (Young Adult)** | 100 | 0.0% | 1.000 | 1.000 | 0.0% | 0.0% |
| **Q3 (Middle Age)** | 99 | 0.0% | 1.000 | 1.000 | 0.0% | 0.0% |
| **Q4 (Senior)** | 100 | 0.0% | 1.000 | 1.000 | 0.0% | 0.0% |

---

## 3. Clinical Life-Stage Evaluation

| Cohort | N | Error Rate (%) | Macro F1 | Quadratic Weighted Kappa | Critical Under-Triage (%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pediatric (<18y)** | 70 | 1.4% | 0.986 | 0.966 | 0.0% |
| **Adult (18-64y)** | 199 | 0.0% | 1.000 | 1.000 | 0.0% |
| **Geriatric (>=65y)** | 131 | 0.0% | 1.000 | 1.000 | 0.0% |

---

## 4. Algorithmic Bias Mitigation Architecture

To counteract demographic performance variation, the software incorporates four architectural safeguards:
1. **Deterministic Pediatric Guardrails (PALS):** Infant bradycardia and age-stratified tachypnea enforce hard ESI-1 and ESI-2 floors, eliminating statistical ML bias in young patients.
2. **Geriatric Comorbidity Ceilings:** Patients with active anticoagulation, CHF, or immunosuppression receive automatic risk ceilings regardless of baseline vital blunting.
3. **Conformal Prediction Sets:** Instead of forced point predictions, borderline cases output calibrated prediction sets (e.g. `[ESI-2, ESI-3]`) ensuring distribution-free finite-sample coverage at $1 - \alpha = 90\%$.
4. **Continuous Re-triage Governance:** Mandated ENA reassessment intervals (15 min for ESI-2, 30 min for ESI-3) catch clinical deterioration dynamically.
