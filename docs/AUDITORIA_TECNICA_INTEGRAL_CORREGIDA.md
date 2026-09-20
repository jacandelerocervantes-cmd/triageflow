# AUDITORÍA TÉCNICA INTEGRAL (VERSIÓN CORREGIDA Y AUDITADA)

> **Estado:** AUDITORÍA VALIDADA Y CORREGIDA CONTRA FUENTES PRIMARIAS  
> **Destino de Construcción:** `C:\Users\anton\OneDrive\Documents\MunichTech EXPO AI-Powered Clinical Triage Assistant\AI CLINICAL TRIAGE`  
> **Modalidad:** Nivel 4 (Experto — Rigor técnico estricto, verificación empírica y trazabilidad matemática)  
> **Fuentes Validadas:**  
> 1. `AI Clinical Triage ML Research.docx` (y su versión limpia `.md`)  
> 2. `Hackaton Rules.md`  
> 3. `Overview.md`  
> 4. `Synthetic ESI triage sample.csv`  
> 5. `HSELITH-HUMAN DIGITAL TWIN` / `stack-ia-dev`  

---

## 1. Fe de Erratas y Correcciones Críticas de Auditoría

En la validación cruzada con los artefactos primarios del proyecto, se identificaron y subsanaron las siguientes discrepancias:

| Elemento Auditado | Declaración Previa Errónea | Realidad Verificada en Fuente Primaria | Impacto en el Proyecto |
|---|---|---|---|
| **Kappa Ponderado ($\kappa_w$) — Baseline** | $\ge 0.70$ (inflado) | **$> 0.65$** (extraído de ecuación original) | Evita fijar una barrera de viabilidad artificialmente alta. |
| **Kappa Ponderado ($\kappa_w$) — SOTA** | $0.82 - 0.88$ (inflado) | **$0.80 - 0.85+$** | Rango objetivo de excelencia realista para modelos tabulares. |
| **F1-Macro — Baseline** | $\ge 0.65$ (inflado) | **$> 0.60$** | Mínimo admisible para clases desbalanceadas (ESI 1 y 5). |
| **F1-Macro — SOTA** | $0.78 - 0.84$ (inflado) | **$0.75 - 0.80+$** | Meta cuantitativa SOTA para validación 5-fold cross-validation. |
| **AUROC (ESI 1/2) — Baseline** | $\ge 0.88$ (inflado) | **$> 0.85$** | Capacidad discriminativa mínima para casos críticos. |
| **AUROC (ESI 1/2) — SOTA** | $0.94 - 0.97$ (inflado) | **$> 0.95$** | Nivel de discriminación de emergencia médica de élite. |
| **Precisión Bruta (Raw Accuracy)** | $\sim 78 - 85\%$ | **$> 70.0\%$ (Base) / $82.0 - 87.0\%$ (SOTA)** | Claridad en la brecha entre baseline y modelo optimizado. |
| **Error Calibración (ECE)** | $< 0.05$ | **$< 0.10$ (Base) / $< 0.03$ (SOTA)** | Tolerancia estricta a la sobre-confianza probabilística. |
| **Puntuación Brier** | $< 0.15$ | **$< 0.15$ (Base) / $< 0.05$ (SOTA)** | Exactitud global en la distribución de probabilidades. |
| **Tamaño Dataset CSV** | 400 registros | **400 registros** (o 399 excluyendo línea final vacía) | `Overview.md` cita 400; el CSV tiene 401 líneas (1 header + 400 filas). |
| **Prevalencia ESI-3 en CSV** | $\sim 55 - 60\%$ (literatura general) | **$45.75\%$ (183 / 400)** | Se debe calibrar el `class_weight` con el 45.75% real, no con el 60%. |
| **Scripts de Seguridad** | "Existen scripts en HDT-STACK" | **No existen como archivos en HDT-STACK** | `HDT-STACK/AGENTS.md` §3 tiene políticas en prosa; los scripts executables provienen de `stack-ia-dev/stack/propio/hooks/`. |
| **Criterios de Evaluación Hackathon** | 4 criterios citados | **5 criterios formales en `Hackaton Rules.md` §6** | Se omitió "Alignment with hackathon themes"; ahora incluido. |

---

## 2. Auditoría Detallada de Fuentes

### 2.1 `Overview.md` — Desafío Clínico en Baviera
- **Problema:** Sobrecarga crónica en los departamentos de emergencias bávaros (*Notaufnahmen*). Tiempos de espera excesivos para pacientes urgentes debido a falta de priorización rápida.
- **Limitación del Sistema Actual:** El *Manchester Triage System* (MTS) se basa en listas de verificación manuales y depende críticamente de la experiencia y turno del personal de enfermería.
- **Solución Esperada:** Prototipo funcional (Web o Móvil) que procese síntomas estructurados y signos vitales, devolviendo la prioridad **ESI (1 al 5)** acompañada de una **justificación clara y explicable** que la enfermera pueda verificar en pocos segundos.
- **Restricción Técnica Primaria:** Pila tecnológica libre, pero con **capa obligatoria de explicabilidad** (los clasificadores de caja negra sin interpretabilidad serán penalizados en el puntaje).

---

### 2.2 `Hackaton Rules.md` — Normativa y Criterios Oficiales
- **Originalidad y Fundación (§3):** Todo el trabajo debe crearse durante el hackathon. El código preexistente solo puede usarse como **cimiento/fundación** y debe divulgarse transparentemente.
- **Criterios de Evaluación (§6 — 5 Dimensiones):**
  1. *Technical quality* (Calidad técnica, arquitectura, rigor de ML).
  2. *Innovation and originality* (Enfoque novedoso frente a soluciones estándar).
  3. *Practical relevance and impact* (Aplicabilidad real en urgencias y reducción de tiempos).
  4. *Alignment with hackathon themes* (Alineación con IA explicable y salud).
  5. *Quality of the demo and explanation* (Claridad y agilidad de la demostración operativa).
- **Uso de Datos e IA (§9):** Cumplimiento de GDPR, uso responsable y no discriminatorio de la IA.

---

### 2.3 `Synthetic ESI triage sample.csv` — Perfil Estadístico Real
El dataset provisto contiene 400 registros clínicos sintéticos con 17 variables:
- **Identificación:** `record_id`, `is_synthetic`
- **Variables demográficas y temporales:** `arrival_hour` (0–23), `age` (3–94), `sex` (M, F, X)
- **Motivo de consulta y clínica:** `chief_complaint`, `triage_note`, `consciousness` (Alert, Confused, Drowsy, Responds to pain, Unresponsive), `pain_score` (1–10)
- **Signos vitales continuos:** `heart_rate`, `systolic_bp`, `diastolic_bp`, `respiratory_rate`, `spo2`, `temperature_c`
- **Variable objetivo:** `esi_level` (1 al 5) y `esi_label`

#### Distribución Real de Clases (N = 400):
- **ESI-1 (Immediate / Resuscitation):** 24 pacientes (**6.00%**)
- **ESI-2 (Emergent):** 67 pacientes (**16.75%**)
- **ESI-3 (Urgent):** 183 pacientes (**45.75%**)
- **ESI-4 (Less Urgent):** 103 pacientes (**25.75%**)
- **ESI-5 (Non-Urgent):** 23 pacientes (**5.75%**)

> **Directiva de Modelado:** Aunque ESI-3 es la clase mayoritaria (45.75%), no alcanza el 60% observado en la literatura general. Las clases extremas minoritarias (ESI-1 al 6% y ESI-5 al 5.75%) exigen penalización asimétrica de costo y validación estratificada obligatoria.

---

### 2.4 `AI Clinical Triage ML Research.md` — Síntesis del Estado del Arte y Métricas Verificadas

#### 1. Arquitectura Recomendada:
- **Rechazo de Caja Negra + SHAP/LIME:** Inestabilidad computacional, volatilidad ante correlación de signos vitales ($SBP$ / $DBP$), y aproximación local opaca.
- **Selección SOTA: Explainable Boosting Machines (EBM / InterpretML):**
  $$g(E[y]) = \beta_0 + \sum_j f_j(x_j) + \sum_{i \ne j} f_{i,j}(x_i, x_j)$$
  Modelos aditivos generalizados que exponen la función exacta de riesgo univariada e interacciones por pares, garantizando auditoría clínica completa.
- **Régimen de Pocos Datos ($N=400$):** Los EBM evitan el sobreajuste catastrófico típico de redes profundas. Para inferencia contextual, el marco AWARE (ref. 26) demuestra cómo la alineación de recuperación protege la precisión clínica.

#### 2. Tabla Maestra de Métricas de Referencia (Valores Verificados):

| Métrica Científica | Baseline Mínimo Aceptable | Objetivo SOTA (Modelos Tabulares Optimizados) | Relevancia Clínica para Enfermería ESI |
|---|---|---|---|
| **Kappa Ponderado Cuadrático ($\kappa_w$)** | **$> 0.65$** | **$0.80 - 0.85+$** | Penaliza drásticamente el sub-triaje crítico (ej. clasificar ESI 1 como ESI 3 o 4). |
| **F1-Macro (5 Clases)** | **$> 0.60$** | **$0.75 - 0.80+$** | Protege el rendimiento en clases minoritarias raras (ESI 1 y 5). |
| **AUROC (OVR, ESI 1 y 2)** | **$> 0.85$** | **$> 0.95$** | Discriminación categórica de pacientes con riesgo vital inminente. |
| **Precisión Bruta (Raw Accuracy)** | **$> 70.0\%$** | **$82.0 - 87.0\%$** | Concordancia global con juicio clínico experto. |
| **Error Calibración (ECE)** | **$< 0.10$** | **$< 0.03$** | Honestidad probabilística de las predicciones del CDSS. |
| **Puntuación Brier** | **$< 0.15$** | **$< 0.05$** | Calidad y nitidez de las distribuciones de probabilidad multiclase. |

#### 3. Interfaz y Racionalización LLM (*Scaffolded Autonomy*):
- La enfermera de triaje no debe procesar gráficos SHAP densos durante emergencias.
- El LLM opera a **temperatura 0** como traductor de lenguaje natural exclusivo de los pesos causales de la EBM (sin generar diagnósticos autónomos).

---

## 3. Plan de Adaptación de Activos desde `HSELITH-HUMAN DIGITAL TWIN`

Para construir la solución en `AI CLINICAL TRIAGE`, adaptamos de forma modular:

1. **Gobernanza (`AGENTS.md`):**
   - Instanciar el contrato de gobernanza en `AI CLINICAL TRIAGE/AGENTS.md`.
   - Incorporar las directrices de `stack-ia-dev` (no commits automáticos, protección de secretos, límites de líneas de código).

2. **Interoperabilidad FHIR R5 (`01-contracts/fhir`):**
   - Importar y adaptar los esquemas Pydantic existentes: `patient.py`, `observation.py`, `condition.py`.
   - Crear `encounter.py` y `triage_assessment.py` para modelar el ingreso a urgencias y la evaluación ESI en formato estándar europeo.

3. **Biomarcadores Hemodinámicos Derivados:**
   - Adaptar los cálculos fisiológicos de HSELITH para enriquecer la entrada tabular:
     - **Shock Index ($SI = HR / SBP$):** $SI > 0.9$ indica riesgo alto de shock oculto.
     - **Presión Arterial Media ($MAP = \frac{2 \cdot DBP + SBP}{3}$):** $MAP < 65\text{ mmHg}$ indica hipoperfusión.
     - **Pulse Pressure ($PP = SBP - DBP$).**
     - **qSOFA Score:** Evaluación rápida de sepsis.

4. **Sistema de Diseño y Portal Web (`05-portal-web`):**
   - Extraer tokens CSS (`globals.css`) y componentes atómicos (`Button`, `Card`, `StatusBadge`).
   - Construir el **Triage Desk**:
     - Vista de Lista de Espera con código de colores ESI estándar (ESI 1 Rojo, ESI 2 Naranja, ESI 3 Amarillo, ESI 4 Verde, ESI 5 Azul).
     - Formulario de Admisión Rápida con validación inmediata de signos vitales.
     - Panel de Explicabilidad (pesos univariados de la EBM + justificación semántica en lenguaje natural).

---

## 4. Arquitectura de `AI CLINICAL TRIAGE`

```
AI CLINICAL TRIAGE/
├── AGENTS.md                               ← Contrato de gobernanza técnica y límites
├── requirements.txt                        ← Dependencias Python (interpret, scikit-learn, fastapi, uvicorn)
├── package.json                            ← Frontend Next.js / React / TypeScript
│
├── core/                                   ← Dominio e interoperabilidad clínica
│   ├── fhir/                               ← Modelos HL7 FHIR R5 (Patient, Observation, Encounter, RiskAssessment)
│   └── hemodynamics.py                     ← Shock Index, MAP, Pulse Pressure, qSOFA
│
├── ml_engine/                              ← Pipeline de Aprendizaje de Caja de Cristal
│   ├── dataset.py                          ← Carga, validación y feature engineering del CSV
│   ├── train_ebm.py                        ← Entrenamiento EBM con ponderación sensible a costo
│   ├── evaluate.py                         ← Cálculo riguroso de Kappa Cuadrático, F1-Macro, AUROC, ECE, Brier
│   ├── safety_guardrails.py                ← Override determinista por banderas rojas vitales (SpO2 < 90, SBP < 90)
│   └── models/                             ← Artefactos serializados del modelo entrenado
│
├── api/                                    ← API REST de Alto Rendimiento (FastAPI)
│   ├── main.py                             ← Endpoints: /triage/assess, /triage/explain, /triage/queue, /metrics
│   └── explainer_service.py                ← Traductor determinista (pesos EBM -> justificación clínica en lenguaje natural)
│
├── web/                                    ← Dashboard Clínico Next.js (Tokens HSELITH)
│   ├── app/                                ← Next.js App Router (Dashboard, Admisión Rápida, Vista Paciente)
│   ├── components/                         ← Componentes de triaje: EsiBadge, RiskWaterfall, VitalGauge, QueueTable
│   └── tests/                              ← Tests unitarios de componentes en Vitest
│
└── docs/                                   ← Especificación y contexto del proyecto
    ├── contexto-proyecto.md                ← Contexto del proyecto y lenguaje ubicuo
    ├── AI Clinical Triage ML Research.md   ← Versión limpia del estado del arte
    └── AUDITORIA_TECNICA_INTEGRAL_CORREGIDA.md
```

---

## 5. Próximo Paso
El cimiento conceptual, la verificación empírica de datos y las métricas de éxito han quedado sólidamente establecidos y corregidos. Se procederá a estructurar el **Plan de Implementación** formal y comenzar la instanciación de la Fase 1 en `AI CLINICAL TRIAGE`.
