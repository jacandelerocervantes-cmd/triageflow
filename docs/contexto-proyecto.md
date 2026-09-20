# Perfil de Contexto Individual del Proyecto: AI CLINICAL TRIAGE
<!--
Generado y actualizado automáticamente por la auditoría técnica stack-ia-dev.
Todos los agentes deben leer este documento antes de planificar o generar código.
-->

## 0. Metadatos de Gobernanza

- **Nombre del proyecto:** AI-Powered Clinical Triage Assistant (MunichTech EXPO / Bavarian EDs)
- **Tipo de proyecto:** Comercial / Asistencia Médica de Emergencia (SaMD Clase IIb)
- **Nivel de asistencia preferido:** Experto (Gobernanza de alto nivel, calibración matemática, diffs técnicos y seguridad estricta)
- **Estado de madurez estimado:** 78% (Cerca del lanzamiento / Pre-lanzamiento — 60-95%)
- **Fecha de última auditoría:** 2026-09-17

---

## 1. Misión y Dominio de Negocio

- **Propósito principal:** Asistente de triaje clínico inteligente para servicios de urgencias de Baviera (*Notaufnahmen*). Procesa signos vitales, comorbilidades y sintomatología mediante un modelo aditivo generalizado de "caja de cristal" (Explainable Boosting Machine - EBM) para estratificar en escala ESI (1 a 5) y generar explicaciones clínicas en lenguaje natural verificables en segundos por personal de enfermería.
- **Público objetivo:** Personal de enfermería de triaje (*Triage-Pflegekräfte*), médicos de urgencias (*Notärzte*) y directores de departamento de emergencias.
- **Regulaciones y cumplimiento normativo:**
  - **EU AI Act (Reglamento 2024/1689):** Sistema de IA de Alto Riesgo (Anexo III, Sección 5(a) - triage de emergencias médicas).
  - **EU MDR (Reglamento 2017/745):** Software as a Medical Device (SaMD) Clase IIb (Regla 11, Anexo VIII).
  - **GDPR / DSGVO (Reglamento 2016/679):** Art. 9 (Tratamiento de datos especiales de salud), Art. 25 (Privacidad desde el diseño), Art. 22/Recital 71 (Derecho a explicación significativa).
  - **HL7 FHIR:** Release 5 / Release 4 interoperabilidad hospitalaria.
- **Sensibilidad de datos:** Datos de salud de categoría especial (Art. 9 DSGVO). Pipeline diseñado como *Zero-Cloud PHI Retention* con inferencia matemática local y anonimización/seudonimización.

---

## 2. Glosario del Dominio (Lenguaje Ubicuo)

> Los agentes NUNCA deben asumir ni cambiar estos términos por sinónimos genéricos:

| Término del Negocio | Significado Exacto en Este Proyecto | Qué NUNCA debe confundirse |
|---|---|---|
| **ESI (Emergency Severity Index)** | Escala de triaje de 5 niveles (1: Inmediato/Resucitación, 2: Emergente, 3: Urgente, 4: Menos Urgente, 5: No Urgente). | Nunca invertir la escala (1 es máxima gravedad, 5 es mínima). No confundir con escalas de 3 niveles. |
| **Sub-triaje (Under-triage)** | Asignar prioridad menor a la gravedad real (ej. ESI 2 clasificado como ESI 3/4). Riesgo crítico de morbimortalidad. | Nunca minimizar ni tolerar $> 5.0\%$ en cohortes clínicas (objetivo: $0.0\%$ en casos críticos). |
| **Sobre-triaje (Over-triage)** | Asignar prioridad mayor a la requerida (ej. ESI 4 clasificado como ESI 2). Ineficiencia de recursos hospitalarios. | Distinguir del sub-triaje: el sobre-triaje es seguro pero costoso (umbral aceptable $< 30\%$). |
| **EBM (Explainable Boosting Machine)** | Modelo aditivo generalizado con factores univariados exactos: $g(E[y]) = \beta_0 + \sum f_i(x_i)$. | Nunca reemplazar por modelos opacos de caja negra (MLP, Random Forest profundo) sin explicabilidad exacta. |
| **Conformal Prediction** | Calibración estadística sin distribución con garantía de cobertura finita $1 - \alpha$. Produce conjuntos de predicción $\{ESI_k\}$. | No confundir con la probabilidad softmax ni con intervalos heurísticos de confianza. |
| **Safety Floor (Suelo de Seguridad)** | Reglas deterministas clínicas duras (ej. $SpO_2 < 82\%$, shock) que fuerzan la prioridad e impiden que el ML o el usuario degraden a niveles no urgentes. | No es una simple recomendación; es un override clínico obligatorio por software. |
| **Scaffolded Autonomy** | Asistencia en UI/UX que muestra inductores clínicos sin fatigar con gráficos estadísticos complejos. | No implica automatización total sin supervisión médica (*Human-in-the-Loop* siempre activo). |

---

## 3. Stack Tecnológico Real

- **Lenguaje(s) principal(es):** Python 3.10+ (Backend / ML / Core).
- **Runtime y gestor de paquetes:** Python venv / pip (`requirements.txt`).
- **Framework Backend:** FastAPI (Starlette), Pydantic v2.
- **Modelos y ML:** InterpretML (`ExplainableBoostingClassifier`), Scikit-Learn, Joblib, NumPy, Pandas.
- **Servicios de IA de Terceros (Opcionales):**
  - Featherless.ai (Inferencia serverless de modelos abiertos a temperatura 0 para traducción semántica).
  - ElevenLabs (Clinical Voice AI Engine: TTS multilingüe y aislamiento acústico para enfermería).
- **Infraestructura y Auth:** Keycloak OIDC (RS256 via JWKS), JWT HS256 local para demos, Docker Compose (`docker-compose.keycloak.yml`).

---

## 4. Arquitectura y Convenciones de Código

- **Patrón arquitectónico:** Monolito modular desacoplado (Core fisiológico puro / ML Engine / API Gateway REST FastAPI modular).
- **Estructura de directorios principal:**
  - `core/`: Biomarcadores fisiológicos puros, índices clínicos (NEWS2, PEWS, ROX), contratos HL7 FHIR R5 y reglas de comorbilidad.
  - `ml_engine/`: Entrenamiento EBM, predictor conformal, evaluación estadística y validación clínica externa.
  - `api/`: Controladores y routers FastAPI, esquemas Pydantic, autenticación Keycloak/JWT, middleware de seguridad y endpoints de voz.
  - `services/`: Adaptadores externos (Featherless, ElevenLabs) y parsers clínicos de voz.
  - `data/`: Cohortes sintéticas y de validación externa (`fedmml_cohort_sample.csv`).
- **Límites de líneas por archivo (`AGENTS.md` §3.11):**
  - Componentes y servicios complejos: máx. **400-500 líneas** (todos los archivos modularizados bajo el límite).
  - Componentes simples y contratos: máx. **200-300 líneas**.
- **Convenciones de nomenclatura:**
  - Python: Funciones y variables en `snake_case`, clases en `PascalCase`, constantes en `SCREAMING_SNAKE_CASE`.
  - Variables de entorno: `SCREAMING_SNAKE_CASE`.

---

## 5. Comandos de Verificación y Calidad

- **Linter Python (Ruff):** `ruff check .`
- **Chequeo de tipos Python:** `mypy . --ignore-missing-imports`
- **Tests unitarios Backend:** `python -m pytest`
- **Validación clínica externa:** `python -m ml_engine.external_validation`

---

## 6. Reglas Intocables y Fronteras de Seguridad

1. **Variables de entorno:** Todas las claves de API (Featherless, ElevenLabs, Keycloak, JWT) deben documentarse en `.env.example`. Ningún archivo `.env` se versiona en Git.
2. **Control de commits:** Ningún agente ejecuta `git commit`, `git push` o `git merge` automáticamente (`AGENTS.md` §3.1).
3. **Frontera de Privacidad Cero-PHI:** Ningún identificador directo de paciente (nombres reales, DNI, número de seguro social alemán *Versichertennummer*) puede transmitirse a LLMs de terceros ni almacenarse en texto plano en la cola de triaje sin seudonimización.
4. **Suelo Clínico de Seguridad Inquebrantable:** El sistema nunca permitirá degradar (*downgrade*) una alerta de resucitación (ESI 1 o 2 con fallo fisiológico activo) a categorías no urgentes (ESI 4 o 5) sin justificación médica estricta y rol de médico de emergencias (`physician`).
5. **Aislamiento de Inferencia:** El clasificador EBM y los guardrails operan de forma local y autocontenida sin requerir conectividad de red externa para funcionar en emergencias hospitalarias.
