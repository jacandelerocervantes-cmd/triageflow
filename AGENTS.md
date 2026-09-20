# AGENTS.md — Contrato de Gobernanza Técnica del Asistente de Triaje Clínico

> **Ámbito:** Asistente de Triaje Clínico con IA Explicable (MunichTech EXPO Hackathon)  
> **Directorio Raíz:** `AI CLINICAL TRIAGE`  
> **Fuente de Verdad:** Todas las herramientas de asistencia agéntica (Google Antigravity, Claude Code, GitHub Copilot) deben someterse a este contrato.

---

## 0. Principio Metodológico: Diseño vs. Integración
1. **Separación de Ciclos:** Las decisiones de arquitectura clínica, formulación matemática y modelos de datos se definen y aprueban explícitamente en conversaciones de diseño antes de escribir código.
2. **Explicabilidad Obligatoria (Regla Hackathon):** Ningún componente de clasificación clínica puede operar como caja negra opaca. Todo modelo predictivo debe exponer sus factores causales y permitir la verificación por parte del personal de enfermería en segundos.
3. **Rol del LLM:** El LLM actúa exclusivamente a temperatura cero como traductor lingüístico de los pesos causales del modelo matemático determinista (EBM). No emite diagnósticos médicos autónomos.

---

## 1. Restricciones Arquitectónicas Fundamentales
1. **Independencia de Capas:**
   - `core/fhir/`: Modelos de datos conformes a HL7 FHIR R5 sin dependencias del framework web ni de algoritmos de ML.
   - `core/hemodynamics.py`: Funciones puras para cálculo de biomarcadores fisiológicos (Shock Index, MAP, qSOFA).
   - `ml_engine/`: Pipeline de aprendizaje de caja de cristal (EBM) independiente de la capa de transporte HTTP.
   - `api/`: Capa de transporte FastAPI que orquesta las llamadas y valida las entradas con esquemas FHIR.

2. **Límite Estricto de Líneas por Archivo (Regla Dura §3.11):**
   - Archivos de alta complejidad (orquestadores, lógica de ML, stores de estado): **máximo 400–500 líneas**.
   - Archivos de baja complejidad (esquemas de datos, contratos FHIR, componentes visuales): **máximo 200–300 líneas**.
   - Si un archivo se acerca al límite, se modulariza obligatoriamente en submódulos hermanos.

3. **Tipado Estricto Obligatorio:**
   - Python: Pydantic v2 con validación estricta y null-safety. Prohibido el uso de `Any` sin justificación documentada.
   - Nomenclatura: Entidades en `PascalCase`, funciones y campos en `snake_case`, constantes en `SCREAMING_SNAKE_CASE`. Código en inglés, documentación y explicaciones clínicas en español y alemán.

---

## 2. Estándares Clínicos y Éticos
1. **Interoperabilidad:** Exclusivamente **HL7 FHIR Release 5** (`Patient`, `Observation`, `Condition`, `Encounter`, `RiskAssessment`).
2. **Seguridad del Paciente (Safety Guardrails):**
   - Sobrecálculo de seguridad: el sub-triaje de pacientes críticos (ESI 1 y 2) está estrictamente penalizado.
   - Reglas duras de override para signos vitales críticos ($SpO_2 < 90\%$, shock evidente, inconsciencia) que prevalecen sobre cualquier inferencia estadística.
3. **Privacidad de Datos:** Cumplimiento total con GDPR. El dataset utilizado es 100% sintético y libre de PHI (*Protected Health Information*).

---

## 3. Políticas Operativas de Seguridad
1. **Compromisos Git:** Nunca ejecutar `git commit` o `git push` automáticos. El control de versión lo aprueba siempre un humano.
2. **Protección de Secretos:** Prohibido leer, mostrar o versionar archivos `.env` o credenciales.
3. **Verificación Previa a Cierre:** Toda tarea se valida con pruebas automatizadas (`pytest`) antes de considerarse completa.
