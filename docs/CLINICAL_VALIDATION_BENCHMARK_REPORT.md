# Reporte de Validación Clínica: Consistencia Interna y Protocolo Humano Prospectivo

**Identificador:** CLINICAL-REPORT-TRIAGE-2026  
**Fecha:** September 2026  
**Marco Regulatorio:** EU AI Act (Art. 14 Supervisión Humana) & MDR 2017/745  
**Estado General:** **PROTOCOLO E INFRAESTRUCTURA LISTOS PARA EJECUCIÓN PROSPECTIVA** (No validado para producción clínica autónoma)  
**Tamaño de Cohorte de Viñetas:** N = 15 viñetas estandarizadas (3 por cada nivel ESI 1–5)  

---

## Parte A: Benchmark de Consistencia Interna (IA vs. Respuestas de Referencia Escritas por el Equipo)

> [!NOTE]
> Esta sección evalúa la consistencia interna entre el modelo Explainable Boosting Machine (+ Safety Floor determinista) y las respuestas de referencia estandarizadas según la guía clínica ESI Versión 4. **No constituye ni reemplaza una validación con personal médico real.**

| Métrica | Valor Obtenido | Objetivo de Diseño | Estado |
| :--- | :--- | :--- | :--- |
| **Kappa Ponderado Cuadrático ($\kappa_w$)** | **0.9841** | $\ge 0.80$ | **CONCORDANCIA ALTA** |
| **Exactitud Multiclase Exacta** | **93.3%** | $\ge 80.0\%$ | **CUMPLIDO** |
| **Cobertura Conformal ($1-\alpha=0.90$)** | **93.3%** | $\ge 90.0\%$ | **GARANTIZADO** |
| **Tasa de Sub-Triaje Crítico (ESI 1 y 2)** | **0.0%** | $0.00\%$ | **CERO CENTINELA** |

---

## Parte B: Validación Humana Prospectiva (PENDIENTE DE EJECUCIÓN)

> [!IMPORTANT]
> **Estado de Reclutamiento:** **0 evaluadores humanos reales reclutados a la fecha; protocolo queda listo para ejecución futura.**  
> **Evaluadores humanos reales reclutados:** `0`  
> **Evaluaciones clínicas registradas:** `0`  
> **Regla de Integridad:** Queda terminantemente prohibido simular personal de enfermería o médicos mediante modelos LLM o generadores sintéticos. Si no se consiguen evaluadores antes del cierre del evento, este indicador permanecerá en $N=0$ y el protocolo quedará documentado como infraestructura de prueba lista para investigación futura.

### Estratificación por Nivel de Formación Clínica

La infraestructura soporta el registro de evaluadores categorizados según su jerarquía profesional verificada por institución:

| Nivel de Formación (`training_level`) | Evaluaciones Registradas | Evaluadores Únicos | $\kappa_w$ vs Referencia | Estado de Recolección |
| :--- | :--- | :--- | :--- | :--- |
| `STUDENT_ROTATION` | 0 | 0 | — | Pendiente |
| `ADVANCED_INTERN` | 0 | 0 | — | Pendiente |
| `LICENSED_GENERALIST` | 0 | 0 | — | Pendiente |
| `EMERGENCY_SPECIALIST_CERTIFIED` | 0 | 0 | — | Pendiente |
| `SENIOR_SHIFT_LEAD` | 0 | 0 | — | Pendiente |

---

## 3. Instrucciones de Ingesta para Evaluadores Reales (Próximas 48h o Futuro)

Si se incorpora 1 o 2 profesionales clínicos reales (estudiante avanzado, interno o especialista):
1. Proporcionar las viñetas de [`clinical_triage_vignettes_template.json`](file:///c:/Users/anton/OneDrive/Documents/MunichTech%20EXPO%20AI-Powered%20Clinical%20Triage%20Assistant/AI%20CLINICAL%20TRIAGE/data/validation/clinical_triage_vignettes_template.json).
2. Insertar en el array `evaluations` de cada viñeta el objeto con:
   - `rater_profile`: `rater_id`, `training_level`, `years_experience`, `institution_verified`.
   - `assigned_esi`: número del 1 al 5.
3. Ejecutar `python -m ml_engine.clinical_blind_evaluator` para actualizar automáticamente la tabla estratificada anterior con los datos empíricos reales.
