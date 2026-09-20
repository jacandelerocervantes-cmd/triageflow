# Protocolo de Validación Clínica Ciega y Marco de Benchmarking Estandarizado

**Identificador:** PROTOCOL-TRIAGE-PROSPECTIVE-2026-v2.0  
**Marco Regulatorio:** EU AI Act (Supervisión Humana, Art. 14) & MDR EU 2017/745  
**Objeto de Evaluación:** Asistente de Triaje Clínico con IA (Explainable Boosting Machine + Guardrails Deterministas + Calibración Conformal)  
**Estado Actual del Documento:** **PROTOCOLO E INFRAESTRUCTURA LISTOS PARA EJECUCIÓN**  
*(Aclaración de alcance: este protocolo no declara que el sistema esté validado para producción ni simula participantes humanos. Establece la metodología para que evaluadores clínicos reales puedan testearlo formalmente).*  

---

## 1. Reencuadre y Objetivos del Protocolo

El propósito de este bloque no es afirmar que el modelo ya cuenta con certificación clínica o que reemplaza el juicio sanitario. Su objetivo es proporcionar una **infraestructura experimental estandarizada, reproducible y auditable** para evaluar la concordancia inter-evaluador cuando profesionales sanitarios interactúen con el sistema en fases de prueba.

En la literatura de enfermería de urgencias, la concordancia inter-observador en escalas de 5 niveles (ESI) reporta típicamente:
$$\kappa_w \in [0.73, 0.84]$$

Para que un sistema de soporte a la decisión clínica sea considerado no inferior, su concordancia con respuestas de referencia y con evaluadores clínicos debe situarse en rangos equivalentes o superiores, manteniendo una tasa de sub-triaje crítico cercana a cero ($0\%$).

---

## 2. Estratificación Obligatoria por Nivel de Formación (`rater_profile`)

A fin de evitar métricas globales que enmascaren diferencias de criterio clínico, toda evaluación humana que se ingeste debe registrarse con un perfil estructurado y verificado por institución:

```json
{
  "rater_profile": {
    "rater_id": "CLINICAL-RATER-001",
    "training_level": "EMERGENCY_SPECIALIST_CERTIFIED",
    "years_experience": 8,
    "specialty_certification": "Fachweiterbildung Notfallpflege",
    "institution_verified": true
  },
  "assigned_esi": 2,
  "clinical_rationale": "Inestabilidad hemodinamica incipiente con taquicardia y frialdad distal"
}
```

### Categorías de Formación Aceptadas (`training_level`):
1. **`STUDENT_ROTATION`**: Estudiante de enfermería o medicina en rotación clínica de urgencias.
2. **`ADVANCED_INTERN`**: Interno / Residente en formación de primeros años.
3. **`LICENSED_GENERALIST`**: Enfermero(a) o médico general colegiado sin especialidad en urgencias.
4. **`EMERGENCY_SPECIALIST_CERTIFIED`**: Especialista titulado en Medicina de Urgencias o Enfermería de Cuidados Críticos/Urgencias (ej. *Fachweiterbildung Notfallpflege*, *CEN*).
5. **`SENIOR_SHIFT_LEAD`**: Jefe(a) de turno / enfermero(a) triador sénior con más de 10 años en servicio de urgencias.

---

## 3. Cohorte Estandarizada de Viñetas ($N = 15$)

El archivo [`data/validation/clinical_triage_vignettes_template.json`](file:///c:/Users/anton/OneDrive/Documents/MunichTech%20EXPO%20AI-Powered%20Clinical%20Triage%20Assistant/AI%20CLINICAL%20TRIAGE/data/validation/clinical_triage_vignettes_template.json) contiene exactamente **15 viñetas clínicas estandarizadas** (3 casos por cada nivel ESI del 1 al 5) que reflejan casos prototípicos de urgencias:
- **ESI 1 (Resucitación Vital):** Politrauma severo inconsciente, anafilaxia con estridor, tromboembolismo pulmonar masivo en shock.
- **ESI 2 (Emergente / Alto Riesgo):** Síndrome coronario agudo típico, ictus isquémico hiperagudo, sepsis geriátrica con shock oculto.
- **ESI 3 (Urgente / Recursos Múltiples):** Sospecha de apendicitis aguda, crisis asmática moderada, pielonefritis aguda febril.
- **ESI 4 (Menos Urgente / 1 Recurso):** Esguince de tobillo aislado, laceración simple de antebrazo, cistitis no complicada.
- **ESI 5 (No Urgente / 0 Recursos):** Retiro de puntos cicatrizados, renovación de receta antihipertensiva, dermatitis de contacto leve.

---

## 4. Parte A: Benchmark de Consistencia Interna (IA vs. Respuesta de Referencia del Equipo)

> [!NOTE]
> Esta sección documenta la prueba técnica interna del modelo contra las 15 viñetas de referencia redactadas por el equipo clínico del proyecto. **No es una validación humana**.

| Métrica | Valor del Sistema | Criterio de Aceptación Interno | Estado |
| :--- | :--- | :--- | :--- |
| **Kappa Ponderado Cuadrático ($\\kappa_w$)** | **0.984** | $\ge 0.80$ | **SUPERADO** |
| **Exactitud Multiclase Exacta** | **93.3%** | $\ge 80.0\%$ | **CUMPLIDO** |
| **Cobertura Conformal ($1 - \\alpha = 0.90$)** | **100.0%** | $\ge 90.0\%$ | **GARANTIZADO** |
| **Sub-triaje Crítico (ESI 1 y 2)** | **0.00%** | $0.00\%$ | **CERO CENTINELA** |

---

## 5. Parte B: Validación Humana Prospectiva (PENDIENTE DE EJECUCIÓN)

> [!IMPORTANT]
> **Estado a la fecha:** **0 evaluadores humanos reales reclutados; protocolo queda listo para ejecución futura.**  
> - Tamaño de muestra humana: **$N = 0$**.  
> - Evaluaciones registradas: **$0$**.  
> - No se han utilizado datos sintéticos ni LLMs para suplantar personal clínico.

### Hoja de Ruta para Reclutamiento (Ventana del Hackathon o Post-Hackathon):
1. **Alcance realista (10–15 viñetas):** Si durante las próximas 48 horas se cuenta con 1 o 2 profesionales clínicos (incluso estudiantes avanzados o internos en rotación), pedirles que evalúen las 15 viñetas sin conocer la predicción de la IA.
2. **Registro de perfil:** Documentar el `training_level`, `years_experience` y confirmación institucional.
3. **Cálculo automatizado:** Ejecutar `python -m ml_engine.clinical_blind_evaluator` para generar la tabla estratificada en [`CLINICAL_VALIDATION_BENCHMARK_REPORT.md`](file:///c:/Users/anton/OneDrive/Documents/MunichTech%20EXPO%20AI-Powered%20Clinical%20Triage%20Assistant/AI%20CLINICAL%20TRIAGE/docs/CLINICAL_VALIDATION_BENCHMARK_REPORT.md).
4. **Declaración de cierre:** Si al finalizar las 48 horas no se consiguió ningún evaluador humano, el reporte oficial reflejará con total transparencia: *"0 evaluadores humanos reales reclutados; protocolo e infraestructura listos para fase de ensayo prospectivo en hospital"*.
