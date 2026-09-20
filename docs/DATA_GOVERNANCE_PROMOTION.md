# Protocolo de Gobernanza y Promoción de Cohortes de Datos Clínicos

> **Normativas de Referencia:** EU AI Act (Art. 10 — Gobernanza de Datos y Calidad de Datasets), DSGVO/GDPR (Art. 9 — Datos de Salud), AGENTS.md (§0, §1, §3).  
> **Ámbito:** Pipeline de Datos para Triaje de Urgencias (Notaufnahmen) — Múnich / Baviera.

---

## 1. Zonas de Datos y Ciclo de Vida

El almacenamiento de cohortes clínicas se estructura en 5 zonas aisladas y estrictamente controladas:

```
[ Ingesta Externa ]
        │
        ▼
┌──────────────────┐
│  1. QUARANTINE   │  Cohortes recién recibidas. Sin validar. Prohibido acceso a entrenamiento.
└─────────┬────────┘
          │ (Gate 1: Verificación de Integridad Criptográfica y Evaluación PHI)
          ▼
┌──────────────────┐
│     2. RAW       │  Inmutable, de solo lectura. Hash SHA-256 verificado. Fuente de verdad.
└─────────┬────────┘
          │ (Gate 2: Validación Fail-Closed, Rangos Fisiológicos y Columnas Prohibidas)
          ▼
┌──────────────────┐
│   3. CURATED     │  Limpio, estandarizado, sin imputaciones silenciosas, libre de fuga de datos.
└─────────┬────────┘
          │ (Gate 3: Partición Agrupada por Paciente y Aislamiento de Splits)
          ├──────────────────────────────────┐
          ▼                                  ▼
┌──────────────────┐               ┌──────────────────┐
│   4. TRAINING    │               │  5. EVALUATION   │
│ (Train & Calib)  │               │ (Holdout/Centro) │
└──────────────────┘               └──────────────────┘
```

---

## 2. Definición de las 5 Zonas

1. **`quarantine/` (`PromotionZone.QUARANTINE`)**:
   - **Propósito:** Zona de aterrizaje temporal para cualquier dataset entrante (sintético, multicéntrico o de benchmarking).
   - **Restricción:** Aislado por completo de los scripts de entrenamiento (`train_ebm.py`) y evaluación (`evaluate.py`). Ningún modelo puede leer desde esta zona.
   - **Estado PHI:** Obligatoriamente `PENDING_REVIEW` hasta que se certifique la ausencia total de identificadores directos.

2. **`raw/` (`PromotionZone.RAW`)**:
   - **Propósito:** Almacén maestro de solo lectura (*immutable source of truth*).
   - **Garantías:** Integridad sellada mediante hash SHA-256 de 64 caracteres hexadecimales. Permisos de archivo bloqueados para escritura.

3. **`curated/` (`PromotionZone.CURATED`)**:
   - **Propósito:** Datasets que han superado todas las pruebas unitarias fisiológicas y sintácticas.
   - **Garantías:** Sin valores nulos en signos vitales (política *zero silent imputation*), sin ceros centinela y sin columnas prohibidas para triaje inicial.

4. **`training/` (`PromotionZone.TRAINING`)**:
   - **Propósito:** Subconjuntos de entrenamiento y calibración conformal (`train` y `calibration`).
   - **Garantías:** Generados obligatoriamente mediante partición agrupada por paciente (`patient_grouped_split`).

5. **`evaluation/` (`PromotionZone.EVALUATION`)**:
   - **Propósito:** Cohortes selladas para evaluación ciega, evaluación temporal prospectiva o validación multicéntrica externa (OOD).
   - **Garantías:** 0% de coincidencia de `patient_id` con la zona de entrenamiento.

---

## 3. Criterios y Gates de Promoción

Para promover una cohorte de una zona a la siguiente, un *Data Steward* humano debe verificar los siguientes criterios:

### Gate 1: De `quarantine` a `raw`
- [ ] **Cálculo de Hash SHA-256:** Ejecutar `compute_file_sha256(filepath)` y verificar concordancia exacta con la fuente emisora.
- [ ] **Control de Tamaño:** Comprobar `size_bytes` exacto reportado.
- [ ] **Auditoría PHI (GDPR Art. 9):** Ejecutar escaneo automatizado y revisión manual confirmando estado `PASSED_NO_PHI` (sin nombres, direcciones, números de seguro *Versichertennummer*, teléfonos ni fechas exactas de nacimiento).
- [ ] **Creación de Manifiesto:** Generar el archivo `manifest.json` asociado usando `CohortManifest`.
- [ ] **Firma de Steward:** Asignar `responsible_steward` registrado.

### Gate 2: De `raw` a `curated`
- [ ] **Ejecución de Validador Fail-Closed:** Ejecutar `validate_triage_dataframe(df)`.
- [ ] **Cero Imputación Silenciosa:** Confirmar ausencia de nulos en columnas requeridas (`age`, `heart_rate`, `systolic_bp`, `diastolic_bp`, `respiratory_rate`, `spo2`, `temperature_c`).
- [ ] **Ausencia de Ceros Centinela:** Verificar que no existan valores `0.0` en frecuencia cardíaca, presiones arteriales o saturación.
- [ ] **Límites Fisiológicos Estrictos:** Todos los registros deben respetar los rangos fisiológicos y la restricción hemodinámica `systolic_bp > diastolic_bp`.
- [ ] **Detección de Fuga de Datos (Leakage):** Verificar ausencia total de columnas prohibidas:
  - Notas clínicas (`nurse_notes`, `clinical_notes`, etc.).
  - Laboratorios (`troponin`, `lactate`, `crp`, etc.).
  - Disposición (`admission`, `discharge`, `icu_transfer`, etc.).
  - Tratamientos (`intubation`, `cpr`, `medication`, etc.).
  - Resultados posteriores (`ed_los`, `final_diagnosis`, etc.).
  - Marcas de tiempo usadas como feature predictiva (`arrival_hour`, `intake_timestamp`).
  - Identificadores personales directos.

### Gate 3: De `curated` a `training` / `evaluation`
- [ ] **Partición Agrupada por Paciente:** Prohibido el split aleatorio por filas. Ejecutar `patient_grouped_split(...)` o `center_grouped_split(...)`.
- [ ] **Verificación Criptográfica y Lógica de Aislamiento:** Ejecutar `verify_split_isolation({"train": train_df, "calibration": calib_df, "evaluation": eval_df})`. La intersección de identificadores de paciente debe ser exactamente $\emptyset$.
- [ ] **Actualización del Manifiesto:** Registrar `promotion_zone = PromotionZone.TRAINING` o `PromotionZone.EVALUATION` con versión actualizada.
- [ ] **Autorización Humana:** Conforme a `AGENTS.md` §4.2, la promoción no se ejecuta de forma autónoma; requiere aprobación documentada del responsable técnico/clínico.

---

## 4. Estado de Ejecución

> [!IMPORTANT]
> Siguiendo la restricción explícita del usuario, **no se ha ejecutado ninguna promoción de archivos ni movimiento de datasets** en esta fase. Los manifiestos, validadores y particionadores quedan implementados de forma modular en `core/data_governance/` listos para ser invocados bajo supervisión humana.

