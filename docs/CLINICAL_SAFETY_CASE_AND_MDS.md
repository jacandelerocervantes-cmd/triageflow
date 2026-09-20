# Clinical Safety Case and Minimum Data Set (MDS) Technical Contract

> **Documento:** `docs/CLINICAL_SAFETY_CASE_AND_MDS.md`  
> **Estado:** Borrador de Arquitectura Técnica y Seguridad — **Pendiente de Aprobación Formal por Comité Clínico, Regulatorio, Ético y Delegado de Protección de Datos (DPO)**.  
> **Clasificación Regulatoria Preliminar:** Clasificación regulatoria preliminar pendiente de evaluación formal conforme al propósito previsto, el riesgo, la jurisdicción aplicable, el MDR, el AI Act y la revisión de especialistas regulatorios. **No se afirma certificación, conformidad, aprobación ni cumplimiento en esta etapa.**  
> **Marco Normativo de Referencia (en evaluación):** EN ISO 14971 (Gestión de Riesgos en Productos Sanitarios), IEC 62304 (Software de Dispositivos Médicos), HL7 FHIR Release 5, Reglamento General de Protección de Datos (UE 2016/679 - RGPD).

---

## 1. Alcance, Propósito Previsto y Límites del Sistema

### 1.1 Propósito Previsto (Intended Purpose) y Marco de Clasificación
1. **Propósito Previsto:** El Asistente de Triaje Clínico con IA (*AI Clinical Triage Assistant*) es un sistema de soporte a la decisión clínica (*Clinical Decision Support System - CDSS*) concebido exclusivamente para asistir al personal de enfermería de triaje (*Triage-Pflegekräfte*) y médicos de urgencias (*Notärzte*) en la priorización y estratificación de agudeza en servicios de urgencias (*Notaufnahmen*).
2. **Esquema Primario de Clasificación:** El marco de estratificación base y primario del sistema es la escala **Emergency Severity Index (ESI v4)** (categorización clínica de 5 niveles).
3. **Rol de las Directrices Manchester Triage System (MTS):** Las directrices del Manchester Triage System (MTS Baviera) se contemplan únicamente como **marco de referencia contextual y operativo** para la integración con los flujos de trabajo locales de urgencias hospitalarias en Alemania.
4. **Prohibición de Traducción Algorítmica Automática:** **Queda terminantemente prohibida cualquier traducción o mapeo algorítmico automático entre niveles ESI y categorías o diagramas de flujo de MTS sin una validación clínica formal, protocolización reglamentaria y aprobación explícita de los comités de urgencias de la jurisdicción hospitalaria aplicable.**

### 1.2 Límites de Seguridad Estrictos y Ámbitos Fuera de Uso (Non-Intended Use)
1. **Apoyo Profesional, no Diagnóstico Autónomo:** El sistema calcula recomendaciones de agudeza explicables basadas en modelos aditivos transparentes (Explainable Boosting Machines - EBM) y guardrails deterministas. **No emite diagnósticos médicos, prescripciones terapéuticas ni altas médicas de forma autónoma.** La decisión final y la responsabilidad asistencial recaen siempre en el profesional sanitario colegiado.
2. **Interfaz de Paciente Exclusiva de Pre-Registro e Investigación:** La interfaz orientada a pacientes (kiosko o admisión guiada) tiene como única finalidad la captura preliminar de datos para investigación y facilitación de la anamnesis. **Está estrictamente prohibido que la interfaz de paciente comunique niveles ESI numéricos, diagnósticos, recomendaciones de tratamiento, pronósticos o tiempos de espera estimados.** Asimismo, se prohíbe terminantemente emitir falsas confirmaciones de recepción clínica (como mensajes que insinúen que un médico ya está revisando su caso).
3. **Autonomía Local y Modo Desconectado (Offline-First):** El núcleo de inferencia EBM, el motor de guardrails fisiológicos y el cálculo de índices clínicos locales se ejecutan de manera 100% local en la infraestructura hospitalaria sin dependencia de conectividad externa. Las APIs externas (como transcripción de voz o LLM para narrativas) son complementos secundarios; si fallan o quedan inaccesibles, el sistema conmuta inmediatamente a plantillas deterministas locales sin degradar la seguridad del triaje. **La caída del núcleo local, la pérdida de persistencia transaccional o la degradación de la autenticación fuerzan inmediatamente el flujo a triaje manual seguro (*fail-closed*), sin asignar ESI de forma automática.**
4. **Filtro Kalman como Hipótesis de Investigación Futura:** La modelización mediante Filtro Kalman se documenta exclusivamente como una **hipótesis de investigación preliminar sujeta a estudio, no como una decisión tecnológica aprobada**. **Está terminantemente prohibido utilizar el Filtro Kalman en triaje inicial de admisión, producción clínica asistencial, asignación de etiquetas ESI o imputación silenciosa de constantes vitales faltantes.**

---

## 2. Minimum Data Set (MDS), Metadatos y Gestión de Datos Faltantes

Para que un encuentro clínico sea elegible para recomendación de triaje automatizada, debe recopilarse el siguiente conjunto mínimo de datos. Cualquier omisión en el núcleo vital bloquea el motor y deriva a triaje manual.

### 2.1 Especificación del Conjunto Mínimo de Datos (MDS)

| Variable | Tipo de Dato | Unidad Canónica | Rango Plausible Propuesto *(No Aprobado)* | Obligatorio para CDSS |
| :--- | :--- | :--- | :--- | :--- |
| `patient_id` | String seudonimizado | N/A | Validación de identidad y enlace a encounter | Sí |
| `encounter_id` | UUIDv4 | N/A | Identificador único de episodio activo | Sí |
| `age` / `age_group` | Float / Enum | Años (decimales) | 0.0 – 125.0 años | Sí |
| `chief_complaint` | String estructurado | SNOMED CT / Texto | Mínimo 3 caracteres validados | Sí |
| `consciousness` | Enum (AVPU / GCS) | Escala estandarizada | Alert, Voice, Pain, Unresponsive / 3–15 | Sí |
| `heart_rate` | Float | bpm | 20.0 – 300.0 bpm | Sí |
| `systolic_bp` | Float | mmHg | 40.0 – 280.0 mmHg | Sí |
| `diastolic_bp` | Float | mmHg | 20.0 – 180.0 mmHg | Sí |
| `respiratory_rate` | Float | rpm (breaths/min) | 4.0 – 80.0 rpm | Sí |
| `spo2` | Float | % | 40.0 – 100.0 % | Sí |
| `temperature` | Float | Unidad explícita (°C) | 28.0 – 45.0 °C (si declarada °C) | Sí |
| `supplemental_oxygen` | Enum / Boolean | `room_air`, `low_flow`, `high_flow`, `venturi`, `invasive` | Categoría de soporte respiratorio | Sí (Obligatorio para NEWS2) |
| `pain_score` | Float / Null | EVA (0–10) | 0.0 – 10.0 (Null si no evaluado) | Opcional (`null/unknown`) |

> [!WARNING]
> **Aviso de Gobernanza de Datos:**
> 1. El campo `pain_score` debe admitir `null/unknown` como valor por defecto ante ausencia de captura. **El valor numérico `0.0` representa estrictamente "dolor reportado como cero", jamás "dato ausente".**
> 2. Los rangos y umbrales numéricos en esta tabla son **propuestas preliminares no aprobadas**, sujetas al Registro de Parámetros Clínicos Versionado.

### 2.2 Metadatos Obligatorios por Medición de Signo Vital
Cada observación fisiológica incorporada al MDS debe registrarse con la siguiente estructura inmutable de metadatos:
- `original_value`: Cadena de texto exacta tal como fue introducida en la interfaz o emitida por el dispositivo sensor (permite auditar errores tipográficos, formato y delimitadores).
- `original_unit`: Cadena con la unidad de medida declarada explícitamente en la captura (`mmHg`, `bpm`, `°C`, `°F`, `%`, etc.).
- `canonical_value`: Valor numérico normalizado en unidades estándar métricas/clínicas **únicamente si la unidad y el valor fueron validados sin ambigüedad**; de lo contrario, debe permanecer como `null`.
- `timestamp`: Marca de tiempo ISO 8601 con offset UTC explícito e indicador de sincronización horaria del sistema capturador (ej. sincronización NTP confirmada).
- `source`: Canal de captura (`manual_nurse_entry`, `bedside_monitor_philips`, `vital_spot_welch_allyn`, `patient_kiosk`).
- `device_info`: Identificador del dispositivo, modelo, número de serie o `unknown`.
- `quality`: Bandera estricta de fiabilidad (`verified_clinical`, `artifact_suspected`, `patient_reported/unverified`, `invalid_measurement`, `uncertain_units`).
- `operator_id`: Identificador del profesional sanitario autenticado o sistema que realizó la captura.
- `measurement_sequence`: Entero secuencial monotónico por encuentro clínico para detectar y gestionar lecturas fuera de orden temporal (*out-of-order measurements*).

> [!IMPORTANT]
> **Regla de Inmutabilidad, Preservación de Evidencia y Datos de Paciente:**
> - **Preservación Inmutable de Evidencia:** Las observaciones originales jamás se sobreescriben ni se eliminan. Un valor inválido, conflictivo o crítico nunca se descarta silenciosamente: **se preserva íntegramente como dato crudo en el repositorio de auditoría inmutable**, se fija `canonical_value = null`, se bloquea la inferencia algorítmica y se genera el correspondiente evento auditable.
> - **Datos de Paciente:** Todo dato ingresado a través de interfaces de paciente se cataloga como `patient_reported/unverified` y NO habilita el triaje automatizado hasta que sea verificado y confirmado presencialmente por un profesional sanitario.

### 2.3 Manejo Estricto de Unidades, Ambigüedades y Coherencia Fisiológica
1. **Eliminación Total de Conversión o Inferencia Automática:** Se prohíbe terminantemente que el sistema asuma o infiera unidades ausentes.
   - **Regla Fundamental de Temperatura:** **Nunca se debe asumir que un valor como `35` significa Celsius o Fahrenheit.** En la escala Celsius, $35.0^\circ\text{C}$ representa hipotermia (**un valor clínicamente crítico que requiere evaluación presencial inmediata**, sujeto al protocolo clínico que resulte aprobado por la Dirección Médica); en Fahrenheit, $35.0^\circ\text{F}$ ($1.67^\circ\text{C}$) es incompatible con la vida humana y denota un error de captura o instrumento. Asumir la unidad sin confirmación explícita induce riesgos inaceptables de sub-triaje o sobre-triaje.
2. **Tratamiento de Incertidumbre y Conflicto:** Si la unidad de medida está ausente, es ambigua, existe discrepancia entre la unidad declarada y el valor numérico, o la medición es fisiológicamente imposible:
   - Se conserva el valor crudo en `original_value` y se registra en la pista de auditoría.
   - Se asigna `canonical_value = null`.
   - Se clasifica `quality` como `uncertain_units` o `invalid_measurement`.
   - Se bloquea la emisión de cualquier recomendación ESI automatizada.
   - Se solicita confirmación/repetición presencial inmediata al operador.
   - El estado de elegibilidad conmuta de inmediato a `critical_measurement_recheck` o `manual_triage_required`.

### 2.4 Requisitos para el Cálculo de Índices Clínicos (NEWS2, qSOFA, ROX, PEWS)
1. **Cálculo Condicionado a Completitud Total:** Índices fisiológicos como NEWS2, qSOFA, ROX o PEWS **únicamente se calculan cuando el 100% de sus variables requeridas y sus metadatos asociados están presentes, validados y vigentes**.
2. **Requisito Explícito de Oxígeno Suplementario para NEWS2:** El cálculo de NEWS2 requiere de forma mandatoria conocer si el paciente respira aire ambiente o recibe soporte de oxígeno (`supplemental_oxygen` / `respiratory_support`). Si este dato está ausente o no verificado, NEWS2 no puede calcularse.
3. **Estado `not_computable` y Prohibición de Imputación:** Ante cualquier variable faltante o incierta, el índice clínico debe registrarse explícitamente como `not_computable`. **Queda terminantemente prohibido imputar valores normales, medianas o valores por defecto para permitir el cálculo de un índice.**

### 2.5 Identidad, Enlace a Encounter, Integridad Temporal y Deduplicación
1. **Verificación de Enlace Paciente-Encounter:** La validación de identidad no se basa en un simple patrón regex. Se exige la comprobación criptográfica o contra el directorio central de un `encounter_id` activo, asociado a un `patient_id` verificado, con trazabilidad del profesional capturador. **Está estrictamente prohibido procesar datos huérfanos o reutilizar constantes vitales entre distintos encuentros clínicos.**
2. **Deduplicación Multidimensional:** La detección de duplicados evalúa la tupla completa: `(patient_id, encounter_id, variable_type, source, device_info, timestamp, original_value, measurement_sequence)`. Mediciones con idéntica marca temporal pero fuentes contradictorias se derivan a revisión manual.
3. **Manejo de Tiempos Anómalos y Desincronización de Reloj:**
   - **Reloj No Sincronizado / Timestamps Futuros:** Toda medición con timestamp posterior a la hora del servidor (conforme al parámetro operativo propuesto `PARAM-TECH-CLOCK-01`) o procedente de un cliente sin sincronización horaria verificada no se descarta; se preserva su valor crudo en la pista de auditoría inmutable, se fija `canonical_value = null`, se bloquea la inferencia y transiciona a `manual_triage_required`.
   - **Timestamps Caducos:** Las mediciones cuya antigüedad supere la ventana de validez clínica (propuesta preliminar `PARAM-TTL-01`) se conservan en histórico, se marcan como caducadas y conmutan a `needs_measurement` requiriendo nueva toma.
   - **Mediciones Fuera de Orden:** Si una medición llega con `measurement_sequence` retrasada respecto a una medición previa más reciente, se registra en crudo con auditoría temporal y se exige confirmación manual del estado actual del paciente antes de actualizar índices agregados.

### 2.6 Máquina de Estados de Elegibilidad del Paciente

```mermaid
stateDiagram-v2
    [*] --> IngestaDatos
    IngestaDatos --> needs_measurement : Constantes faltantes o caducadas
    IngestaDatos --> critical_measurement_recheck : Conflicto de unidad, ambigüedad o valor extremo
    IngestaDatos --> manual_triage_required : Inversión hemodinámica, error de reloj o desincronización
    IngestaDatos --> eligible_for_automated_triage : MDS completo, validado y verificado por profesional

    critical_measurement_recheck --> eligible_for_automated_triage : Confirmación presencial validada
    critical_measurement_recheck --> manual_triage_required : Persistencia de incoherencia o rechazo

    eligible_for_automated_triage --> [*] : Inferencia EBM + Guardrails deterministas
    manual_triage_required --> [*] : Triaje manual 100% asistencial
```

- **`eligible_for_automated_triage`:** MDS completo, metadatos verificados por profesional sanitario, constantes vigentes dentro de la ventana temporal clínica, coherencia hemodinámica estricta ($PAS > PAD$) y ausencia de conflictos de unidades.
- **`needs_measurement`:** Falta al menos una constante vital del MDS o una medición ha caducado. El sistema no infiere ni calcula ESI; solicita la toma de la variable ausente preservando los datos previos.
- **`critical_measurement_recheck`:** Detección de conflicto de unidad (ej. ausencia de unidad en temperatura), medición en zona extrema o sospecha de artefacto que requiere confirmación o repetición clínica.
- **`manual_triage_required`:** Contradicciones hemodinámicas graves ($PAS \le PAD$), timestamps futuros o desincronizados, fallo en la verificación del encuentro o interrupción de la persistencia/autenticación. Se preserva toda la evidencia cruda y se deriva a atención presencial.

---

## 3. Registro de Parámetros Versionado (Propuestas No Aprobadas) y Guardrails

### 3.1 Registros de Parámetros Versionados (Estado: Propuestas No Aprobadas)
> [!CAUTION]
> **ESTADO DE GOBERNANZA: PROPUESTAS TÉCNICAS Y OPERATIVAS NO APROBADAS**  
> Todos los umbrales numéricos, ventanas de tiempo, tolerancias técnicas y reglas clínicas que se detallan a continuación son **propuestas preliminares de trabajo**. Ningún valor es definitivo ni cuenta con aprobación clínica, regulatoria, ética ni de ciberseguridad. Su uso en producción queda estrictamente suspendido hasta la validación formal y firma de los responsables designados.

#### 3.1.1 Registro de Parámetros Clínicos Versionado (Propuestas No Aprobadas)

| ID Parámetro | Nombre del Parámetro | Valor Propuesto *(No Aprobado)* | Justificación Clínica Preliminar | Especialidad Médica Responsable | Estado de Aprobación |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PARAM-TTL-01` | Ventana de caducidad de signos vitales | 30 minutos | Límite temporal de vigencia para triaje de admisión | Dirección de Urgencias | Pendiente Aprobación |
| `PARAM-SI-01` | Umbral de Shock Index ($FC / PAS$) | $\ge 0.9$ | Detección precoz de shock oculto en normotensos | Cuidados Intensivos / Urgencias | Pendiente Aprobación |
| `PARAM-NEWS-01` | Umbral de alerta severa NEWS2 | $\ge 7$ puntos | Identificación de deterioro clínico inminente | Medicina Interna / Críticos | Pendiente Aprobación |
| `PARAM-QSOFA-01` | Umbral de alerta rápida qSOFA | $\ge 2$ puntos | Sospecha de sepsis y disfunción orgánica | Enfermedades Infecciosas / UCI | Pendiente Aprobación |
| `PARAM-PALS-01` | Taquipnea pediátrica lactante (< 1a) | $> 50$ rpm | Criterio de dificultad respiratoria PALS | Pediatría de Urgencias | Pendiente Aprobación |
| `PARAM-PALS-02` | Taquicardia pediátrica lactante (< 1a) | $> 160$ bpm | Criterio de taquicardia hemodinámica PALS | Pediatría de Urgencias | Pendiente Aprobación |
| `PARAM-DOAC-01` | Traumatismo de cráneo en anticoagulado | Cualquier cinemática | Riesgo hemorrágico intracraneal silente | Traumatología / Hematología | Pendiente Aprobación |
| `PARAM-NEUTR-01` | Fiebre en paciente neutropénico | Temp $\ge 38.3^\circ\text{C}$ o $\ge 38.0^\circ\text{C}$ sostenida | Protocolo de neutropenia febril | Oncología / Hematología | Pendiente Aprobación |
| `PARAM-GEST-01` | Crisis hipertensiva en gestante $> 20$ sem | $PAS \ge 160$ o $PAD \ge 110$ mmHg | Criterio de preeclampsia severa | Ginecología y Obstetricia | Pendiente Aprobación |
| `PARAM-STROKE-01` | Ventana terapéutica Código Ictus | Inicio $< 4.5$ horas | Ventana de fibrinólisis/trombectomía | Neurología | Pendiente Aprobación |

#### 3.1.2 Registro de Parámetros Técnicos y Operativos Versionado (Propuestas No Aprobadas)

| ID Parámetro | Nombre del Parámetro | Valor Propuesto *(No Aprobado)* | Criterio de Validación Técnica / Operativa | Responsable Técnico | Estado de Aprobación |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PARAM-TECH-CLOCK-01` | Tolerancia máxima de desvío de reloj cliente-servidor | 2.0 segundos | Precisión de sincronización NTP/PTP en red hospitalaria | Infrastructure Lead / SecOps | Pendiente Aprobación |
| `PARAM-TECH-SESS-01` | Expiración por inactividad de sesión asistencial | 15 minutos | Balance entre prevención de uso no autorizado y usabilidad en urgencias | Cybersecurity Architect / DPO | Pendiente Aprobación |
| `PARAM-TECH-FAILOVER-01` | Tiempo máximo de conmutación a modo manual seguro | 500 milisegundos | Latencia de conmutación *fail-closed* ante caída de BD o dependencias | Backend Lead / DevOps | Pendiente Aprobación |
| `PARAM-TECH-CHECKPOINT-01` | Intervalo de emisión de checkpoints de auditoría externa | 60 minutos / 1000 eventos | Frecuencia de anclaje de firmas de log fuera de la plataforma | Security Architect / DPO | Pendiente Aprobación |

### 3.2 Guardrails de Alto Riesgo Clínico Propuestos (Safety Floor Hard Overrides)
Una futura implementación formalmente aprobada podría aplicar techos de agudeza deterministas para impedir que el modelo estadístico clasifique un caso con menor prioridad que la dictada por las guías clínicas preliminares. **Actualmente no se afirma que estos techos estén operativos en producción ni que cuenten con aprobación clínica vigente:**

| Condición Clínica Detectada | Techo de Agudeza Propuesto | Justificación Clínica Preliminar *(Sujeta a Aprobación)* |
| :--- | :--- | :--- |
| Paro cardiorrespiratorio, apnea, inconsciencia (AVPU: U) | **ESI-1** (Inmediato / Reanimación) | Soporte vital avanzado inmediato |
| $SpO_2 < 90\%$ con o sin disnea | **ESI-2** (Emergente / $\le 10$ min) | Riesgo inminente de fallo respiratorio |
| Shock hemodinámico ($PAS < 90\text{ mmHg}$ y $FC > 110\text{ bpm}$) | **ESI-2** (Emergente / $\le 10$ min) | Hipoperfusión tisular crítica |
| Dolor torácico opresivo de perfil isquémico en adulto mayor | **ESI-2** (Emergente / $\le 10$ min) | Protocolo Código Infarto (ECG en $\le 10$ min) |
| Traumatismo craneoencefálico con anticoagulación activa (DOAC/AVK) | **ESI-2** (Emergente / $\le 10$ min) | Guía NICE CG176: riesgo de hemorragia intracraneal |
| Sospecha de ictus dentro de ventana terapéutica | **ESI-2** (Emergente / $\le 10$ min) | Protocolo Código Ictus |
| Signos de sepsis ($qSOFA \ge 2$ o $NEWS2 \ge 7$, si computables) | **ESI-2** (Emergente / $\le 10$ min) | Riesgo de shock séptico |
| Paciente oncológico con sospecha de neutropenia febril | **ESI-2** (Emergente / $\le 10$ min) | Antibioticoterapia IV precoz mandatoria |
| Gestante $> 20$ semanas con cifras hipertensivas severas | **ESI-2** (Emergente / $\le 10$ min) | Sospecha de preeclampsia con criterios de gravedad |

### 3.3 Gobernanza de Desescalado (Downgrade) y RBAC Clínico Estricto
1. **Prohibición Absoluta de Auto-Downgrade:** El sistema jamás reduce de forma automática la agudeza asignada. La normalización de signos vitales no rebaja el nivel ESI sin intervención humana colegiada.
2. **Eliminación del Rol `admin` para Desescalado Clínico:** El rol de administrador de sistemas (`admin`) o roles técnicos carecen por completo de autorización para modificar, validar o desescalar niveles de agudeza clínica.
3. **Requisitos Mandatorios para Desescalado de ESI-1/2 a ESI-3/4/5:**
   - **Autorización Restringida:** Exclusiva para médicos de urgencias colegiados (`physician`) con privilegio explícito otorgado (`clinical_downgrade_authorized`).
   - **Identidad Verificada:** Autenticación reforzada (MFA / Step-up authentication).
   - **Motivo Estructurado Obligatorio:** Selección de causa clínica de desescalado de un catálogo estandarizado más justificación en texto libre ($\ge 20$ caracteres).
   - **Doble Confirmación:** Interfaz de usuario con diálogo explícito de advertencia sobre la reasignación de prioridad.
   - **Auditoría Inmutable:** Registro síncrono del evento en recurso FHIR R5 `AuditEvent`, firmado criptográficamente, con identidad del médico, justificación, estado anterior y nuevo estado.

### 3.4 Conformal Prediction y Criterios de Abstención Algorítmica
1. **Principio de Abstención Obligatoria:** Ante incertidumbre epistémica, conflicto de señales o dispersión del conjunto de predicción, el modelo no emite recomendación y transiciona a triaje manual.
2. **Desacoplamiento de Criterios Numéricos Rígidos:** Se elimina cualquier criterio estático predefinido (como "$\ge 3$ niveles ESI") como regla cerrada. La amplitud admisible del *Conformal Prediction Set* queda sujeta a calibración y validación empírica en el Registro de Parámetros.
3. **Requisitos Previos Indispensables para Activar Conformal Prediction:**
   - Conjunto de calibración estrictamente independiente, no utilizado en entrenamiento ni validación cruzada.
   - Nivel de cobertura de error marginal y condicional formalmente establecido y validado clínicamente.
   - Verificación de validez por subgrupos vulnerables (edad, sexo, etnia, patología de base).
   - Monitorización continua de drift de calibración estadística.
   - Versión de modelo congelada e inmutable con hash SHA-256 verificado.
   - Evidencia prospectiva formal aprobada por el Comité Clínico.
   - **Si cualquiera de estos requisitos no se cumple en su totalidad, el comportamiento por defecto es la abstención algorítmica total y derivación a triaje manual asistencial.**

### 3.5 Kill Switch Clínico y Resiliencia del Núcleo Local
1. **Activación Segura del Kill Switch:**
   - Mecanismo determinista local que inhabilita de inmediato cualquier inferencia algorítmica, revirtiendo la plataforma al modo 100% manual con plantillas estandarizadas.
   - Control de acceso estricto mediante RBAC con privilegio específico (`emergency_kill_switch_authorized`).
   - Requiere autenticación reforzada (MFA / Step-up) y motivo textual obligatorio de activación.
   - **Persistencia Durable:** El estado del Kill Switch se persiste de forma síncrona en almacenamiento transaccional duradero (base de datos relacional y archivo de configuración local firmado), impidiendo que un reinicio de contenedores reactive el motor automáticamente.
   - **Propagación Verificable:** La señalización se distribuye atómicamente a todos los procesos y nodos del sistema local.
   - **Visibilidad Inequívoca:** Estado del Kill Switch visible de forma permanente en todas las pantallas asistenciales y expuesto en `/api/v1/health` y `/status`.
   - **Restauración Segura:** La reactivación del módulo de IA exige doble autorización independiente (Dirección Médica y Responsable de Seguridad del Sistema).
2. **Comportamiento Fail-Closed por Degradación de Infraestructura:**
   - La caída del motor de inferencia local, la pérdida de persistencia en base de datos o la degradación de los servicios de autenticación (Keycloak/OAuth2) fuerzan inmediatamente el modo de operación manual seguro (en un tiempo inferior a la propuesta técnica `PARAM-TECH-FAILOVER-01`), denegando cualquier asignación automatizada de ESI.

### 3.6 Ciberseguridad, Privacidad y Auditoría Criptográfica Reforzada
1. **Mínimos Privilegios y Expiración de Sesión:** Principio de mínimo privilegio aplicado a todos los servicios y usuarios; revocación automática de sesiones inactivas en estaciones asistenciales sujeta a validación técnica (`PARAM-TECH-SESS-01`).
2. **Auditoría Criptográfica Realmente Resistente a Manipulación:**
   - **Limitación del HMAC Local:** Se reconoce explícitamente que el sellado HMAC local es insuficiente por sí solo si la propia plataforma de triaje custodia las claves secretas.
   - **Anclaje Independiente de Claves:** Las claves privadas de firma de eventos de auditoría deben residir en un Módulo de Seguridad de Hardware (*Hardware Security Module - HSM*) o servicio KMS externo e independiente de los servidores de aplicación.
   - **Rotación Programada de Claves:** Procedimientos formales de rotación periódica y de emergencia de claves de firma sin pérdida de verificabilidad histórica.
   - **Checkpoints Periódicos Anclados Externamente:** Encadenamiento de hashes criptográficos (*hash chaining* tipo Merkle) con emisión periódica de checkpoints firmados depositados en un almacenamiento inmutable WORM o repositorio externo fuera del control del clúster de triaje (`PARAM-TECH-CHECKPOINT-01`).
   - **Verificación Automatizada Periódica:** Tareas programadas independientes (*audit verification jobs*) que verifican la integridad continua de la cadena de bloques de auditoría.
   - **Plan de Contingencia ante Fallo de Integridad:** Si se detecta cualquier alteración, omisión o discrepancia en la cadena de auditoría, el sistema bloquea inmediatamente las funciones de sobreescritura/downgrade, genera una alerta de ciberseguridad crítica de Severidad 1 (notificando a SecOps y DPO) y conmuta a modo manual asistencial seguro.
3. **Cifrado Robusto:** Cifrado integral de datos en tránsito mediante TLS 1.3 con suites criptográficas modernas y cifrado de datos en reposo con AES-256.
4. **Protección de Datos de Salud (RGPD Art. 9):** Seudonimización estricta en el punto de captura; prohibición de incluir nombres, teléfonos o identificadores directos en logs de sistema, payloads de analítica o trazas de diagnóstico. Acceso a datos de salud registrado de forma exhaustiva con justificación asistencial.
5. **Revisión y Aislamiento de Proveedores Externos:** Servicios de terceros (transcripción de voz, APIs lingüísticas) sometidos a evaluación continua de seguridad y acuerdos de tratamiento de datos conformes al RGPD. Si se sospecha o detecta riesgo de exfiltración de PHI o latencia anómala, el canal externo se interrumpe de inmediato mediante disyuntor (*circuit breaker*).

---

## 4. Factores Humanos, Comunicación y Vista de Paciente

### 4.1 Principios de Comunicación Segura y Neutra
1. **Eliminación de Mensajes de Falso Reaseguro:** Quedan prohibidos los mensajes genéricos de reaseguro (tales como "no se preocupe, sus datos indican estabilidad" o "su caso ya está siendo evaluado por un médico") que puedan infundir falsa seguridad o desalentar la comunicación de nuevos síntomas.
2. **Prohibición Total de Divulgación de Métricas Asistenciales a Pacientes:** La interfaz de paciente jamás debe mostrar:
   - Niveles numéricos ESI (ej. "Usted es ESI-3").
   - Diagnósticos médicos presuntivos o diferenciales.
   - Recomendaciones farmacológicas o terapéuticas.
   - Pronósticos clínicos.
   - Tiempos estimados de espera o promesas de atención en minutos (dado que la variabilidad de la demanda hospitalaria invalida cualquier predicción estática y genera riesgo legal y asistencial).

### 4.2 Protocolo ante Incompletitud, Fallo o Alerta
Si la captura de datos en la interfaz de paciente resulta incompleta, si el sistema detecta un valor fisiológico en rango crítico, o si se produce un fallo de conectividad o software, la interfaz debe mostrar un mensaje prominente, unívoco e inequívoco:
> **"Por favor, acérquese inmediatamente al mostrador de enfermería de urgencias para ser evaluado en persona por el equipo sanitario."**

### 4.3 Accesibilidad, Idiomas y Factores de Vulnerabilidad
1. **Accesibilidad Universal (WCAG 2.1 AA):** Interfaz adaptada con alto contraste, fuentes tipográficas legibles, soporte de interacción táctil simplificada y compatibilidad con lectores de pantalla.
2. **Soporte Multilingüe Estandarizado:** Disponibilidad de idiomas comunes en la región (Alemán, Inglés, etc.) con advertencia explícita de que la traducción no sustituye la interacción con el personal sanitario.
3. **Manejo de Pacientes Incapacitados o con Barreras Cognitivas:** Si el paciente presenta dolor invalidante, alteración de consciencia, confusión o barrera idiomática insalvable, el sistema debe bloquear el flujo de auto-registro y solicitar la intervención inmediata de enfermería.
4. **Acompañantes y Tutores Legales:** Si los datos son introducidos por un familiar o acompañante, debe registrarse la relación con el paciente, el consentimiento explícito y la identidad del informante en los metadatos de captura.
5. **Confirmación Humana Presencial Obligatoria:** Todo dato capturado en la interfaz de paciente tiene carácter de borrador orientativo preliminar; **ningún dato se incorpora como definitivo para decisiones clínicas sin la revisión, validación y confirmación presencial por parte del personal de enfermería de triaje**.

---

## 5. Marco Metodológico de Investigación Futura con Filtro Kalman (Hipótesis No Aprobada)

> [!CAUTION]
> **DECLARACIÓN DE ESTADO METODOLÓGICO:**
> El Filtro Kalman se incluye en esta arquitectura únicamente como una **hipótesis de investigación preliminar sujeta a estudio futuro, NO como una decisión tecnológica aprobada**. Su aplicación práctica está completamente vedada en el flujo asistencial de producción.

### 5.1 Prohibiciones Taxativas en Producción Clínica
1. **Prohibido en Triaje Inicial de Admisión:** No se utilizará para procesar o alterar los signos vitales tomados en el momento de la llegada del paciente a urgencias.
2. **Prohibido para Asignar Etiquetas ESI:** Ningún nivel ESI podrá calcularse tomando como entrada valores filtrados o estimados por Kalman.
3. **Prohibida la Imputación Silenciosa:** Un estado filtrado o estimado no puede suplir la ausencia de una constante vital para superar los guardrails del MDS.

### 5.2 Requisitos para Estudios Experimentales de Investigación Offline
Cualquier estudio retrospectivo u observacional que evalúe el comportamiento del Filtro Kalman en series temporales monitorizadas debe cumplir rigurosamente con los siguientes requisitos metodológicos:
1. **Trazabilidad Total de Configuración:** Registro exhaustivo de la versión del algoritmo, matrices de covarianza de ruido del proceso ($Q$) y de la medición ($R$), vector de estado inicial ($x_0$), covarianza inicial del error ($P_0$), modelo e identificación del dispositivo sensor utilizado, grupo etario del paciente y entorno clínico de monitorización (ej. cama de observación vs sala de reanimación).
2. **Registro de Criterios de Exclusión:** Documentación inmutable del motivo de rechazo o exclusión de cualquier segmento de señal (ej. pérdida de pulso, artefacto motor severo, desconexión de sensor).
3. **Persistencia Obligatoria de Incertidumbre:** Junto a cada valor estimado $\hat{x}_{k|k}$, debe coexistir de forma inseparable su matriz/intervalo de incertidumbre $P_{k|k}$ y el valor original no filtrado $y_k$.
4. **Segregación Estricta Paciente-Encounter:** La estimación de parámetros debe respetar de forma estricta las fronteras de cada encuentro clínico; queda terminantemente prohibido propagar estados o matrices de covarianza entre distintos episodios o pacientes.

### 5.3 Causalidad Estricta, Benchmarking y Validación de Splits
1. **Causalidad Unidireccional Estricta:** La estimación temporal en el instante $t_k$ sólo puede utilizar observaciones $\{y_0, y_1, \dots, y_k\}$. **Está formalmente prohibido el uso de técnicas de suavizado retrospectivo (*Kalman smoothing* bidireccional) o cualquier forma de información futura (*anti-causal leakage*) en simulaciones que pretendan modelar la toma de decisiones en tiempo real.**
2. **Benchmarking Obligatorio frente a Señal Cruda y Baselines Simples:** Antes de considerar viable la adopción de Kalman, es mandatorio evaluar su rendimiento comparativo frente a:
   - La señal cruda sin procesar.
   - Baselines simples de procesamiento de señal (ej. media móvil causal, mediana móvil de ventana corta, última observación válida transportada).
   - Demostración matemática y clínica de que el filtro aporta una reducción demostrable de artefactos sin introducir retardo fisiológico peligroso en la detección de deterioro hemodinámico.
3. **Partición Estricta (Splits Desacoplados):** La evaluación experimental debe realizarse mediante particiones completamente disjuntas por paciente, por centro hospitalario y por ventana temporal (evitando mezcla de épocas o cohortes estacionales).
4. **Evaluación de Drift, Equidad y Criterios Estadísticos Robustos:** Evaluación continua de la estabilidad del filtro ante cambios poblacionales (*dataset shift*) combinando pruebas de significación con tamaño del efecto y análisis estratificado por subgrupos.

---

## 6. Matriz de Análisis de Riesgos (Hazard Analysis — EN ISO 14971 / IEC 62304)

| ID Peligro | Causa Raíz | Daño Potencial | Severidad / Prob. | Control Preventivo | Control Detectivo | Comportamiento Fail-Closed (Preservación de Evidencia) | Prueba Automatizada Futura | Responsable | Criterio de Aceptación Verificable |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HAZ-001** | Sub-triaje de sepsis o shock por signos vitales incompletos o imputados | Retraso en resucitación/antibioterapia; fallo multiorgánico o muerte | Catastrófico / Baja | Validación fail-closed de MDS; prohibición absoluta de imputar normales | Verificación estricta de completitud previa a inferencia | Bloqueo total de ESI; preservación del dato crudo en auditoría; derivación a `needs_measurement` o `manual_triage_required` | `test_missing_required_vital_blocks_inference` | Lead Clinical Data Steward | Cero imputaciones no autorizadas; 100% bloqueo de inferencia ante datos faltantes |
| **HAZ-002** | Inversión hemodinámica por error de captura o tipografía ($PAS \le PAD$) | Estimación errónea de perfusión; cálculo de features inválido | Crítico / Media | Validador sintáctico estricto en el punto de ingesta | Comprobación de presión de pulso fisiológicamente válida ($PAS - PAD > 10$) | **Preservación obligatoria del payload crudo en log de auditoría inmutable**; asignación de `canonical_value = null`; bloqueo total de inferencia ESI; alerta visual inmediata y derivación a triaje manual asistencial | `test_hemodynamic_inversion_rejected` | QA Lead / Software Engineer | 100% de datos crudos con $PAS \le PAD$ preservados en auditoría, con $canonical\_value = null$ y bloqueo total de inferencia |
| **HAZ-003** | Asociación errónea paciente-encounter o reutilización de datos entre episodios | Decisión clínica basada en constantes de otro paciente o episodio caduco | Catastrófico / Muy Baja | Verificación criptográfica y relacional de encounter activo; token efímero | Auditoría de integridad de clave foránea en base de datos transaccional | Preservación de la traza de intento en auditoría; bloqueo de la transacción; denegación de procesamiento del encuentro | `test_cross_encounter_data_leakage_prevented` | Security Architect / Backend Lead | Cero eventos de cruce de datos entre episodios; 100% de intentos anómalos auditados |
| **HAZ-004** | Confusión de unidades o coma decimal (ej. asumir °C o °F ante valor "35") | Error masivo en estratificación; infradetección de hipotermia o fiebre | Catastrófico / Media | Prohibición total de inferir unidades; obligatoriedad de unidad explícita | Validador de rangos físicos dependiente de unidad declarada | Conservación de valor crudo en auditoría; asignación de `canonical_value = null` y `quality = uncertain_units`; bloqueo de ESI y paso a `critical_measurement_recheck` | `test_ambiguous_temperature_unit_triggers_recheck` | Clinical Safety Officer / Backend Lead | Cero presunciones de unidad; 100% de valores ambiguos preservados en crudo con bloqueo de cálculo |
| **HAZ-005** | Ingesta de valores caducos, timestamps futuros o desincronizados | Triaje basado en estado desactualizado o corrupción temporal del modelo | Mayor / Media | Rechazo de timestamps con offset > `PARAM-TECH-CLOCK-01`; TTL estricto | Comparación síncrona contra reloj seguro del sistema (NTP/PTP) | **Preservación de la lectura cruda en log de auditoría inmutable**; asignación de `canonical_value = null`; derivación a `needs_measurement` (si caducado) o `manual_triage_required` (si futuro o desincronizado) | `test_future_and_expired_timestamps_rejected` | Backend Architect | 100% de marcas temporales futuras o caducadas preservadas en auditoría con bloqueo de inferencia |
| **HAZ-006** | Ausencia del metadato de oxígeno suplementario en el cálculo de NEWS2 | Subestimación grave de insuficiencia respiratoria | Crítico / Media | Declaración obligatoria de `supplemental_oxygen` para computar NEWS2 | Validador de precondiciones de cálculo de índices fisiológicos | Marcado del índice como `not_computable`; preservación de las variables respiratorias crudas; prohibida la imputación de aire ambiente | `test_news2_requires_oxygen_support_metadata` | Clinical Data Steward | Cero cálculos de NEWS2 sin metadato de soporte ventilatorio |
| **HAZ-007** | Fallo del núcleo local, pérdida de persistencia o caída de autenticación | Bloqueo operativo de urgencias o ejecución en estado degradado inseguro | Crítico / Media | Despliegue redundante local; transaccionalidad ACID estricta | Monitores locales de salud del proceso y persistencia en memoria/disco | Conmutación instantánea a modo manual seguro con plantillas estandarizadas en $< \text{PARAM-TECH-FAILOVER-01}$ | `test_local_core_failure_forces_fail_closed` | Infrastructure Lead | Tiempo de conmutación dentro del umbral aprobado; cero emisiones algorítmicas sin persistencia duradera |
| **HAZ-008** | Alertas críticas no entregadas, no reconocidas o fatiga de alarmas | Ignorancia de situaciones de riesgo vital inminente | Crítico / Media | Limitación de alertas a pisos duros reales; confirmación obligatoria en UI | Trazabilidad de recepción de alerta en frontend asistencial | Persistencia de alerta visual destacada en pantalla hasta reconocimiento activo; registro en log de auditoría | `test_critical_alert_acknowledgment_tracked` | Clinical Human Factors Lead | 100% de alertas críticas auditadas con acuse de recibo explícito |
| **HAZ-009** | Acceso indebido, alteración de auditoría o abuso de desescalado (downgrade) | Desprotección de pacientes críticos; alteración maliciosa o accidental | Catastrófico / Muy Baja | Eliminación de rol `admin` para desescalado; RBAC exclusivo para `physician`; anclaje de claves en HSM | Verificación criptográfica periódica de checkpoints externos en WORM | Bloqueo de acción (HTTP 403); alerta SecOps inmediata; suspensión de funciones de desescalado automatizado | `test_downgrade_rbac_strictly_enforced` | Cybersecurity Architect | 0% de downgrades permitidos a roles no autorizados; 100% de alteraciones de cadena detectadas |
| **HAZ-010** | Exfiltración de PHI mediante transcripción de voz, LLMs o proveedores externos | Vulneración severa de privacidad (RGPD Art. 9); sanción y daño a pacientes | Mayor / Baja | Seudonimización en el cliente antes de invocar APIs secundarias | Filtro regex y modelos de detección de entidades nominativas en payloads salientes | Corte inmediato de conexión (*circuit breaker*); uso de síntesis determinista local; registro de incidente DPO | `test_zero_phi_in_external_payloads` | Data Protection Officer (DPO) | Cero datos de identificación directa en trazas externas |
| **HAZ-011** | Captura de datos de paciente sin consentimiento, verificación o separación | Contaminación del flujo asistencial con datos no contrastados | Mayor / Media | Aislamiento lógico de datos de investigación; bandera `patient_reported/unverified` | Verificación de firma de consentimiento en pre-registro | Bloqueo de uso asistencial de datos no verificados presencialmente; derivación a enfermería | `test_unverified_patient_data_cannot_trigger_triage` | Ethics & DPO Committee | 100% de datos de paciente marcados como no verificados hasta acción presencial de enfermería |
| **HAZ-012** | Drift poblacional, sesgo algorítmico, datos fuera de distribución y fuga | Pérdida inadvertida de calibración; sub-triaje sistemático de minorías | Crítico / Media | Splits disjuntos estrictos (paciente/centro/tiempo); control de columnas prohibidas | Monitorización estadística mensual de distribuciones y métricas de equidad | Alerta de degradación de modelo; suspensión inmediata de asistencia algorítmica y paso a manual | `test_population_drift_and_fairness_monitoring` | ML Research Lead | Evaluación multivariante: test de hipótesis ($p < 0.01$) combinado con tamaño de efecto ($PSI \ge 0.1$ o Wasserstein), potencia $\ge 80\%$, corrección FDR (Benjamini-Hochberg), métricas por subgrupo y umbral clínico aprobado |
| **HAZ-013** | Alteración no autorizada de artefactos de modelo, dependencias o parámetros | Ejecución de modelos manipulados o parámetros clínicos adulterados | Catastrófico / Muy Baja | Verificación de hash criptográfico SHA-256 en el arranque; contenedores de sólo lectura | Comprobación de integridad periódica del filesystem y binarios del modelo | Bloqueo de arranque del servicio de inferencia; emisión de alarma crítica | `test_model_artifact_tampering_prevents_boot` | DevSecOps Lead | 100% de discrepancias de hash impiden la inicialización del sistema |

---

## 7. Plan de Implementación por Fases (Phased Safety Roadmap)

```mermaid
flowchart LR
    F1["Fase 1: Contrato Local y Validadores MDS"] --> F2["Fase 2: Modo Degradado y Ciberseguridad"]
    F2 --> F3["Fase 3: Suite Regresión Seguridad 50 Casos"]
    F3 --> F4["Fase 4: Recolección Piloto en Modo Sombra"]
    F4 --> F5["Fase 5: Investigación Kalman Offline"]
    F5 --> F6["Fase 6: Auditoría Multicéntrica y Gobernanza"]
```

### Fase 1: Formalización del Contrato Local y Validadores MDS
- Implementación de esquemas Pydantic v2 para el MDS con validación exhaustiva de metadatos (`original_value`, `original_unit`, `canonical_value`, `timestamp`, `quality`, etc.).
- Eliminación de cualquier lógica de asunción de unidades (temperatura, presión, frecuencia).
- Codificación del soporte de oxígeno suplementario como requisito sine qua non para el cálculo de NEWS2.
- Verificación de la no-sustitución de `pain_score` ausente por `0.0` (admitiendo solo `null/unknown`).

### Fase 2: Modo Degradado, Resiliencia y Ciberseguridad Local
- Implementación del Kill Switch transaccional duradero con control RBAC y autenticación reforzada.
- Eliminación de privilegios de desescalado clínico para roles no médicos (`admin`).
- Verificación del comportamiento *fail-closed* ante desconexión de red o pérdida de base de datos.
- Configuración de almacenamiento inmutable de auditoría con anclaje externo de claves (HSM/KMS) y emisión de checkpoints periódicos firmados.

### Fase 3: Suite de Regresión de Seguridad de Software E2E (50 Viñetas Sintéticas)
> [!IMPORTANT]
> **Alcance y Limitaciones de la Fase 3:**  
> Esta cohorte de 50 viñetas clínicas sintéticas constituye **exclusivamente una suite de regresión de seguridad de software y verificación determinista de código** (smoke/integration test para comprobar que los guardrails, validadores de MDS y contratos de API conmutan a *fail-closed* ante datos corruptos o críticos).  
> **Bajo ningún concepto constituye validación clínica ni aporta evidencia de rendimiento diagnóstico, sensibilidad, especificidad, calibración estadística, equidad poblacional o seguridad clínica en el mundo real.** Cincuenta casos sintéticos carecen por completo de potencia estadística para demostrar la seguridad o eficacia poblacional de un SaMD.

- Estructura preliminar de las 50 viñetas sintéticas para pruebas de software:
  - 15 casos de resucitación y emergencia crítica (ESI-1 y ESI-2).
  - 15 casos pediátricos con datos extremos y tablas de edad.
  - 10 casos geriátricos con comorbilidades y polimedicación (anticoagulantes).
  - 10 casos de menor agudeza (ESI-4 y ESI-5).
- Validación de que ningún caso crítico sufra sub-triaje algorítmico y comprobación del 100% de activación de pisos duros de seguridad en el código.

### Fase 4: Recolección Piloto Observacional en Modo Sombra (*Shadow Mode*)
- Despliegue de la interfaz de admisión preliminar de pacientes con aislamiento total de la historia clínica operativa.
- Registro de datos de investigación etiquetados estrictamente como `patient_reported/unverified`.
- Interfaz neutral y segura sin emisión de tiempos de espera, diagnósticos ni códigos ESI.

### Fase 5: Investigación Longitudinal con Filtro Kalman (Offline)
- Prototipado causal estricto sin suavizado retrospectivo ni uso de información futura.
- Calibración de matrices $Q$ y $R$ con justificación de instrumentación y ruido clínico.
- Comparativa formal frente a la señal cruda y baselines elementales.
- Verificación de splits completamente disjuntos a nivel de paciente, centro y tiempo.

### Fase 6: Auditoría Multicéntrica, Equidad y Decisión de Reentrenamiento
- Auditoría independiente de sesgos poblacionales y rendimiento en subgrupos vulnerables.
- Evaluación exhaustiva de drift combinando tamaño del efecto, potencia, corrección por pruebas múltiples y umbral clínico.
- Presentación de evidencias ante los Comités Clínico, Regulatorio y de Ética previa a cualquier despliegue operativo.

---

## 8. Registro Consolidado de Decisiones Pendientes de Aprobación Formal

> [!WARNING]
> Las siguientes decisiones se declaran de manera formal como **abiertas, no consensuadas y no aprobadas**. Su vigencia técnica actual es exclusivamente documental y de propuesta preliminar:

### 8.1 Decisiones Clínicas Pendientes de Aprobación
1. **Validación de Rangos Fisiológicos Pediátricos:** Aprobación formal por la Sociedad/Servicio de Pediatría de Urgencias de los percentiles de frecuencia cardíaca y respiratoria estratificados por tramos de edad.
2. **Ventana Temporal de Caducidad de Constantes Vitales (`PARAM-TTL-01`):** Ratificación por la Dirección Médica de si la caducidad debe establecerse en 15, 30 o 45 minutos para el triaje inicial.
3. **Criterios Específicos para Paciente Neutropénico (`PARAM-NEUTR-01`):** Aprobación del umbral exacto de temperatura y signos sistémicos que obligan al techo de agudeza ESI-2 en pacientes onco-hematológicos.
4. **Manejo Formal de Registros en Parada Cardiorrespiratoria Confirmada:** Definición del mecanismo técnico para registrar $FC = 0$ y $PAS = 0$ en parada documentada sin que el motor lo bloquee como cero centinela erróneo o inversión hemodinámica espuria.
5. **Catálogo de Justificaciones de Desescalado:** Aprobación del listado cerrado de motivos clínicos válidos requeridos para autorizar el downgrade de un paciente crítico.
6. **Mapeo Formal ESI v4 vs MTS:** Aprobación por los comités de urgencias correspondientes sobre la política de coexistencia o exclusividad entre la escala primaria ESI v4 y las directrices MTS en la jurisdicción hospitalaria.

### 8.2 Decisiones Técnicas y de Ciberseguridad Pendientes de Validación
1. **Parámetros Técnicos y Tolerancias Operativas (`PARAM-TECH-*`):** Validación formal de los umbrales de tolerancia de desvío de reloj (2.0 s), tiempo de inactividad de sesión (15 min), tiempo de conmutación a modo manual (500 ms) y periodicidad de checkpoints de auditoría.
2. **Infraestructura de Anclaje de Claves de Auditoría (HSM/KMS):** Aprobación de la arquitectura de segregación de claves privadas de firma de logs fuera de los nodos de cómputo del backend.
3. **Criterios Estadísticos y Clínicos de Drift (`HAZ-012`):** Validación del umbral multivariante formal (tamaño del efecto, distancia de Wasserstein, PSI y potencia estadística) para disparar la alerta de degradación de modelo.

### 8.3 Decisiones Regulatorias Pendientes de Evaluación Formal
1. **Clasificación Regulatoria Definitiva:** Dictamen formal de los asesores regulatorios sobre la clasificación según MDR 2017/745 (Regla 11) y el Reglamento de Inteligencia Artificial de la UE (AI Act).
2. **Designación de Organismo Notificado (Notified Body):** Selección e inicio del diálogo técnico con el Organismo Notificado para la evaluación de la conformidad del CDSS.
3. **Determinación del Nivel de Evidencia Clínica Exigido:** Aprobación del Plan de Evaluación Clínica (*Clinical Evaluation Plan - CEP*) conforme a MDR Anexo XIV.

### 8.4 Decisiones Éticas y de Consentimiento Pendientes
1. **Protocolo de Consentimiento Informado para la Interfaz de Paciente:** Validación por el Comité de Ética de la Investigación de los textos, avisos legales y tratamiento de datos capturados en kioskos.
2. **Manejo de Pacientes Vulnerables o Incapaces:** Protocolización ética del procedimiento de rechazo de auto-registro y derivación presencial ante signos de desorientación, intoxicación o angustia extrema.

### 8.5 Decisiones de Protección de Datos y Ciberseguridad (DPO)
1. **Evaluación de Impacto en la Protección de Datos (EIPD / DPIA):** Aprobación formal por parte del Delegado de Protección de Datos de la evaluación de impacto bajo el Artículo 35 del RGPD.
2. **Políticas de Retención y Purgado de Datos de Auditoría:** Definición de los plazos de conservación legal de trazas WORM de auditoría y desvinculación definitiva de seudónimos clínicos.
3. **Revisión Contractual de Proveedores de Transcripción y Nube:** Firma formal de Acuerdos de Tratamiento de Datos (DPA) con cláusulas estrictas de prohibición de entrenamiento de modelos comerciales con datos de audio hospitalarios.
