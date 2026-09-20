# Análisis del Estado del Arte sobre Triaje Clínico Impulsado por IA: Arquitecturas, Paradigmas de Datos Reducidos y Flujos de Trabajo de Explicabilidad (2023-2026)

> **Versión auditada y corregida.** Este documento es una revisión editorial del informe original subido por el usuario. Se verificaron las citas contra sus fuentes primarias; los hallazgos de la auditoría y las correcciones aplicadas se detallan a continuación. El contenido no ha sido traducido (permanece en español) y las fórmulas, originalmente incrustadas como imágenes en el .docx, se transcribieron a notación de texto.

## Nota de auditoría

**Verificado y correcto:**
- La cifra de que TabPFN solo superó al mejor modelo clásico en el **16.7%** de las tareas, con tiempos de ejecución **5.5× más largos**, coincide exactamente con el estudio de medRxiv/BMC citado (ref. 21) — benchmark de TabPFN frente a doce métodos de ML establecidos en doce tareas clínicas binarias (788–139,528 pacientes).
- El estudio de 39,375 pacientes en Tesalónica sobre LLMs en triaje ESI (ref. 40) es real y metodológicamente coincide con lo descrito (siete LLMs, incluido Claude Sonnet 4, evaluados contra el ESI asignado por médicos); la cifra exacta de exactitud bruta (~61.7%) no pudo confirmarse de forma independiente en los extractos disponibles, pero es consistente con el diseño del estudio.
- El artículo de PharmaSUG sobre gobernanza de LLMs (ref. 39) sí respalda, en términos generales, que los modelos Claude lideran en consistencia; la formulación del informe original ("reduce la tasa de alucinaciones a un margen seguro") es una interpretación más fuerte que lo que el extracto disponible confirma literalmente.

**Error de atribución corregido:** las afirmaciones sobre el marco **AWARE** (alineación de recuperación, mejora de AUPRC hasta 12.2%) estaban citadas como ^24^ en el documento original, número que corresponde al paper de **TabM** (arquitectura de ensamblaje eficiente en parámetros) — un trabajo no relacionado con AWARE. La fuente correcta, que sí describe AWARE y la cifra del 12.2%, es la referencia 26 ("Retrieval-aligned Tabular Foundation Models…", arXiv 2604.01841), que en el documento original aparecía en la bibliografía pero **nunca se citaba en el texto**. Se corrigió la numeración en las dos menciones afectadas (sección 3.1).

**Afirmación no verificable:** la mención de **"MFTabPFN" (Multi-fidelity Tabular Prior-Data Fitted Network)** en la sección 3.2 no pudo confirmarse en ninguna búsqueda; no aparece en las fuentes citadas (ni en la 21/23, ni en la 26) ni se localizó un paper con ese nombre exacto. Se marca en el cuerpo del texto como **cita no verificada** en lugar de eliminarse, para no censurar contenido que podría existir bajo otro nombre, pero se recomienda tratarla con escepticismo hasta confirmar la fuente primaria.

**Bibliografía depurada:** de las 42 referencias originales, 19 nunca se citaban en el cuerpo del texto. De ellas:
- 6 eran material claramente irrelevante o de baja calidad para un informe clínico (una consultora de desarrollo de apps de juegos en Dubái, una lista genérica de talleres de la ACL, un curso genérico de transformación empresarial con IA, un documento de Scribd sobre "inteligencia biológica vs artificial", actas de un congreso en kazajo sobre optimización de sistemas complejos, y un artículo sobre farmacovigilancia regulatoria sin relación con triaje) — **se eliminaron** de la lista final.
- 3 eran duplicados exactos (mismo artículo, distinto repositorio/formato) de referencias ya citadas — **se eliminaron**, conservando la versión citada.
- El resto (10 referencias) son material de fondo legítimo y temáticamente relevante que simplemente no llegó a citarse en el texto; **se conservan** en una sección separada de "Materiales adicionales no citados" en vez de mezclarse con las fuentes efectivamente usadas para respaldar afirmaciones — incluyendo, notablemente, una referencia (41) específicamente sobre predicción del nivel ESI que habría encajado bien en el cuerpo del informe pero que el autor original nunca invocó.

La numeración original (^1^ a ^42^) se conserva sin renumerar para no introducir nuevos errores de trazabilidad; el listado final indica explícitamente qué números fueron removidos y por qué.

---

## 1. Introducción al Desafío del Triaje Clínico y la Adopción de IA

El Índice de Gravedad de Emergencia (ESI, por sus siglas en inglés) constituye el algoritmo de triaje de cinco niveles predominante en los departamentos de urgencias a nivel mundial. Su propósito fundamental es estratificar a los pacientes entrantes en función de su agudeza clínica y los recursos hospitalarios anticipados que requerirán^1^. A pesar de su adopción casi universal, la asignación manual del nivel ESI sigue siendo altamente susceptible a la variabilidad entre evaluadores, sesgos cognitivos, fatiga del personal e interrupciones en el flujo de trabajo. Estas vulnerabilidades operativas a menudo resultan en un sub-triaje de pacientes de alto riesgo (lo que incrementa la morbilidad) o un sobre-triaje que exacerba el hacinamiento y el agotamiento de recursos en los departamentos de emergencias^3^.

Como contramedida tecnológica, los Sistemas de Soporte a la Decisión Clínica (CDSS) impulsados por inteligencia artificial (IA) han emergido como complementos críticos para el personal de enfermería encargado del triaje. Sin embargo, el despliegue de modelos de aprendizaje automático en entornos clínicos de alto riesgo exige un cambio de paradigma: la priorización absoluta de la seguridad clínica, la auditabilidad y la transparencia algorítmica por encima de la precisión predictiva pura derivada de modelos de "caja negra"^4^. El éxito de estas herramientas no depende únicamente de superar métricas estadísticas, sino de ganar la confianza cognitiva del clínico a través de la IA Explicable (XAI).

Este informe de investigación exhaustivo sintetiza la literatura científica publicada entre 2023 y 2026 sobre el triaje clínico impulsado por IA. El análisis evalúa las arquitecturas óptimas para el procesamiento de datos estructurados de historias clínicas electrónicas (EHR), detalla estrategias avanzadas para mitigar las limitaciones de datos reducidos y los desequilibrios extremos de clases, y examina la integración de paradigmas modernos de explicabilidad diseñados para minimizar la carga cognitiva en los flujos de trabajo de enfermería. Finalmente, establece las métricas de referencia (baselines) cuantitativas y rigurosas que cualquier modelo de clasificación ESI novedoso debe superar para ser considerado clínicamente viable.

## 2. Arquitecturas de Vanguardia para Datos Clínicos Tabulares

Los datos estructurados de las historias clínicas electrónicas (EHR) —que abarcan signos vitales, resultados de laboratorio, información demográfica y códigos discretos de síntomas— constituyen la modalidad fundamental para la predicción del triaje^6^. A diferencia de los datos de imágenes (donde dominan las redes neuronales convolucionales) o los datos de texto puro, los datos clínicos tabulares se caracterizan por una heterogeneidad extrema de características, dimensionalidad elevada, estructuras de vecindad no isotrópicas y grados variables de escasez o valores faltantes. En consecuencia, las arquitecturas óptimas para este dominio difieren sustancialmente de los enfoques estándar de aprendizaje profundo^8^.

### 2.1 Modelos de Caja Negra y Explicabilidad Post-Hoc (XGBoost + SHAP)

Históricamente, el paradigma predominante para los datos tabulares ha sido el uso de árboles de decisión potenciados por gradiente (GBDT), específicamente XGBoost, CatBoost y LightGBM. La investigación empírica a gran escala entre 2023 y 2026 ha demostrado repetidamente que los GBDT mantienen una ventaja competitiva fenomenal en conjuntos de datos clínicos debido a su capacidad innata para manejar escalas de características heterogéneas, modelar interacciones no lineales y requerir una carga de ajuste de hiperparámetros sustancialmente menor en comparación con sus contrapartes neuronales^9^.

Sin embargo, debido a que arquitecturas como XGBoost son inherentemente "cajas negras", su implementación clínica requiere técnicas de explicabilidad post-hoc como SHAP (Explicaciones Aditivas de Shapley) o LIME (Explicaciones Agnósticas al Modelo Interpretable Localmente) para generar confianza en el usuario^11^. Aunque herramientas como TreeSHAP proporcionan una reconstrucción exacta de la puntuación para los conjuntos de árboles^12^, los explicadores post-hoc sufren de limitaciones fundamentales y peligrosas en entornos clínicos de alto riesgo.

Generan puntuaciones de atribución que representan aproximaciones locales, las cuales pueden ser computacionalmente costosas de derivar en tiempo real y, de manera crítica, son altamente sensibles a la correlación de características clínicas (por ejemplo, presión arterial sistólica y diastólica)^9^. Bajo perturbaciones leves de los datos, las atribuciones de SHAP pueden volverse volátiles, mostrando diferentes "características más importantes" para pacientes fisiológicamente idénticos^9^. Además, los valores SHAP solo indican la magnitud de la importancia de una característica, no la relación funcional real aprendida por el modelo, lo que obliga al personal de enfermería a confiar ciegamente en una mecánica subyacente opaca^11^.

### 2.2 El Ascenso de los Modelos Inherentemente Interpretables (Caja de Cristal): EBMs y GAMs

Para un CDSS de triaje donde la confianza clínica y la auditoría regulatoria son innegociables, el estado del arte (SOTA) favorece abrumadoramente a los modelos de "caja de cristal" inherentemente interpretables, principalmente las Máquinas de Potenciación Explicables (Explainable Boosting Machines, o EBMs)^12^. Los EBMs son una implementación avanzada de los Modelos Aditivos Generalizados (GAMs) aumentados con interacciones por pares, diseñados para igualar el poder de los GBDT sin sacrificar la transparencia.

La formulación matemática de un EBM se expresa como:

**g(E[y]) = β₀ + Σⱼ fⱼ(xⱼ) + Σᵢ≠ⱼ fᵢ,ⱼ(xᵢ, xⱼ)**

A diferencia del GBDT estándar, los EBMs utilizan un algoritmo de potenciación de gradiente cíclico que actualiza una característica a la vez con una tasa de aprendizaje extremadamente baja. Esto garantiza que las funciones de características individuales (fⱼ) y sus interacciones bidimensionales (fᵢ,ⱼ) permanezcan estrictamente aditivas e independientes^12^.

La literatura demuestra de manera concluyente que los EBMs logran una precisión predictiva que rivaliza, y en ocasiones supera, a XGBoost y LightGBM en tareas de clasificación EHR complejas, al tiempo que proporcionan una transparencia exacta y fiel por diseño^12^. Este diseño permite al CDSS exponer la contribución exacta y no lineal de cada variable clínica individual (ej., cómo un cambio en la saturación de oxígeno del 92% al 88% altera la probabilidad de ESI Nivel 2), eliminando por completo la paradoja de aproximación de SHAP e incrustando la confiabilidad directamente en el pipeline de inferencia^12^.

### 2.3 Modelos Fundacionales Tabulares (TabPFN) y Aprendizaje Profundo Eficiente (TabM)

La evolución arquitectónica más disruptiva en la predicción clínica tabular entre 2024 y 2026 ha sido el desarrollo de los Modelos Fundacionales Tabulares, liderados por TabPFN (Tabular Prior-Data Fitted Network)^16^. A diferencia de los métodos supervisados que requieren entrenamiento desde cero con un conjunto de datos específico, TabPFN es un clasificador basado en la arquitectura Transformer que ha sido preentrenado masivamente mediante meta-aprendizaje utilizando millones de conjuntos de datos tabulares sintéticos^16^.

TabPFN codifica un sesgo inductivo general para límites de decisión tabulares, lo que le permite realizar predicciones para nuevas tareas clínicas utilizando aprendizaje en contexto (in-context learning), es decir, en un solo paso hacia adelante (forward pass) sin actualizaciones de parámetros^17^. La versión más reciente, TabPFN-3 (y su variante "Thinking"), ha ampliado el soporte computacional en el tiempo de prueba (test-time compute) para dominar las métricas de clasificación, superando a los conjuntos de modelos altamente ajustados de AutoGluon, procesando hasta un millón de filas sin depender de internet o datos reales durante su inferencia base^22^.

A pesar de sus formidables capacidades en entornos de datos limitados, evaluaciones rigurosas de reproducibilidad en doce estudios clínicos independientes con grandes cohortes (hasta 139,528 pacientes) revelan que TabPFN no supera consistentemente a los GBDT optimizados en implementaciones a gran escala. Específicamente, TabPFN solo superó al mejor modelo clásico de aprendizaje automático en el 16.7% de las tareas de validación masiva, al tiempo que incurrió en tiempos de ejecución medios 5.5 veces más largos y exigió dependencia de aceleración por GPU^21^ *(cifra verificada contra la fuente original — ver Nota de auditoría)*. Esto sugiere que, para despliegues rutinarios de triaje clínico de alto volumen, el costo computacional de TabPFN puede no justificar su ganancia de rendimiento marginal frente a los GBDT^21^.

Como alternativa de aprendizaje profundo tabular, la arquitectura TabM ha ganado tracción al introducir el concepto de "ensamblaje eficiente en parámetros"^24^. TabM implementa un conjunto de modelos dentro de un único perceptrón multicapa (MLP) modificado, lo que le permite generar múltiples predicciones simultáneas para combatir la alta dimensionalidad de los EHR, demostrando un rendimiento más robusto y práctico que las arquitecturas puras de Transformer (como FT-Transformer o TabNet) en contextos clínicos sin el impacto masivo en memoria^24^.

| Familia de Modelos | Arquitecturas Representativas | Paradigma de Explicabilidad | Adopción y Rendimiento Clínico (ESI) |
|---|---|---|---|
| **Árboles de Decisión Potenciados (GBDT)** | XGBoost, LightGBM, CatBoost | Post-hoc (SHAP, LIME) | Altamente adoptado; excelente precisión general; sufre de limitaciones de confianza por ser caja negra. |
| **Modelos Aditivos Generalizados (GAM)** | EBM (Explainable Boosting Machine) | Inherente y Exacta (Caja de cristal) | SOTA para CDSS confiables; precisión equivalente a XGBoost con auditoría algorítmica perfecta. |
| **Modelos Fundacionales Tabulares** | TabPFN (v2.5, v3), TabICL | Inherente a la Atención / Causal | SOTA absoluto para muestras pequeñas (<1,000); aprendizaje en contexto sin entrenamiento; costo de inferencia alto en grandes cohortes. |
| **Aprendizaje Profundo Tabular** | TabM, FT-Transformer, TabNet | Post-hoc / Mapas de Atención | Requiere ajuste exhaustivo de hiperparámetros; TabM es prometedor por su eficiencia de parámetros. |

## 3. Mitigación de Restricciones de Datos Reducidos y Desequilibrio de Clases

Los departamentos de emergencias frecuentemente necesitan desarrollar algoritmos de triaje hiperlocalizados que capturen las firmas demográficas y epidemiológicas exclusivas de su población de pacientes. Esto a menudo confina a los investigadores a conjuntos de datos pequeños (por ejemplo, **N < 1,000** registros de pacientes). En regímenes de datos tan restringidos (small data constraints), los modelos clásicos de aprendizaje automático son propensos a un sobreajuste catastrófico, memorizando el ruido específico del paciente en lugar de las verdaderas interacciones fisiológicas^18^.

### 3.1 El Enfoque SOTA para Conjuntos de Datos Pequeños: Aprendizaje en Contexto Tabular

Para cohortes clínicas altamente restringidas, el enfoque más sofisticado actual es el Aprendizaje en Contexto Tabular (Tabular In-Context Learning o TICL) impulsado por modelos fundacionales como TabPFN^8^. Al aprovechar el meta-aprendizaje sintético previo, TabPFN puede inferir fronteras de decisión precisas simplemente observando un "contexto" de ejemplos de triaje previamente etiquetados. Los estudios han demostrado repetidamente que TabPFN supera de manera consistente a los conjuntos ajustados (tuned ensembles) y redes multicapa en conjuntos de datos con **N < 1,000**, requiriendo un costo de ajuste cercano a cero^8^.

Sin embargo, el enfoque de aprendizaje en contexto puro experimenta una degradación del rendimiento cuando la heterogeneidad de las características clínicas (signos vitales mezclados con notas clínicas dispersas) aumenta. Para abordar este cuello de botella, la literatura de 2026 introduce el marco **AWARE** (Alineación de Recuperación para Registros Clínicos). AWARE soluciona la debilidad de las métricas de distancia ingenuas utilizadas para poblar las ventanas de contexto de los modelos TICL^26^ *(referencia corregida — ver Nota de auditoría)*. AWARE utiliza el aprendizaje de incrustaciones (embeddings) supervisadas y adaptadores ligeros (lightweight adapters) para ponderar dinámicamente la recuperación de casos pasados. En lugar de recuperar pacientes pasados basándose en características escasas o ruido, AWARE alinea la recuperación emparejando estrictamente variables específicas de la tarea (como patrones raros de taquicardia) para construir el contexto, mejorando las métricas de área bajo la curva de precisión-recuerdo (AUPRC) hasta en un 12.2% en configuraciones de desequilibrio extremo^26^ *(referencia corregida y cifra verificada — ver Nota de auditoría)*.

### 3.2 Manejo del Desequilibrio de Clases en los Niveles ESI

El sistema ESI es inherentemente problemático desde una perspectiva algorítmica debido a su distribución ordinal severamente sesgada. El Nivel ESI 3 (urgente, que requiere múltiples recursos pero no es de vida o muerte inminente) abarca la inmensa mayoría de las visitas al servicio de urgencias (comúnmente entre el 50% y el 60%), mientras que el Nivel ESI 1 (inmediato, requiere intervención para salvar la vida) y el Nivel 5 (no urgente) representan las clases minoritarias raras^1^. Un clasificador ingenuo optimizará para la precisión global simplemente prediciendo ESI 3 para casi todos los pacientes, provocando un fallo catastrófico en el triaje crítico^27^.

Las metodologías SOTA para entrenar clasificadores robustos frente a la rareza extrema de los resultados ESI incluyen:

1. **Clasificación Sensible a los Costos y Pérdida Focal (Focal Loss):** Los modelos más avanzados abandonan la pérdida de entropía cruzada estándar en favor de matrices de penalización asimétricas. El sub-triaje (por ejemplo, asignar ESI 3 a un paciente que requiere ESI 1) recibe un costo punitivo drásticamente mayor que el sobre-triaje^3^. Simultáneamente, se implementa la función de Pérdida Focal (Focal Loss). Originalmente conceptualizada para la detección de objetos densos, esta función reduce dinámicamente la ponderación de los ejemplos mayoritarios bien clasificados (ESI 3) multiplicando la pérdida por un factor de modulación **(1 − pₜ)^γ**. Esto obliga al optimizador de la red a concentrar sus gradientes en ejemplos difíciles, mal clasificados y raros, garantizando una representación justa de las clases críticas de emergencia^1^.

2. **Aumento Tabular mediante Datos Sintéticos Fidedignos:** Las técnicas de sobremuestreo heredadas (como SMOTE) han sido reemplazadas por la generación de datos tabulares a gran escala empleando Redes Generativas Antagónicas de Wasserstein con Penalización de Gradiente (WGAN-GP) y modelos de difusión tabulares^28^. Estos modelos sintetizan registros de pacientes de alta fidelidad que preservan la privacidad^28^. Sin embargo, el desafío de la síntesis clínica es evitar violaciones semánticas (por ejemplo, generar un registro sintético de una paciente de 80 años embarazada). Marcos recientes, como **"MFTabPFN" (Multi-fidelity Tabular Prior-Data Fitted Network)** *(cita no verificada — no se localizó esta fuente ni el nombre exacto del modelo en ninguna búsqueda; tratar con escepticismo hasta confirmar la fuente primaria, ver Nota de auditoría)*, permitirían la integración de datos de baja y alta fidelidad en un esquema de aprendizaje activo para asegurar que los pacientes aumentados artificialmente para el Nivel ESI 1 obedezcan lógicas inter-atributos estrictas y mejoren las fronteras de predicción de condiciones de riesgo.

## 4. Explicabilidad en el Flujo de Trabajo Clínico: Diseño UI/UX y Racionalización del LLM

Para que un CDSS sea asimilado por el personal de enfermería encargado del triaje, el sistema debe presentar su razonamiento de una manera que coincida con la heurística humana. La simple proyección de arquitecturas matemáticas en una interfaz gráfica rápidamente genera una disonancia cognitiva. Cuando se presentan salidas clásicas de XAI —como los gráficos de cascada de SHAP, mapas de calor de características o densos pesos log-odds— a médicos y enfermeras, la carga cognitiva aumenta sustancialmente. Este exceso de datos brutos requiere un procesamiento mental intensivo durante picos de alto estrés en emergencias, desencadenando invariablemente **fatiga de alertas** (alert fatigue), donde los clínicos ignoran de manera proactiva o reactiva las recomendaciones del CDSS^29^.

### 4.1 Autonomía Apoyada (Scaffolded Autonomy) y Reducción de la Carga Cognitiva

Las últimas investigaciones sobre interacción humano-computadora en salud descartan los paneles (dashboards) estadísticos densos en favor de una "autonomía apoyada epistemológicamente" (scaffolded autonomy)^34^. En este paradigma de interfaz de usuario/experiencia de usuario (UI/UX), la visualización de datos es altamente interactiva, personalizable y filtra agresivamente las variables no informativas^35^. En lugar de obligar al enfermero a deducir cómo una variable aislada (ej. frecuencia cardíaca) afectó la predicción, los sistemas modernos agregan y contextualizan dinámicamente estos factores basándose en la gravedad del momento y la familiaridad del clínico con la herramienta^11^.

### 4.2 El Cambio de Paradigma: Justificaciones en Lenguaje Natural a través de LLMs

La frontera absoluta de la explicabilidad clínica (2024-2026) ha abandonado por completo los gráficos de atribución aislados, reemplazándolos con **justificaciones en lenguaje natural generadas por Modelos de Lenguaje Grande (LLMs)** acoplados a motores analíticos^7^.

El concepto de un **CDSS Empático (empathic-CDSS)** representa este estado del arte. Estos marcos integran modelos tabulares deterministas o causales con módulos de computación afectiva (que monitorean el estrés y la urgencia clínica del operador) y un modelo fundacional de lenguaje^11^. El flujo de trabajo funciona de la siguiente manera:

1. El clasificador EBM genera una predicción exacta del nivel ESI basada en datos estructurados y extrae los pesos causales principales.
2. Estos valores estructurados se inyectan en un LLM finamente ajustado que actúa exclusivamente como traductor semántico.
3. El LLM convierte estimaciones causales en narrativas fluidas (ej., *"El modelo recomienda priorizar Nivel ESI 2 porque la caída del paciente en la presión arterial sistólica [90 mmHg] y la taquicardia [115 bpm] sugieren un riesgo de sepsis no compensada, dados sus antecedentes en la historia clínica"*).
4. Basado en el nivel de estrés operativo (capturado por módulos empáticos), la interfaz modula la longitud y la complejidad semántica de la alerta para prevenir la fatiga cognitiva^11^.

Este formato narrativo permite al clínico verificar rápidamente la lógica subyacente escaneando sintaxis médica familiar en lugar de decodificar matrices estadísticas, lo que impulsa exponencialmente la adopción, la confianza y la audibilidad del proceso de triaje^11^.

### 4.3 Mitigación de Alucinaciones en la Arquitectura LLM

Aunque la síntesis en lenguaje natural es transformadora, delegar la lógica de triaje a un LLM puro es extremadamente peligroso. Los LLMs son propensos a generar "alucinaciones": información clínica factualmente incorrecta, referencias médicas inventadas, dosificaciones fabricadas o contraindicaciones inexistentes, todo presentado con un tono autoritario y plausible^7^.

Para prevenir catástrofes de seguridad en el CDSS, la investigación más rigurosa estipula que los LLMs nunca deben actuar como el motor de diagnóstico primario. Deben ser implementados bajo un marco de **Generación Aumentada por Recuperación (RAG)** altamente constreñido, operando en configuraciones de "temperatura cero" (determinismo máximo)^38^. En esta arquitectura, el LLM es despojado de autonomía de inferencia médica; su única función es estructurar oraciones utilizando los pesos causales inmutables derivados del modelo EBM (caja de cristal). Evaluaciones comparativas recientes señalan que modelos de la familia Claude lideran en consistencia y transparencia clínica para estas tareas de traducción de datos-a-texto^39^ *(afirmación moderada respecto al original — el extracto disponible respalda el liderazgo en consistencia, no una cifra específica de reducción de la tasa de alucinaciones; ver Nota de auditoría). Nótese además que, a la fecha de esta auditoría, la generación de modelos Claude vigente es Claude Sonnet 5 (la referencia original data de cuando "Claude 4 Sonnet" era el modelo más reciente evaluado).*

## 5. Métricas de Referencia Cuantitativas (Baselines) para el Triaje ESI

Un CDSS de triaje no puede evaluarse de manera segura utilizando la precisión (accuracy) multinivel tradicional, dada la naturaleza ordinal del índice ESI y la asimetría de sus clases. Las siguientes métricas y sus objetivos de referencia (baselines) actuales dictan el estándar científico riguroso que todo modelo novedoso para el año 2026 debe superar^9^.

### 5.1 Marco de Evaluación SOTA

1. **Coeficiente Kappa Ponderado Cuadrático (κw):** Esta es la métrica de oro para escalas ordinales como el ESI^40^. A diferencia de la precisión simple, κw penaliza las clasificaciones erróneas en función de la magnitud de la distancia entre la clase predicha y la real. Clasificar un paciente ESI 1 (Requiere Resucitación) como ESI 2 (Emergente) aplica una penalización moderada; clasificarlo como ESI 5 (No Urgente) aplica una penalización cuadrática masiva. Además, este coeficiente ajusta la concordancia aleatoria por azar, ofreciendo la reflexión más precisa de la fiabilidad clínica frente a expertos médicos^40^.

2. **F1-Macro (Multiclase):** Para asegurar que el modelo no esté simplemente subyugando el resultado maximizando la precisión de la clase ESI 3 predominante, la métrica F1-Macro evalúa el desempeño predictivo equilibrado computando el puntaje F1 independientemente para los cinco niveles y promediándolos. Esto fuerza al algoritmo a demostrar alta sensibilidad y precisión en la identificación crítica y desafiante de las minorías ESI 1 y ESI 5^40^.

3. **AUROC (Área Bajo la Curva de Características Operativas del Receptor):** Aunque el AUROC es el estándar para resultados binarios, en la clasificación ESI de 5 niveles se utiliza bajo un marco de *Uno contra el Resto* (One-vs-Rest, OVR). Evaluar el AUROC específicamente para la detección de ESI Nivel 1 frente a todos los demás, o ESI 2 frente a los demás, permite al investigador discernir la capacidad discriminatoria absoluta del modelo para pacientes de altísima prioridad, independientemente de los umbrales de decisión elegidos^18^.

4. **Calibración de Probabilidades (ECE y Puntuación Brier):** Un sistema en el que una enfermera pueda confiar debe ser probabilísticamente honesto. Si el modelo afirma tener un 85% de confianza en que el caso es ESI 2, empíricamente el 85% de esos pacientes en la cohorte histórica deben pertenecer a dicha clase. El **Error Esperado de Calibración (ECE)** mide la desviación entre la precisión empírica y la confianza predictiva por intervalos. La **Puntuación Brier** computa el error cuadrático medio de estos pronósticos probabilísticos^9^. Redes neuronales profundas sin ajuste (uncalibrated DNNs) son notoriamente sobre-confiadas y deben ser penalizadas severamente bajo estos criterios.

### 5.2 Objetivos de Referencia Cuantitativa (2024-2026)

Las evaluaciones retrospectivas a gran escala comparando agentes LLM (DeepSeek v3.1, Gemini 2.5, Claude Sonnet 4) frente a conjuntos tabulares optimizados revelan que los LLMs *zero-shot* luchan por lograr una concordancia clínica fuerte, alcanzando puntuaciones **κw ≈ 0.467** y una precisión bruta de ~61.7% (lo cual se considera alineación moderada)^40^. Sin embargo, los modelos de aprendizaje automático tabulares dedicados elevan drásticamente este techo de referencia.

Para que un CDSS para la clasificación de los 5 niveles del ESI sea considerado superior al estado del arte actual, debe establecer como objetivo batir las siguientes métricas base derivadas de investigaciones con cohortes rigurosas^9^:

| Métrica Científica | Baseline Mínimo Aceptable | Objetivo SOTA (Modelos Tabulares Optimizados) | Relevancia Clínica para Enfermería ESI |
|---|---|---|---|
| **Kappa Ponderado Cuadrático (κw)** | > 0.65 | 0.80 – 0.85+ | Garantiza la penalización masiva por sub-triaje severo (ej. predecir Nivel 4 a un paciente de Nivel 1). |
| **F1-Macro (5 Clases)** | > 0.60 | 0.75 – 0.80+ | Asegura que el modelo protege a los pacientes con perfiles de extrema rareza (Clases 1 y 5). |
| **AUROC (OVR, enfoque en ESI 1 y 2)** | > 0.85 | > 0.95 **para ESI 1 y 2** | Demuestra el poder de discriminación absoluta de condiciones de deterioro inminente. |
| **Precisión Bruta (Raw Accuracy)** | > 70.0% | 82.0 – 87.0% | Alineación global con las decisiones basales de los médicos experimentados. |
| **Error Esperado de Calibración (ECE)** | < 0.10 | < 0.03 | Garantiza salidas probabilísticas empíricamente verdaderas para fomentar la confianza. |
| **Puntuación Brier** | < 0.15 | < 0.05 | Confirma una precisión global en la probabilidad de todas las distribuciones posibles. |

## 6. Conclusiones y Recomendaciones Estratégicas para el Diseño del CDSS

Basado en la convergencia de la investigación biomédica y la algoritmia de vanguardia (2023-2026), el desarrollo de un Sistema de Soporte a la Decisión Clínica (CDSS) para el triaje en el departamento de emergencias exige evitar los enfoques legados centrados en el rendimiento opaco. Para priorizar la confianza clínica sin comprometer la precisión, se formulan las siguientes recomendaciones directrices:

1. **Fundamentos Arquitectónicos:** Se debe abandonar el desarrollo de redes neuronales profundas de caja negra que dependan de explicadores post-hoc como SHAP o LIME debido a su inestabilidad y limitaciones computacionales. La arquitectura óptima es la implementación de **Máquinas de Potenciación Explicables (EBMs)**. Estos Modelos Aditivos Generalizados garantizan un rendimiento predictivo equivalente a XGBoost, al tiempo que exponen matemáticamente la influencia independiente e interactiva exacta de cada biomarcador sin aproximaciones.

2. **Manejo Táctico de Datos Limitados:** En escenarios donde el CDSS deba entrenarse hiperlocalmente con historiales reducidos (menos de 1,000 registros), se debe explotar el aprendizaje en contexto tabular proporcionado por **TabPFN (v3)**. Para mitigar la pérdida de rendimiento frente a la heterogeneidad extrema del EHR, este modelo fundacional debe estar enlazado con la alineación de recuperación semántica **AWARE**, garantizando que el contexto se pueble únicamente con variables afines a las tareas clínicas. Simultáneamente, el Nivel ESI 1 debe ser sobremuestreado sintéticamente empleando modelos de difusión tabulares *(la referencia original a "MFTabPFN" no pudo verificarse — ver Nota de auditoría)* optimizados con Pérdida Focal (Focal Loss) para combatir el desequilibrio natural de frecuencias.

3. **Filosofía de Interfaz (UI/UX):** La adopción por parte del personal de enfermería será un fracaso si el sistema provoca fatiga cognitiva a través de métricas matemáticas densas. El diseño del front-end debe utilizar **Justificaciones en Lenguaje Natural estructuradas mediante Modelos de Lenguaje Grande (LLMs)**. Utilizando un marco de Generación Aumentada por Recuperación con temperatura ajustada a cero, el LLM debe funcionar únicamente como el traductor lingüístico de los pesos causales dictados por el EBM subyacente. Esto promueve la "autonomía apoyada", proveyendo resúmenes narrativos rápidos durante las oleadas de alto volumen de urgencias, y atenuando dramáticamente la fatiga de alertas.

4. **Optimización Orientada a la Seguridad:** La fase de entrenamiento y selección del modelo debe ignorar la precisión global y en su lugar emplear el **Coeficiente Kappa Ponderado Cuadrático (κw)** y el **F1-Macro** como las verdaderas funciones de evaluación de aptitud, asegurando que el modelo esté patológicamente aterrado de realizar un sub-triaje peligroso.

*Este informe es solo para fines informativos. Para asesoramiento médico o diagnóstico, consulte a un profesional.*

---

## Referencias citadas en el texto

1. Machine Learning-Based Model to Classify Emergency Severity — https://pmc.ncbi.nlm.nih.gov/articles/PMC12758047/
3. MEJORA DEL PROCESO "ATENCIÓN URGENTE DEL PACIENTE" — https://www.tdx.cat/bitstream/handle/10803/691995/mba1de1.pdf?sequence=1&isAllowed=y
4. Clinical Safety Validation of Interpretable Deep Learning for ESI — https://www.researchgate.net/publication/403991924_Clinical_Safety_Validation_of_Interpretable_Deep_Learning_for_ESI-Free_Emergency_Department_Triage_Using_a_Dual-Attention_Architecture
6. olaflaitinen/fedmml-ed-triage · Datasets at Hugging Face — https://huggingface.co/datasets/olaflaitinen/fedmml-ed-triage
7. Deep learning and generative AI for medical imaging and clinical — https://www.frontiersin.org/journals/digital-health/articles/10.3389/fdgth.2026.1890072/full
8. Revisiting Deep Learning Models for Tabular Data — https://www.researchgate.net/publication/353071015_Revisiting_Deep_Learning_Models_for_Tabular_Data
9. Why do tree-based models still outperform deep learning on tabular data — https://www.researchgate.net/publication/362123616_Why_do_tree-based_models_still_outperform_deep_learning_on_tabular_data
11. Emotion-Adaptive Large Language Model–Driven Clinical Decision — https://pmc.ncbi.nlm.nih.gov/articles/PMC13241800/
12. Accurate intelligible models with pairwise interactions — https://www.researchgate.net/publication/262206089_Accurate_intelligible_models_with_pairwise_interactions
16. New Nature Paper on TabPFN: the best performing predicting tool in small tabular datasets — https://www.smalldata-initiative.de/2025/01/new-nature-paper-on-tabpfn-the-best-performing-predicting-tool-in-small-tabular-datasets/
17. Large Models for Small Tables: Adapting Tabular Foundation Models to EHR Data — https://pmc.ncbi.nlm.nih.gov/articles/PMC13274287/
18. TabPFN-based explainable machine learning for predicting… — https://www.ovid.com/jnls/md-journal/fulltext/10.1097/md.0000000000050472~tabpfn-based-explainable-machine-learning-for-predicting
21. Established Machine Learning Matches Tabular Foundation Models in Clinical Predictions — https://www.medrxiv.org/content/10.64898/2026.02.02.26345274v1.full-text *(verificado — ver Nota de auditoría)*
22. TabPFN-3: Technical Report — https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf
24. TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling — https://www.researchgate.net/publication/385443702_TabM_Advancing_Tabular_Deep_Learning_with_Parameter-Efficient_Ensembling *(uso corregido — ver Nota de auditoría; solo respalda las afirmaciones sobre TabM, no sobre AWARE)*
26. Retrieval-aligned Tabular Foundation Models Enable Robust… — https://arxiv.org/html/2604.01841v3 *(añadida como cita activa tras la corrección de atribución — ver Nota de auditoría)*
27. Artificial Intelligence Techniques to Predict the Airway Disorders/Illness — https://www.researchgate.net/publication/363938788_Artificial_Intelligence_Techniques_to_Predict_the_Airway_Disorders_Illness_A_Systematic_Review
28. A Comprehensive Survey of Synthetic Tabular Data Generation — https://www.researchgate.net/publication/391057666_A_Comprehensive_Survey_of_Synthetic_Tabular_Data_Generation
29. A Framework for Effective Human Oversight of AI Systems — arXiv — https://arxiv.org/html/2605.16278v1
34. Empowering Patient Autonomy: The Role of Large Language Models — https://pmc.ncbi.nlm.nih.gov/articles/PMC7618141/
35. Data visualization in AI-assisted decision-making: a systematic review — https://www.researchgate.net/publication/394900363_Data_visualization_in_AI-assisted_decision-making_a_systematic_review
38. Large Language Models in Clinical Practice — https://physicianaihandbook.com/practical/llm-practice.html
39. Governing LLMs and AI Agents in Real-World Outcomes Research — https://pharmasug.org/proceedings/2026/RW/PharmaSUG-2026-RW-343.pdf *(afirmación moderada — ver Nota de auditoría)*
40. Is Artificial Intelligence Ready for Emergency Department Triage? A Retrospective Evaluation of Multiple Large Language Models in 39,375 Patients — https://www.researchgate.net/publication/400823170 *(verificado como estudio real — ver Nota de auditoría)*

## Materiales adicionales no citados en el texto (conservados del original)

Estas fuentes aparecían en la bibliografía original pero ninguna afirmación del cuerpo del informe las invocaba. Se conservan por ser temáticamente relevantes, pero no respaldan ninguna cifra específica del texto:

- Mastering the Emergency Severity Index (ESI) — TriageIQ — https://www.triageiq.com/mastering-the-emergency-severity-index-esi
- Tabular Data: Deep Learning is Not All You Need — https://www.researchgate.net/publication/352209413_Tabular_Data_Deep_Learning_is_Not_All_You_Need
- (PDF) Survival In-Context: Prior-fitted In-context Learning Tabular Foundation Model for Survival Analysis — https://www.researchgate.net/publication/403379568
- Precision Medicine Faces Small-Cohort Data Challenge — https://healthmanagement.org/c/it/News/precision-medicine-faces-small-cohort-data-challenge
- VOLUME 32 ISSUE 5 September 2026 (Diagnostic and Interventional Radiology) — https://www.dirjournal.org/pdf/beb8919b-f013-4ea1-b1c8-40332e840fe1/issues/2026-032-005.pdf
- Human-in-the-Loop Artificial Intelligence: A Systematic Review — MDPI — https://www.mdpi.com/1099-4300/28/4/377
- Trustworthy Personalization from Multimodal Health Data — https://escholarship.org/content/qt05g4z3ff/qt05g4z3ff.pdf
- Predicting Emergency Severity Index (ESI) level, hospital admission — https://researchonline.ljmu.ac.uk/id/eprint/26867/1/s12911-025-02941-9.pdf *(altamente relevante al tema central; se recomienda incorporarla explícitamente en una futura revisión)*
- AutoGluon-Tabular: Robust and Accurate AutoML for Structured Data — https://www.researchgate.net/publication/339972531_AutoGluon-Tabular_Robust_and_Accurate_AutoML_for_Structured_Data

## Referencias eliminadas de la versión original

**Irrelevantes / fuera de tema para un informe clínico** (removidas por completo):
- "Integrating Pharmacovigilance Into Quality And Regulatory Decision" (farmacovigilancia regulatoria, sin relación con triaje ESI)
- "Game App Development Services Dubai" (empresa de desarrollo de videojuegos, sin ninguna relación con el tema)
- "Other Workshops and Events (2026) - ACL Anthology" (listado genérico de talleres de lingüística computacional)
- "AI-Driven Business Transformation; Strategies and Frameworks" (curso genérico de negocios)
- "Biological Intelligence Vs Artificial Intelligence" (documento de Scribd, sin autoría verificable)
- "Күрделі жүйелерді оңтайландыру мәселелері" (actas de un congreso en kazajo sobre optimización de sistemas complejos, sin relación temática)

**Duplicados exactos de referencias ya citadas** (removidas, conservando la cita original):
- Versión duplicada de la referencia 29 (mismo paper de arXiv sobre supervisión humana de IA, distinto formato de URL)
- Versión duplicada de la referencia 17 (mismo paper sobre TabPFN/EHR, espejo en QxMD)
- Versión duplicada de la referencia 21 (mismo estudio medRxiv, espejo en ResearchGate)
