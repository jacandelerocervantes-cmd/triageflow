# [HISTÓRICO / ARCHIVADO] Handoff: Auth, Dataset Externo e Infraestructura (Nube vs Local)

> [!IMPORTANT]
> **DOCUMENTO HISTÓRICO ARCHIVADO (Fase Previa Hackathon — 2026-09-17)**  
> Este documento se conserva exclusivamente como registro histórico de decisiones de diseño previo.
> **Las instrucciones relativas al frontend (`web/`, Next.js, `proxy.ts`, npm y Vitest) han quedado obsoletas y deshabilitadas**: el frontend físico ha sido eliminado por completo del proyecto en favor de una arquitectura exclusiva de backend API REST FastAPI en Python.
> **Estado:** ARCHIVADO / HISTÓRICO (No constituye instrucción vigente).

---

## 0. Resumen de decisiones (para no releer todo)

| Decisión | Elegido para el HACKATHON (2 días) | Elegido a LARGO PLAZO (post-hackathon) |
|---|---|---|
| Proveedor de identidad | **Zitadel** (self-hosted, Docker) | **Keycloak** (migración documentada, ver §1.3) |
| Dataset de validación externa | **FedMML** (Hugging Face) | Igual, + validación humana ciega si hay tiempo |
| Dónde corre el auth server | **Local (Docker)** durante desarrollo y demo en vivo | Cloud EU (Hetzner/Scaleway) en producción |
| Dónde corre el entrenamiento ML | **Local** (CPU, dataset tabular pequeño) | Local o cloud, es indiferente — nunca fue el cuello de botella |
| Dónde corre la demo el día del hackathon | **Local**, con fallback desplegado en cloud EU | Cloud EU permanente |

---

## 1. Autenticación

### 1.1 Qué implementar ahora (Zitadel)

1. Levantar Zitadel vía Docker Compose **localmente** (no en cloud todavía — ver §3 para el porqué).
2. Crear un "Project" en Zitadel para `ai-clinical-triage` con tres roles: `nurse`, `physician`, `admin`.
3. *(OBSOLETO / ELIMINADO)* Integrar en `web/`:
   - *Nota histórica*: Se exploró `web/proxy.ts` durante la fase preliminar. Toda la capa `web/` ha sido eliminada. La inyección de cabeceras de seguridad y autenticación se realiza exclusivamente en Python mediante `api/middleware/security_headers.py` y `api/auth.py`.
4. Integrar en `api/main.py`:
   - Middleware/dependency de FastAPI que valide el JWT emitido por Zitadel (JWKS endpoint local) en cada request a `/api/v1/triage/*`.
   - El endpoint `POST /api/v1/triage/validate/{assessment_id}` (piso de seguridad ya implementado) debe ahora exigir que el usuario autenticado tenga rol `nurse` o `physician`, y **registrar el `user_id` real del JWT** en el `AuditActionType.CLINICIAN_OVERRIDE` (actualmente el audit log no tiene identidad real de usuario — esto lo resuelve).
5. No implementar SSO/SAML con sistemas hospitalarios reales — eso es trabajo de producción, no de hackathon. Solo login por email/password + JWT es suficiente para la demo.

### 1.2 Qué NO hacer (para no perder tiempo)
- No implementar Keycloak ahora. Es más pesado de levantar (JVM + base de datos) y no aporta nada visible en la demo de 2 días.
- No implementar multi-tenancy (varios hospitales) — un solo tenant/org es suficiente.
- No implementar 2FA/MFA — mencionarlo como roadmap en el pitch es suficiente.

### 1.3 Nota para el pitch (decisión a largo plazo)
Documentar en `README.md` o en la presentación: *"Zitadel fue elegido para el prototipo por velocidad de implementación y por ser self-hosted en infraestructura europea (Suiza). Para producción hospitalaria real, la arquitectura de auth está diseñada para migrar a Keycloak por su madurez en federación SAML2/LDAP con sistemas de identidad hospitalarios existentes."*

---

## 2. Dataset externo de validación (FedMML)

### 2.1 Qué descargar (esto lo hace Anton, no Antigravity — requiere aceptar condiciones en Hugging Face)

1. Crear cuenta gratuita en [huggingface.co](https://huggingface.co) si no tienes una.
2. Ir a `https://huggingface.co/datasets/olaflaitinen/fedmml-ed-triage`, aceptar las condiciones de acceso (comparten solo email de contacto, no hay proceso de aprobación manual).
3. Descargar el dataset completo (22.6 MB total, formato tabular — probablemente Parquet/CSV, confirmar formato exacto en la pestaña "Files" del repo) a `AI CLINICAL TRIAGE/data/external/fedmml_ed_triage/`.
4. Generar un token de acceso de Hugging Face (Settings → Access Tokens, permisos "read" bastan) por si Antigravity necesita descargarlo programáticamente con `huggingface_hub`. Guardarlo en `.env` local como `HUGGINGFACE_TOKEN` — **nunca commitear este archivo**.

### 2.2 Qué implementar (Antigravity)

1. Script `ml_engine/external_validation.py`:
   - Carga el dataset FedMML desde `data/external/fedmml_ed_triage/`.
   - Mapea sus columnas al esquema interno (`heart_rate`, `systolic_bp`, `spo2`, etc. — los nombres son casi idénticos al dataset propio, ver el data instance de ejemplo abajo).
   - Ejecuta el modelo EBM ya entrenado (`ml_engine/models/ebm_triage_model.joblib`) **sin reentrenar** sobre una muestra de FedMML (recomendado: 2,000-5,000 filas estratificadas por `esi_level`, no las 87k completas — es innecesario y más lento sin ganar nada).
   - Reporta κw, F1-macro, AUROC, accuracy **sobre este set externo** y los compara contra las métricas del set interno (400 filas) en una tabla nueva en `docs/EXTERNAL_VALIDATION_REPORT.md`.
2. **Importante — no maquillar el resultado**: se espera que las métricas bajen respecto al 1.000 actual. Eso es lo correcto y lo que hay que explicar en el pitch: el modelo generaliza razonablemente (ej. κw~0.75-0.85) a un dataset generado por un proceso distinto, lo cual es más creíble que un 1.000 perfecto en un solo set circular.
3. Opcional si hay tiempo el día 2: repetir el mismo test filtrando FedMML solo a los países europeos (Dinamarca, Letonia) para reforzar el encaje con el tema del hackathon (Baviera/UE).

### 2.3 Formato de referencia de una fila FedMML (para el mapeo de columnas)
```json
{
  "encounter_id": "ENC3005432", "patient_id": "PAT045123", "site_id": 3,
  "country": "Turkey", "age": 67, "sex": "M",
  "chief_complaint": "Chest pain", "clinical_notes": "67yo M c/o Chest pain...",
  "systolic_bp": 165.0, "diastolic_bp": 95.0, "heart_rate": 102.0,
  "respiratory_rate": 22.0, "temperature": 37.8, "spo2": 94.0, "pain_score": 7.0,
  "wbc": 11.2, "hemoglobin": 13.8, "troponin": 0.12, "lactate": 1.8,
  "esi_level": 2
}
```
Nota: incluye laboratorios (`wbc`, `troponin`, `lactate`, etc.) que el modelo actual no usa — no es necesario incorporarlos como features nuevas en 2 días, basta con ignorarlos y validar solo sobre las columnas que el modelo ya conoce.

---

## 3. Nube vs Local — la decisión y por qué

Esto es lo que pediste aclarar directamente: **para esta entrega, todo corre local.** Razones concretas, no genéricas:

| Componente | ¿Nube o Local? | Por qué |
|---|---|---|
| Entrenamiento EBM | Local | El dataset (incluso con FedMML muestreado a 5k filas) es tabular y pequeño. Un EBM entrena en segundos-minutos en un CPU normal. Cloud/GPU no aporta nada aquí — sería gastar tiempo en DevOps que no mejora el resultado. |
| Servidor Zitadel | Local (Docker) durante desarrollo **y durante la demo en vivo** | Si el hackathon depende del wifi del venue para que el auth funcione contra un servidor en la nube, es un punto de falla innecesario el día de la presentación. Local = cero dependencia de red externa durante el pitch. |
| Backend FastAPI + Frontend Next.js | Local para desarrollo; **desplegar además una copia en cloud EU 1 día antes** como fallback | Si el formato de entrega del hackathon incluye jueces revisando el proyecto de forma asíncrona (no solo en vivo), necesitas un link funcionando sin que tu laptop esté encendida. Para eso sí conviene nube — pero solo como respaldo, no como dependencia crítica del día de la demo. |
| Proveedor de cloud (si se usa para el fallback) | **Hetzner o Scaleway** (Alemania/Francia), no AWS/GCP/Azure | Consistente con el argumento de soberanía de datos europea que ya están usando para justificar Zitadel/Keycloak. Usar AWS para el hosting mientras se argumenta "evitamos EE.UU. por GDPR" sería contradictorio si un juez lo nota. |

### 3.1 Qué necesita Anton para el fallback en cloud (solo si hay tiempo el día 2, es lo menos prioritario de todo este documento)
1. Cuenta en [Hetzner Cloud](https://www.hetzner.com/cloud/) (tarjeta de crédito, verificación rápida) — región Núremberg o Falkenstein (Alemania).
2. Servidor más pequeño (CX22 o similar) alcanza sobrado para FastAPI + Next.js + Zitadel en modo demo (no producción con carga real).
3. Dominio opcional (no crítico, se puede usar la IP directa o un subdominio gratuito tipo `nip.io` para pruebas rápidas).

---

## 4. Orden de ejecución recomendado (2 días)

**Día 1:**
1. (Anton) Descargar FedMML + crear cuenta Hugging Face — 15 min.
2. (Antigravity) Validación externa (`external_validation.py`) — es lo que más sube el rubric de rigor técnico, hacerlo primero.
3. (Antigravity) Zitadel local + integración básica de login/roles en frontend y backend.

**Día 2:**
1. (Antigravity) Piso de seguridad + auditoría con identidad real de usuario (JWT → audit log).
2. (Anton, opcional) Cuenta Hetzner + deploy de respaldo si queda tiempo.
3. Pulir el pitch con los dos argumentos nuevos: generalización cross-dataset y soberanía de identidad europea con ruta de migración a Keycloak documentada.
