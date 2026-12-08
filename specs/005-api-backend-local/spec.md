# Spec 005 — API Backend Local de Inferencia ECL (`FastAPI`)

- **Estado:** aprobada
- **Fase:** Fase 5 (`005-api-backend-local`)
- **Principios rectores:** [constitucion.md](../../docs/constitucion.md) (Principios 1, 4, 7, 8, 9 y 10)

## Contexto y objetivo

Tras empaquetar y verificar el bundle autocontenido `@champion` en Fase 4 (`models/champion/`), el sistema necesita exponer la inferencia de pérdida esperada (`ECL = PD × LGD × EAD`) mediante un servicio HTTP local reproducible, desacoplado de MLflow y de los datos de entrenamiento. El objetivo de la Fase 5 es especificar el contrato HTTP sobre variables de originación, implementar el servicio de inferencia local con validación estricta anti-leakage y seguridad financiera, exponer su arranque vía CLI y verificar todos sus invariantes de forma automatizada.

## Requisitos verificables (EARS)

- **RF-1 (Carga segura y fail-fast del bundle `@champion` sin MLflow):** CUANDO la API arranque, EL SISTEMA DEBE cargar exclusivamente el bundle promovido validando el manifiesto, el estado `PASS` de la puerta regulatoria y los checksums SHA-256 de sus artefactos; SI el directorio falta, algún checksum falla o el manifiesto no es `PASS`, ENTONCES EL SISTEMA DEBE abortar el arranque de forma explícita sin importar MLflow ni acceder a datos de entrenamiento.
- **RF-2 (Validación estricta de originación y cortafuegos anti-leakage):** CUANDO se reciba una solicitud de predicción individual o por lote, EL SISTEMA DEBE validar cada préstamo exclusivamente contra las 39 variables de originación (aceptando el alias de columna `num_30+_delinq_in_2yrs` y rechazando campos desconocidos, `grade`, `y`, las 5 columnas de desempeño, valores `NaN`/`Inf` y montos o plazos fuera de dominio con código HTTP `422`).
- **RF-3 (Inferencia individual y por cartera con paridad exacta y cotas financieras):** CUANDO se consulte el endpoint individual o por lote con préstamos válidos (incluyendo nulos estructurales, categorías no vistas en entrenamiento, `dept_paym_income_ratio = -1.0` y montos decimales), EL SISTEMA DEBE devolver `funded_amnt`, `pd`, `ccf`, `ead`, `lgd`, `ecl_raw` y `ecl_conservative` con paridad numérica exacta (`<= 1e-12`) frente al bundle de inferencia, cumpliendo siempre `PD ∈ [0, 1]`, `CCF ∈ [0, 1]`, `LGD ∈ [0, 1]`, `0 <= EAD <= funded_amnt` y `0 <= ECL_conservative <= funded_amnt`, además de totales exactos de cartera (`portfolio_ecl_total`, `portfolio_ecl_raw_total`, `portfolio_funded_amnt_total`) en predicción por lote; SI el lote está vacío o supera el tamaño máximo configurado, ENTONCES EL SISTEMA DEBE rechazarlo con HTTP `422`.
- **RF-4 (Observabilidad mínima y metadatos auditables del modelo):** CUANDO se consulten los endpoints de salud o información del modelo, EL SISTEMA DEBE reportar el estado operativo del servicio (`status`, versión, alias, perfil y `gate_status`) y los metadatos auditables del manifiesto vigente (linaje, política conservadora, métricas OOF/test, cotas financieras, columnas de originación, columnas prohibidas y límite máximo de lote), devolviendo HTTP `503` si el predictor no se encuentra inicializado.
- **RF-5 (Configuración externalizada y arranque por CLI):** EL SISTEMA DEBE gobernar host, puerto, tamaño máximo de lote y verificación de checksums desde la configuración central validada sin literales en código, exponiendo el arranque local del servidor HTTP mediante un subcomando dedicado en el CLI con overrides explícitos de host, puerto y directorio de bundle.
- **RF-6 (Contrato HTTP documentado y verificación end-to-end):** EL SISTEMA DEBE documentar el contrato HTTP completo (endpoints, 39 variables de originación, columnas prohibidas, respuestas, códigos de error y ejemplos) alineado al esquema OpenAPI real y superar la suite automatizada de contrato, anti-leakage, aislamiento sin MLflow y verificación real sobre el bundle `models/champion/`.

## Casos límite no obvios

- **Montos decimales y enteros grandes en JSON:** recibir `funded_amnt = 15000.5` o `0.5` no debe truncarse a entero (`Int32`) ni romper la cota `EAD <= funded_amnt`; enteros válidos grandes en contadores no deben provocar `500` por desbordamiento de `Int16`.
- **Valores no finitos (`NaN`, `Infinity`) o categorías inéditas:** `NaN`/`Infinity` en cualquier campo numérico DEBE rechazarse con `422`, mientras que categorías de texto no vistas en entrenamiento y nulos en variables opcionales DEBEN procesarse sin error devolviendo predicciones finitas y acotadas.
- **Inyección de columnas prohibidas en lotes:** si un único préstamo dentro de un lote incluye `grade` o una columna de desempeño, toda la solicitud DEBE rechazarse con `422` sin emitir predicciones parciales.
- **Bundle ausente, corrupto o `DISQUALIFIED` al arrancar:** cualquier alteración en el manifiesto o en los artefactos serializados DEBE bloquear el arranque con un mensaje de error claro y código de salida no nulo en el CLI.

## Fuera de alcance

- Frontend web, paneles gráficos o interfaz de usuario distinta de la documentación OpenAPI integrada (`/docs`).
- Autenticación, autorización multi-tenant, contenedorización Kubernetes o despliegue en nube.
- Reentrenamiento en línea o recarga en caliente de modelos desde MLflow en runtime.

## Criterios de cierre

1. Contrato HTTP documentado en `docs/api_contract.md`, `ApiConfig` en `config/config.yaml`, paquete `src/credit_loss/api/` (sin importar MLflow) y subcomando `credit-loss serve` implementados.
2. Suite `tests/test_api.py` cubriendo RF-1..RF-6, verificación en subproceso limpio sin `mlflow` en `sys.modules` y prueba real sobre `models/champion/` en verde.
3. Suite completa (`uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run credit-loss verify-bundle`), auditoría SDD `validate`, aprobación del usuario y actualización de `HANDOFF.md`.
