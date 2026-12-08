# Plan 005 — API Backend Local de Inferencia ECL (`FastAPI`)

- **Spec:** [spec.md](spec.md) (`aprobada`)
- **Principios:** [constitucion.md](../../docs/constitucion.md) (`v1.0`)

## Archivos a crear / modificar

- **Documentación, dependencias y configuración externalizada:**
  - `docs/api_contract.md`: contrato HTTP completo sobre las 39 variables de originación, columnas prohibidas, payloads, respuestas, cotas financieras y códigos HTTP (`200`/`422`/`503`).
  - `pyproject.toml`: declarar `fastapi>=0.115` y `uvicorn>=0.32` en `dependencies` (desacoplados de `mlflow`) y `httpx>=0.28` en `dev`.
  - `config/config.yaml` y `src/credit_loss/config.py`: añadir `ApiConfig` (`host`, `port`, `max_batch_size`, `verify_checksums_on_startup`) y cobertura en `tests/test_config.py`.
- **Endurecimiento de borde de inferencia (`data/schema.py` y `modeling/features.py`):**
  - `src/credit_loss/data/schema.py`: activar `allow_inf_nan=False` en `OriginationLoan` para rechazar `NaN`/`Inf` con `422`.
  - `src/credit_loss/modeling/features.py`: usar `_LOAN_INFERENCE_POLARS_SCHEMA` (`Float64`/`Int64`/`String`) en `loans_to_origination_frame()` sin alterar `ORIGINATION_POLARS_SCHEMA`, evitando truncados de `funded_amnt` decimal y desbordamientos `Int16` con paridad `0.00e+00`.
- **Lógica pura de inferencia y contratos (`src/credit_loss/api/`):**
  - `src/credit_loss/api/schemas.py`: modelos Pydantic v2 estrictos (`HealthResponse`, `ModelInfoResponse`, `LoanPredictionItem`, `SinglePredictResponse`, `BatchPredictRequest`, `BatchPredictResponse`).
  - `src/credit_loss/api/predictor.py`: `ChampionPredictor` sobre `load_champion_bundle()` con validación de esquema, `max_batch_size`, verificación de cotas financieras y **cero imports de `mlflow`**.
- **Borde HTTP FastAPI y CLI:**
  - `src/credit_loss/api/app.py`: `create_app()` con `lifespan` fail-fast, rutas `GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch` y dependencia `503` si el predictor no está cargado.
  - `src/credit_loss/api/__init__.py`: exportaciones limpias sin importar `mlflow`.
  - `src/credit_loss/cli.py`: subcomando `serve` (`--host`, `--port`, `--bundle-dir`) lanzando `uvicorn.run` con manejo limpio de `BundleIntegrityError` (`exit=2`).
- **Pruebas:**
  - `tests/test_api.py`: contrato completo, anti-leakage parametrizado, bordes numéricos/categóricos, paridad exacta, lotes vacíos/excesivos, fail-fast, `503`, aislamiento en subproceso sin `mlflow` y CLI `serve`.

## Interfaz externa y decisiones clave

- **Endpoints:** `GET /health`, `GET /model/info`, `POST /predict`, `POST /predict/batch`.
- **CLI:** `uv run credit-loss serve [--host HOST] [--port PORT] [--bundle-dir PATH]`.
- **Decisiones clave aprobadas:**
  - Incluir `ccf` junto a `pd`, `lgd`, `ead`, `ecl_raw` y `ecl_conservative` para trazabilidad completa de los 3 modelos entrenados.
  - Arranque **fail-fast** en `lifespan` con `verify_checksums_on_startup=true` para no servir un bundle ausente, corrupto o `DISQUALIFIED`.
  - `max_batch_size` configurable en `config/config.yaml` (default `10_000`) en lugar de literales en código.
  - Endpoints de predicción definidos como `def` síncronos para ejecutar la inferencia CPU-bound en el *threadpool* de Starlette sin bloquear el *event loop*.

## Bloques de ejecución

- [x] **Bloque 1 — Spec, contrato HTTP, dependencias y `ApiConfig`:** crear `specs/005-api-backend-local/{spec.md,plan.md}`, `docs/api_contract.md`, actualizar `pyproject.toml` (`uv sync`), `config/config.yaml`, `src/credit_loss/config.py` y `tests/test_config.py`. *(RF-5, RF-6)*
  - **Hecho cuando:** `uv run pytest tests/test_config.py`, `uv run ruff check .` y `import fastapi, uvicorn, httpx` pasan limpios.
- [x] **Bloque 2 — Endurecimiento de esquema e inferencia (`api/schemas.py`, `api/predictor.py`):** añadir `allow_inf_nan=False` en `OriginationLoan`, `_LOAN_INFERENCE_POLARS_SCHEMA` en `loans_to_origination_frame()` e implementar `ChampionPredictor` sin importar `mlflow`. *(RF-1, RF-2, RF-3)*
  - **Hecho cuando:** `uv run pytest tests/test_no_leakage.py tests/test_features.py tests/test_bundle.py`, `uv run credit-loss verify-bundle` y `uv run ruff check .` en verde.
- [x] **Bloque 3 — App FastAPI (`api/app.py`) y CLI `credit-loss serve`:** implementar `create_app()` con `lifespan` fail-fast, los 4 endpoints y el subcomando `serve` en `src/credit_loss/cli.py`. *(RF-1..RF-5)*
  - **Hecho cuando:** `uv run credit-loss serve --help` y `uv run ruff check .` en verde.
- [x] **Bloque 4 — Pruebas `tests/test_api.py`, humo real sobre `models/champion/` y auditoría SDD `validate`:** cubrir todos los RF y casos límite en `tests/test_api.py`, verificar subproceso limpio sin `mlflow`, ejecutar humo HTTP real contra `models/champion/` y correr `validate`. *(RF-1..RF-6)*
  - **Hecho cuando:** `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run credit-loss verify-bundle`, humo HTTP real y auditoría SDD `validate` en verde.
