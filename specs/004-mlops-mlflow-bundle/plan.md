# Plan 004 — MLOps Local (MLflow SQLite), Puerta de Promoción y Bundle `@champion`

- **Spec:** [spec.md](spec.md) (`aprobada`)
- **Principios:** [constitucion.md](../../docs/constitucion.md) (`v1.0`)

## Archivos a crear / modificar

- **Dependencias y configuración externalizada:**
  - `pyproject.toml`: añadir `mlflow>=3.0` y `joblib>=1.4` (aprobado por el usuario).
  - `config/config.yaml` y `src/credit_loss/config.py`: añadir `RegistryConfig` (`experiment_name`, `registered_model_name`, `champion_alias`, `artifact_root`, `require_oof_and_test_pass`).
- **Lógica pura sin dependencia de MLflow (`src/credit_loss/registry/`):**
  - `src/credit_loss/registry/lineage.py`: linaje Git, hash canónico SHA-256 de configuración, lectura de `data/interim/dataset_manifest.json` y resolución absoluta de `sqlite:///...` y `artifact_root`.
  - `src/credit_loss/registry/bundle.py`: contratos Pydantic `BundleManifest` (`gate_status: Literal["PASS"]`), `FinancialBounds`, `FeatureSchemaArtifact`, `ChampionBundle`, `export_champion_bundle` (staging atómico + verificación de paridad/cotas + reemplazo seguro), `load_champion_bundle` y `verify_champion_bundle`. **Cero imports de `mlflow`.**
- **Borde MLOps aislado (`MlflowClient`):**
  - `src/credit_loss/registry/tracking.py`: `log_training_run` y `log_stress_test_run` sobre `MlflowClient(tracking_uri=...)` sin mutar estado global; registra `DISQUALIFIED` con `promotable=false` sin empaquetar artefacto promovible y `PASS` con artefacto `bundle/`.
  - `src/credit_loss/registry/promotion.py`: `PromotionBlockedError`, listado y selección Pareto (`capital_optimal` vs `accuracy_optimal`), registro de `ModelVersion`, asignación de aliases (`@champion_<profile>` y `@champion`) y exportación verificada a `models/champion/`.
  - `src/credit_loss/registry/__init__.py`: exportaciones limpias preservando el aislamiento de `registry.bundle` respecto a `mlflow`.
- **CLI y pruebas:**
  - `src/credit_loss/cli.py`: extender `train` (`--no-track`, `--run-name`, `--promote`) y `stress-test` (`--no-track`, `--attach-run-id`), y añadir `promote` (`--run-id`, `--profile`, `--list-only`, `--no-export`) y `verify-bundle` (`--bundle-dir`).
  - `tests/test_config.py`, `tests/test_bundle.py` y `tests/test_registry.py`.

## Interfaz externa y decisiones clave

- **CLI:**
  - `uv run credit-loss train [--no-track] [--run-name NAME] [--promote] [...]`
  - `uv run credit-loss stress-test [--no-track] [--attach-run-id RUN_ID] [...]`
  - `uv run credit-loss promote [--run-id RUN_ID | --profile capital_optimal|accuracy_optimal] [--list-only] [--no-export]`
  - `uv run credit-loss verify-bundle [--bundle-dir PATH]`
- **Decisiones clave aprobadas:**
  - `MlflowClient(tracking_uri=...)` en lugar de estado global de `mlflow` para aislar pruebas unitarias y evitar acoplamiento al `cwd`.
  - Un único Registered Model (`credit_loss_ecl`) con aliases `@champion_capital_optimal`, `@champion_accuracy_optimal` y `@champion` (activo para `models/champion/`).
  - Compuerta estricta: solo son promovibles corridas con `PASS` simultáneo en OOF y TEST; `BundleManifest` exige `gate_status == "PASS"` a nivel de esquema.
  - Serialización modular por componente (`.joblib` + `feature_schema.json` + `manifest.json` con SHA-256) y swap atómico tras verificación.

## Bloques de ejecución

- [x] **Bloque 1 — Dependencias y `RegistryConfig`:** añadir `mlflow>=3.0` y `joblib>=1.4` en `pyproject.toml`, ejecutar `uv sync`, extender `config/config.yaml`, `src/credit_loss/config.py` y `tests/test_config.py`. *(RF-6)*
  - **Hecho cuando:** `uv run pytest tests/test_config.py`, `uv run ruff check .` y `import mlflow` funcionan limpios.
- [x] **Bloque 2 — Linaje y bundle autocontenido sin MLflow:** implementar `lineage.py` y `bundle.py` y cubrir con `tests/test_bundle.py` (paridad batch/`OriginationLoan`, bloqueo `DISQUALIFIED`, integridad SHA-256, swap atómico y cero import de `mlflow`). *(RF-4, RF-5)*
  - **Hecho cuando:** `uv run pytest tests/test_bundle.py` y `uv run ruff check .` en verde.
- [x] **Bloque 3 — Tracking MLflow local y promoción Pareto:** implementar `tracking.py`, `promotion.py` y `__init__.py`, cubriendo en `tests/test_registry.py` corridas `PASS`/`DISQUALIFIED`, bloqueo de promoción, selección Pareto, aliases `@champion*` y stress-test en SQLite temporal. *(RF-1, RF-2, RF-3)*
  - **Hecho cuando:** `uv run pytest tests/test_registry.py` y `uv run ruff check .` en verde.
- [x] **Bloque 4 — CLI y ejecución real sobre cartera completa (`2,139,643` filas):** integrar subcomandos en `src/credit_loss/cli.py`, correr candidatos reales (`hist_gbdt` `capital_optimal`, `hist_gbdt` `accuracy_optimal`, `linear_baseline` `capital_optimal` y control `DISQUALIFIED` `--no-calibration`) en `sqlite:///mlflow.db`, promover `@champion` y validar `models/champion/` con `credit-loss verify-bundle` sin MLflow. *(RF-6, RF-7)*
  - **Hecho cuando:** tabla Pareto real poblada en `mlflow.db`, promoción del run `DISQUALIFIED` bloqueada, `@champion` activo y `verify-bundle` + aislamiento sin MLflow en verde.
- [x] **Bloque 5 — Auditoría SDD, walkthrough y cierre de Fase 4:** ejecutar suite completa (`uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`), presentar evidencia completa y comando `mlflow ui`, esperar aprobación para marcar `spec.md` como `implementada` y actualizar `HANDOFF.md`. *(RF-1..RF-7)*
  - **Hecho cuando:** 100% de checks en verde y aprobación del usuario para cierre de Fase 4.
