# Handoff — `credit_loss`

## Objetivo activo
Fase 4 (`004-mlops-mlflow-bundle`) implementada y auditada (`validate`: **`CUMPLIDA`**, `83 passed`, `ruff` ok, `mlflow.db` poblado sobre `2,139,643` préstamos, `@champion` `v2` activo y `models/champion/` verificado sin importar `mlflow`). Pendiente únicamente el cierre formal de Fase 4 (mejoras opcionales en `tests/conftest.py` y `docs/architecture.md`, marcar `spec.md` → `implementada`, Bloque 5 `[x]` y `git commit` local si se solicita) antes de iniciar **Fase 5 (`005-api-backend-local`)**.

## Estado verificado (2026-12-08)
- **Git:** cambios de Fase 4 y mejora en `.agents/skills/sdd/SKILL.md` sin commitear en `main` local (`mlflow.db`, `mlruns/`, `models/champion/` gitignored).
- **Datos y split activo (`config/config.yaml`):** `2,139,643` préstamos (`data/interim/`), `seed=42`, `strategy=stratified`, `test_size=0.2` (`train=1,711,714`, `test=427,929`), `cv_folds=5`, `include_issue_year=true`, `model_family=hist_gbdt`, `policy_profile=capital_optimal`, `calibration.target_underestimation_rate=0.092`, `cap_to_funded_amnt=true`, `registry.experiment_name=credit_loss_ecl`.
- **Runs reales registrados en `sqlite:///mlflow.db` (`ECL_real_test=$555,337,850.31`):**
  - `2751f65693` (`hist_gbdt | capital_optimal | efficiency_knapsack`): `ECL_est=$925.19M` (`1.6660x`), `subest=9.18%`, `MAE=$2,546.14`, `MAPE_d=92.61%`, `AUC=0.7604` → **`PASS`** (`credit_loss_ecl v2`, aliases `@champion`, `@champion_capital_optimal`).
  - `cec80828fd` (`linear_baseline | capital_optimal | efficiency_knapsack`): `ECL_est=$989.19M` (`1.7812x`), `subest=9.23%`, `MAE=$2,732.94`, `MAPE_d=95.17%`, `AUC=0.7267` → **`PASS`**.
  - `88fe4ee050` (`hist_gbdt | accuracy_optimal | smooth_tail_ramp`): `ECL_est=$1,152.49M` (`2.0753x`), `subest=9.16%`, `MAE=$2,727.39`, `MAPE_d=83.86%`, `AUC=0.7604` → **`PASS`** (`credit_loss_ecl v1`, alias `@champion_accuracy_optimal`).
  - `f4135b6ef1` (`hist_gbdt | identity`, control): `ECL_est=$568.67M` (`1.0240x`), `subest=12.78%` → **`DISQUALIFIED`** (bloqueo de promoción verificado en CLI con `exit=2`).
- **Bundle `models/champion/` (`6.4 MB`, 7 archivos):** `uv run credit-loss verify-bundle` → `PASS | files=6 (SHA-256 OK) | smoke_loans=2 | max_diff=0.00e+00`; carga e inferencia verificadas en subproceso limpio con `mlflow loaded: False`.
- **Checks:** `uv run pytest -q --tb=short` (`83 passed`, aislado de raíz), `uv run ruff check .` (ok), `uv run ruff format --check .` (`57 files`).

## Decisiones vigentes
- **MLflow local y Registry (`pyproject.toml`):** `mlflow>=3.0` (`3.18.0`) y `joblib>=1.4` (`1.6.0`); `MlflowClient(tracking_uri=...)` aislado; único modelo registrado `credit_loss_ecl` con `@champion_capital_optimal`, `@champion_accuracy_optimal` y `@champion`; promoción exige `PASS` en OOF y TEST + `BundleManifest(gate_status="PASS")` + swap atómico.
- **Serving desacoplado:** `src/credit_loss/registry/bundle.py` tiene cero imports de `mlflow` (carga diferida PEP 562 en `registry/__init__.py`); listo para `api/predictor.py` en Fase 5.
- **Skill `sdd` actualizada:** `.agents/skills/sdd/SKILL.md` exige correr `validate` y mostrar resumen completo + matriz `RF` directo en terminal antes de cerrar fase.
- **Mejoras técnicas identificadas:**
  - Corto plazo (antes de Fase 5 o en cierre Fase 4): guard `autouse` en `tests/conftest.py` protegiendo `mlflow.db`/`mlruns/`/`models/` y runbook de release limpio (`commit` → `train` → `stress-test --attach-run-id` → `promote`) en `docs/architecture.md`.
  - Opcionales post-Fase 5: podar `emp_title` de baja frecuencia (`feature_pipeline.joblib` pesa `5.0 MB` de `6.4 MB`) y caché OOF para calibrar políticas sin reentrenar.

## Archivos activos (rutas exactas)
- `config/config.yaml`, `src/credit_loss/config.py`, `pyproject.toml`, `src/credit_loss/cli.py`
- `src/credit_loss/registry/{lineage.py,bundle.py,tracking.py,promotion.py,__init__.py}`
- `specs/004-mlops-mlflow-bundle/{spec.md,plan.md}` (`Estado: aprobada`, Bloques 1–4 `[x]`, Bloque 5 `[ ]`)
- `models/champion/manifest.json` (gitignored) y `sqlite:///mlflow.db` (gitignored)
- `tests/{test_config.py,test_evaluation.py,test_bundle.py,test_registry.py,conftest.py}`
- `.agents/skills/sdd/SKILL.md` y `docs/architecture.md`

## Próximo paso exacto
1. Decidir si aplicar las dos mejoras rápidas pendientes (`tests/conftest.py` guard + runbook en `docs/architecture.md`), cerrar formalmente Fase 4 (`specs/004-mlops-mlflow-bundle/spec.md` → `Estado: implementada`, Bloque 5 `[x]`) y commitear en `main` local, o pasar directamente a **Fase 5 (`005-api-backend-local`)** redactando `specs/005-api-backend-local/spec.md` y `docs/api_contract.md` sobre `OriginationLoan` y `ChampionBundle`.
