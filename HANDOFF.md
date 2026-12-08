# Handoff — `credit_loss`

## Objetivo activo
Fase 3 (`003-calibracion-stress-test`) completada y validada (`20/20` escenarios `PASS`, `66` tests en verde). Siguiente fase: **Fase 4 (`004-mlops-mlflow-bundle`)** siguiendo el flujo SDD (`spec` → aprobación → `plan` → aprobación → `implement` → `validate`) para tracking MLflow local (SQLite), puerta regulatoria automática, promoción `@champion` y exportación del bundle autocontenido `models/champion/`.

## Estado verificado (2026-12-08)
- **Git:** Fase 3 completada y commiteada en `main` local (sin push automático).
- **Datos y split activo (`config/config.yaml`):** `2,139,643` préstamos (`data/interim/`, gitignored), `seed=42`, `strategy=stratified`, `test_size=0.2` (`train=1,711,714`, `test=427,929`), `cv_folds=5`, `include_issue_year=true`, `model_family=hist_gbdt`, `policy_profile=capital_optimal`, `calibration.target_underestimation_rate=0.092`, `cap_to_funded_amnt=true`.
- **Resultados calibrados verificados (`notebooks/entrega_ecl.ipynb`, `ECL_real_test=$555,337,850.31`):**
  - `linear_baseline [capital_optimal | efficiency_knapsack]` (`TEST`): `ECL_est=$989.19M` (`1.7812x`), `subest=9.23%`, `MAE=$2,732.94`, `MAPE(ECL>=$1)=95.17%` → **`PASS`**.
  - `hist_gbdt [capital_optimal | efficiency_knapsack]` (`TEST`): **`ECL_est=$925.19M` (`1.6660x`, `-$64.0M` vs lineal)**, **`subest=9.18%`** (OOF `9.20%`), **`MAE=$2,546.14`**, `WAPE=196.20%`, `MAPE(ECL>=$1)=92.61%`, `PD AUC=0.7604` → **`PASS`**.
  - `hist_gbdt [accuracy_optimal | smooth_tail_ramp]` (`TEST`): `ECL_est=$1,152.49M` (`2.0753x`), **`subest=9.16%`** (OOF `9.20%`), `MAE=$2,727.39`, **`MAE_def=$6,340.86`**, **`MAPE(ECL>=$1)=83.86%`** (continuo y monótono en `PD`) → **`PASS`**.
- **Stress-test multi-seed/multi-split (`uv run credit-loss stress-test`, `hist_gbdt`, `capital_optimal`):** **`20/20 PASS (100%)`** — `stratified` `7/7` (`cov 1.67x–1.80x`, `under_max=9.46%`), `random` `6/6` (`cov 1.67x–1.83x`, `under_max=9.43%`), `temporal` `7/7` (`cov 3.75x–5.79x`, `under_max=2.37%`; sobrecosto censura 2017–2018 `+2.93x`; `include_issue_year=on` baja `cov` temporal de `5.53x` a `4.00x`, `full temporal` `AUC=0.7548`, `cov=3.75x`).
- **Checks y notebooks:** `uv run pytest -q` (`66 passed`), `uv run ruff check .` (ok), `uv run ruff format --check .` (`48 files`). `03_calibracion_y_residuos.ipynb` (figuras `07`–`09` verificadas visualmente) y `entrega_ecl.ipynb` ejecutados en estilo *storytelling*.

## Decisiones vigentes
- **Política conservadora híbrida (`ml-decisions` Punto E, aprobada 2026-12-08):** `EfficiencyKnapsackPolicy` (`PD / costo extra`, `beta_grid=[1.05..1.50]`) en `capital_optimal` y `SmoothTailRampPolicy` (`delta=0.03`, puro en `PD`, sin escalón en API) en `accuracy_optimal`.
- **Headroom, cota y `PD`:** `target_underestimation_rate=0.092`, `min_coverage_ratio=1.01`, `cap_to_funded_amnt=true`, **sin** calibrador previo de `PD` (`HistGBDT` ya calibrado con `ECE=0.00283`).
- **Motor y gobernanza:** `scikit-learn` + `polars` sin nuevas dependencias hasta confirmar `mlflow` en Fase 4 (pedir confirmación antes de editar `pyproject.toml`); `git commit` local solo bajo petición explícita.

## Archivos activos (rutas exactas)
- `docs/constitucion.md` y `docs/architecture.md`
- `config/config.yaml` y `src/credit_loss/config.py`
- `src/credit_loss/modeling/{features.py,components.py,calibration.py,ecl_system.py,__init__.py}`
- `src/credit_loss/evaluation/{metrics.py,gate.py,stress_test.py,__init__.py}` y `src/credit_loss/cli.py`
- `specs/003-calibracion-stress-test/{spec.md,plan.md}` (`Estado: implementada`)
- `notebooks/eda/03_calibracion_y_residuos.ipynb`, `notebooks/eda/figures/0{7,8,9}_*.png` y `notebooks/entrega_ecl.ipynb`
- `tests/{test_config.py,test_no_leakage.py,test_data_pipeline.py,test_features.py,test_calibration.py,test_ecl_system.py,test_evaluation.py,test_stress_test.py}`

## Próximo paso exacto
1. Iniciar **Fase 4 (`004-mlops-mlflow-bundle`)** redactando `specs/004-mlops-mlflow-bundle/spec.md` (`Estado: borrador`) con la skill `sdd`, cubriendo tracking MLflow local (`sqlite:///mlflow.db`), bloqueo automático de `DISQUALIFIED`, promoción `@champion` por perfil Pareto y exportación verificada del bundle autocontenido `models/champion/`.
