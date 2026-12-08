# Handoff — `credit_loss`

## Objetivo activo
Fase 2 (`002-ecl-system-baseline`) completada y commiteada localmente. Siguiente fase: **Fase 3 (`003-calibracion-stress-test`)** siguiendo el flujo SDD por compuertas (`spec` → aprobación → `plan` → aprobación → `implement` → `validate`).

## Estado verificado (2026-12-07)
- **Datos y split activo (`config/config.yaml`):** `2,139,643` préstamos (`data/interim/`, gitignored), `seed=42`, `strategy=stratified`, `test_size=0.2` (`train=1,711,714`, `test=427,929`), `cv_folds=5`, `include_issue_year=true`, `model_family=hist_gbdt`, `policy_profile=capital_optimal`.
- **Benchmark completo verificado (`notebooks/entrega_ecl.ipynb`, `ECL_real_test=$555,337,850.31`, `IdentityPolicy` sin calibrar):**
  - `linear_baseline` (`TEST`): `PD AUC=0.7267`, `PR-AUC=0.2751`, `Brier=0.1050`, `CCF MAE=0.1539`, `LGD MAE=0.0845`, `ECL_est=$556.78M` (`1.0026x`), `MAE=$2,042.80`, `WAPE=157.41%`, `MAPE(ECL>=$1)=84.87%`, `subestimación=12.81%` → `DISQUALIFIED`.
  - `hist_gbdt` (`TEST`): **`PD AUC=0.7604`**, **`PR-AUC=0.3128`**, **`Brier=0.1017`**, **`CCF MAE=0.1489`**, **`LGD MAE=0.0819`**, `ECL_est=$568.67M` (`1.0240x`), **`MAE=$2,002.49`**, **`WAPE=154.31%`**, **`MAPE(ECL>=$1)=82.99%`**, `subestimación=12.78%` → `DISQUALIFIED` (esperado en Fase 2; motiva Fase 3).
  - Consistencia OOF vs TEST (`hist_gbdt`): `PD AUC 0.7580` vs `0.7604` (cero sobreajuste).
- **Checks y EDA:** `uv run pytest -q` (55 passed, 0 warnings), `uv run ruff check .` (ok), `uv run ruff format --check .` (ok), `notebooks/eda/02_estadistica_y_features.ipynb` ejecutado sobre `train` con figuras `04`–`06` inspeccionadas visualmente.

## Decisiones vigentes
- **Motor sin nuevas dependencias:** `scikit-learn 1.9.1` (`HistGradientBoosting` + baseline `LogisticRegression(solver="lbfgs")` / `Ridge`); sin `lightgbm` todavía.
- **Valores faltantes y `include_issue_year`:** `NaN` nativos + indicadores estructurales en árboles; `SimpleImputer(median)` en `train` + `StandardScaler` en lineales; `include_issue_year: true` por evidencia OOF (`+0.0235` AUC en `stratified` sin degradar corte temporal interno), siempre configurable para stress-test en Fase 3.
- **Política conservadora:** interfaz `ConservativePolicy` lista en `ECLSystem` con `IdentityPolicy` en Fase 2; umbral `mape_min_ecl=$1.00` en `metrics.py` contra ruido IEEE-754 (`~1e-13`).
- **Flujo de trabajo preferido por el usuario:** mantener compuertas SDD separadas (`spec` en borrador → aprobación → `plan` → implementación) y commits atómicos locales tras cada bloque importante (sin `git push` automático).

## Archivos activos (rutas exactas)
- `docs/constitucion.md` y `docs/architecture.md`
- `config/config.yaml` y `src/credit_loss/config.py`
- `src/credit_loss/modeling/{features.py,components.py,ecl_system.py,__init__.py}`
- `src/credit_loss/evaluation/{metrics.py,gate.py,__init__.py}`
- `src/credit_loss/cli.py`
- `specs/002-ecl-system-baseline/{spec.md,plan.md}` y `.agents/skills/ml-decisions/SKILL.md`
- `notebooks/eda/02_estadistica_y_features.ipynb`, `notebooks/eda/figures/0{4,5,6}_*.png` y `notebooks/entrega_ecl.ipynb`
- `tests/{conftest.py,test_config.py,test_no_leakage.py,test_data_pipeline.py,test_features.py,test_ecl_system.py,test_evaluation.py}`

## Próximo paso exacto
1. Iniciar Fase 3 con `sdd spec 003-calibracion-stress-test` redactando `specs/003-calibracion-stress-test/spec.md` (`Estado: borrador`) para calibración conservadora OOF (`capital_optimal` vs `accuracy_optimal`, reduciendo subestimación individual de `12.78%` a `<= 10%` con `ECL_est > ECL_real`), frontera Pareto, stress-test multi-seed/multi-split (`stratified`, `random`, `temporal`, `include_issue_year` on/off) y diagnóstico visual en `notebooks/eda/03_calibracion_y_residuos.ipynb`.
