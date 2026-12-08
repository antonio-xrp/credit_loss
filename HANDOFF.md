# Handoff — `credit_loss`

## Objetivo activo
Fase 2 (`002-ecl-system-baseline`) completada, documentada y sincronizada en `origin/main`. Siguiente fase: **Fase 3 (`003-calibracion-stress-test`)** siguiendo el flujo SDD por compuertas (`spec` → aprobación → `plan` → aprobación → `implement` → `validate`) y la skill `ml-decisions` antes de fijar decisiones metodológicas en `src/` o `config/`.

## Estado verificado (2026-12-08)
- **Git:** `main` sincronizada con `origin/main` en `4afba4a` (working tree limpio antes de actualizar este handoff).
- **Datos y split activo (`config/config.yaml`):** `2,139,643` préstamos (`data/interim/`, gitignored), `seed=42`, `strategy=stratified`, `test_size=0.2` (`train=1,711,714`, `test=427,929`), `cv_folds=5`, `include_issue_year=true`, `model_family=hist_gbdt`, `policy_profile=capital_optimal`.
- **Benchmark completo verificado (`notebooks/entrega_ecl.ipynb`, `ECL_real_test=$555,337,850.31`, `IdentityPolicy` sin calibrar):**
  - `linear_baseline` (`TEST`): `PD AUC=0.7267`, `PR-AUC=0.2751`, `Brier=0.1050`, `CCF MAE=0.1539`, `LGD MAE=0.0845`, `ECL_est=$556.78M` (`1.0026x`), `MAE=$2,042.80`, `WAPE=157.41%`, `MAPE(ECL>=$1)=84.87%`, `subestimación=12.81%` → `DISQUALIFIED`.
  - `hist_gbdt` (`TEST`): **`PD AUC=0.7604`**, **`PR-AUC=0.3128`**, **`Brier=0.1017`**, **`CCF MAE=0.1489`**, **`LGD MAE=0.0819`**, `ECL_est=$568.67M` (`1.0240x`), **`MAE=$2,002.49`**, **`WAPE=154.31%`**, **`MAPE(ECL>=$1)=82.99%`**, `subestimación=12.78%` → `DISQUALIFIED` (esperado en Fase 2; motiva Fase 3).
  - Consistencia OOF vs TEST (`hist_gbdt`): `PD AUC 0.7580` vs `0.7604` (cero sobreajuste).
- **Checks y notebooks:** `uv run pytest -q` (`55 passed`), `uv run ruff check .` (ok), `uv run ruff format --check .` (`41 files`). `02_estadistica_y_features.ipynb` (figuras `04`–`06` verificadas) y `entrega_ecl.ipynb` ya documentados en estilo *storytelling* por celda (`4afba4a`).

## Decisiones vigentes
- **Motor sin nuevas dependencias:** `scikit-learn` (`HistGradientBoosting` + `LogisticRegression(solver="lbfgs")` / `Ridge`); sin `lightgbm`.
- **Preprocesamiento y evaluación:** `NaN` nativos + 8 banderas binarias en árboles (`SimpleImputer(median)` en `train` + `StandardScaler` en lineales); sin eliminar filas; `include_issue_year: true` (configurable para stress-test temporal en Fase 3); `mape_min_ecl=$1.00` contra ruido IEEE-754 (`~1e-13`).
- **Política conservadora:** interfaz `ConservativePolicy` lista en `ECLSystem` con `IdentityPolicy` en Fase 2.
- **Gobernanza y notebooks:** compuertas SDD separadas (`spec` en borrador → aprobación → `plan`), estilo *storytelling* por celda en todo notebook (`.agents/skills/sdd/SKILL.md`), skill `.agents/skills/ml-decisions/SKILL.md` activa antes de decidir estrategias DS/ML en `src/` o `config/`, y `git commit` local solo bajo petición explícita (nunca `git push` automático).

## Archivos activos (rutas exactas)
- `docs/constitucion.md` y `docs/architecture.md`
- `GEMINI.md`, `.agents/skills/sdd/SKILL.md` y `.agents/skills/ml-decisions/SKILL.md`
- `config/config.yaml` y `src/credit_loss/config.py`
- `src/credit_loss/modeling/{features.py,components.py,ecl_system.py,__init__.py}`
- `src/credit_loss/evaluation/{metrics.py,gate.py,__init__.py}` y `src/credit_loss/cli.py`
- `specs/002-ecl-system-baseline/{spec.md,plan.md}` (`Estado: implementada`)
- `notebooks/eda/02_estadistica_y_features.ipynb`, `notebooks/eda/figures/0{4,5,6}_*.png` y `notebooks/entrega_ecl.ipynb`
- `tests/{conftest.py,test_config.py,test_no_leakage.py,test_data_pipeline.py,test_features.py,test_ecl_system.py,test_evaluation.py}`

## Próximo paso exacto
1. Iniciar la **Fase 3 (`003-calibracion-stress-test`)** redactando `specs/003-calibracion-stress-test/spec.md` (`Estado: borrador`) con la skill `sdd`, cubriendo diagnóstico visual en `notebooks/eda/03_calibracion_y_residuos.ipynb`, compuerta `ml-decisions` para `ConservativePolicy` calibrada en OOF (`capital_optimal` vs `accuracy_optimal`, bajando subestimación de `12.78%` a `<= 10%` con `ECL_est > ECL_real`) y stress-test multi-seed/multi-split (`stratified`, `random`, `temporal`, `include_issue_year` on/off).
