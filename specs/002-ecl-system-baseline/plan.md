# Plan 002 — Sistema ECL Baseline (`PD × LGD × EAD`) y Evaluación

- **Spec:** [spec.md](spec.md) (`aprobada`)
- **Principios:** `docs/constitucion.md` (`v1.0`)

## Archivos a crear / modificar

- **Configuración externalizada:**
  - `config/config.yaml` y `src/credit_loss/config.py`: añadir familia de modelo (`hist_gbdt` / `linear_baseline`), toggle `include_issue_year` e hiperparámetros `linear` y `hist_gbdt` en `ModelingConfig`.
- **Exploración en `train`:**
  - `notebooks/eda/02_estadistica_y_features.ipynb`: análisis bivariado, mecanismos de nulos/anomalías y experimento OOF `include_issue_year=False` vs `True` (`stratified` y `temporal` interno en `train`), con figuras en `notebooks/eda/figures/`.
- **Lógica pura determinística (`src/credit_loss/modeling/` y `src/credit_loss/evaluation/`):**
  - `src/credit_loss/modeling/features.py`: `OriginationFeaturePipeline` (extracción Polars + codificación `tree`/`linear` ajustada solo en `train`, paridad `pl.DataFrame` ↔ `OriginationLoan`).
  - `src/credit_loss/modeling/components.py`: protocolos `PDModel`, `CCFModel`, `LGDModel`, `ConservativePolicy`; implementaciones `Linear*`, `HistGBDT*` e `IdentityPolicy`.
  - `src/credit_loss/modeling/ecl_system.py` y `__init__.py`: `ECLSystem` con CV OOF `StratifiedKFold(SEED)`, refit final en `train` y *clipping* de dominio.
  - `src/credit_loss/evaluation/{metrics.py,gate.py,__init__.py}`: métricas por componente, métricas de competición ECL (`MAE`, `WAPE`, `MAPE_defaults`, cobertura, subestimación) y Puerta Regulatoria.
- **Borde de E/S, entrega y pruebas:**
  - `src/credit_loss/cli.py`: subcomando `credit-loss train` (`--model-family`, `--compare-baseline`, `--sample-size`).
  - `notebooks/entrega_ecl.ipynb`: orquestador fino v1 con una `SEED` inicial y celda final única de métricas.
  - `tests/{test_config.py,test_features.py,test_ecl_system.py,test_evaluation.py}`.

## Interfaz externa y decisiones clave

- **CLI:** `uv run credit-loss train [--config PATH] [--model-family hist_gbdt|linear_baseline] [--compare-baseline] [--sample-size N]`.
- **Sin nuevas dependencias (`scikit-learn 1.9.1`):** `HistGradientBoosting` aporta manejo nativo de `NaN` y categóricas en 8 CPUs; el baseline lineal usa `LogisticRegression(solver="newton-cholesky")` (evitando `penalty`/`n_jobs` deprecados en sklearn 1.8+) + `Ridge`.
- **Memoria acotada (< 2 GiB en 1.71M filas):** matriz `float32` en `OriginationFeaturePipeline` y liberación de modelos por fold tras llenar `oof_predictions`.
- **Política identidad en Fase 2:** `IdentityPolicy` deja el contrato de `ConservativePolicy` listo para la Fase 3 (`003-calibracion-stress-test`) sin mezclar alcance.

## Bloques de ejecución

- [x] **Bloque 1 — SDD y configuración externalizada:** crear `specs/002-ecl-system-baseline/{spec.md,plan.md}`, ampliar `config/config.yaml`, `src/credit_loss/config.py` y `tests/test_config.py`. *(RF-6)*
  - **Hecho cuando:** `uv run pytest tests/test_config.py -q` y `uv run ruff check .` pasan con 0 errores.
- [x] **Bloque 2 — EDA 02 sobre `train`:** crear y ejecutar `notebooks/eda/02_estadistica_y_features.ipynb`, inspeccionar visualmente las figuras `04_..06_*.png` y fijar `include_issue_year` en `config.yaml` según evidencia OOF. *(RF-1, RF-6)*
  - **Hecho cuando:** notebook ejecutado de principio a fin solo sobre `train`, figuras verificadas visualmente y veredicto registrado.
- [ ] **Bloque 3 — Features y `ECLSystem` desacoplado:** implementar `src/credit_loss/modeling/{features.py,components.py,ecl_system.py,__init__.py}` junto con `tests/test_features.py` y `tests/test_ecl_system.py`. *(RF-2, RF-3, RF-4)*
  - **Hecho cuando:** pruebas de anti-leakage, paridad `DataFrame`/`OriginationLoan`, determinismo por `SEED` e invariantes de dominio pasan en `uv run pytest -q` y `ruff`.
- [ ] **Bloque 4 — Evaluación, Puerta Regulatoria y CLI `train`:** implementar `src/credit_loss/evaluation/{metrics.py,gate.py,__init__.py}`, añadir `train` en `src/credit_loss/cli.py` y escribir `tests/test_evaluation.py`. *(RF-5, RF-7)*
  - **Hecho cuando:** tests de métricas y frontera regulatoria en verde y `uv run credit-loss train --sample-size 20000 --compare-baseline` corre limpio.
- [ ] **Bloque 5 — `notebooks/entrega_ecl.ipynb` y validación integral:** crear y ejecutar `notebooks/entrega_ecl.ipynb` sobre los `2.14M` préstamos, ejecutar benchmark completo vía CLI, validar checklist y actualizar `HANDOFF.md`. *(RF-1..RF-7)*
  - **Hecho cuando:** `uv run pytest -q`, `uv run ruff check .` y `uv run ruff format --check .` pasan al 100%, notebook y benchmark completo ejecutados con métricas verificadas.
