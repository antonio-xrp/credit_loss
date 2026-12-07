# Handoff — `credit_loss`

## Objetivo activo
Fase 1 (`001-datos-esquema-targets`) completada y commiteada. Siguiente fase: **Fase 2 (`002-ecl-system-baseline`)** siguiendo el flujo SDD (`spec → plan → implement → validate`).

## Estado verificado (2026-12-07)
- **Git:** `main` sincronizada con `origin/main` en `0e7b91b` (working tree limpio antes de actualizar este handoff).
- **Datos preparados (`data/raw/` y `data/interim/`, gitignored):** `2,139,643` préstamos (`X.csv` SHA-256 `516e88bc4cce…`, `target.csv` SHA-256 `f7ad3252f785…`), convertidos a `origination.parquet` (68 MB, `row_id` + 39 cols, 0 leakage) y `targets.parquet` (51 MB).
- **Ground truth Opción A verificado (`dataset_manifest.json`):** `defaults = 279,716 (13.07%)`, `EAD_real = $3,080,474,106.53`, `recoveries_implied = $301,462,814.81`, **`ECL_real = $2,779,465,135.01`**, `LGD_w = 90.23%`.
- **Configuración/split activo (`config/config.yaml`):** `seed=42`, `strategy=stratified`, `test_size=0.2` (`train=1,711,714`, `test=427,929`), `max_underestimation_rate=0.10`, `cv_folds=5`, `policy_profile=capital_optimal`.
- **Checks y EDA:** `uv run pytest -q` (35 passed, 0 warnings), `uv run ruff check .` (ok), `uv run ruff format --check .` (25 files), `uv run credit-loss prepare` (ok) y `notebooks/eda/01_auditoria_datos.ipynb` ejecutado sobre `train` (5.12 s) con 3 figuras inspeccionadas visualmente.

## Decisiones vigentes
- **Fórmula de pérdida real (Opción A):** `EAD = clip(funded - princ_rec, 0, funded)`, `rec = max(0, paym_rec - (princ + int + fees))`, `LGD = clip((EAD - rec) / EAD, 0, 1)` en `y=1` (`EAD > 0`), `ECL = y * LGD * EAD`.
- **Hallazgos EDA 01 (solo `train`) que guían Fase 2:** 9 variables de buró son ~100% nulas hasta 2015; `mths_since_recent_*_delinq` 100% nulas hasta 2011; `mths_since_*` son nulos informativos (no imputar ciegamente con mediana); `emp_title` tiene 419k valores únicos; `emp_length == 'n/a'` (`104k`), `used_credit_share > 100` (`5.6k`) y `dept_paym_income_ratio` admite `-1.0`; maduración 2017–2018 baja default a `2.9%` en 2018; `LGD` bimodal (`1.0` en `38.15%` y `~0.86–0.90`) y `CCF` media `0.690`.
- **Stack instalado (`pyproject.toml`):** `polars 2.2`, `pyarrow 26`, `pydantic 2.14`, `scikit-learn 1.9`, `pyyaml` + `dev` (`pytest`, `ruff`, `matplotlib`, `ipykernel`). Verificar nuevas APIs con Context7 MCP antes de diseñar/implementar; pedir confirmación antes de añadir `lightgbm` u otras dependencias.

## Archivos activos (rutas exactas)
- `docs/constitucion.md` y `docs/architecture.md`
- `config/config.yaml` y `src/credit_loss/config.py`
- `src/credit_loss/data/{schema.py,targets.py,ingest.py,splits.py,__init__.py}`
- `src/credit_loss/cli.py`
- `specs/001-datos-esquema-targets/{spec.md,plan.md}`
- `notebooks/eda/01_auditoria_datos.ipynb` y `notebooks/eda/figures/0{1,2,3}_*.png`
- `tests/{test_config.py,test_no_leakage.py,test_data_pipeline.py}`

## Próximo paso exacto
1. Iniciar Fase 2 con la skill `sdd`: redactar `specs/002-ecl-system-baseline/spec.md` (`Estado: borrador`) cubriendo EDA estadístico/bivariado e imputación en `train` (`notebooks/eda/02_estadistica_y_features.ipynb`), preprocesamiento y features (`fit` solo en `train`), modelos baseline desacoplados `PD` (sin `grade`), `CCF`/`EAD` y `LGD` con CV OOF, métricas/puerta regulatoria en `src/credit_loss/evaluation/` y primera versión de `notebooks/entrega_ecl.ipynb`.
2. Evaluar con el usuario si añadir `lightgbm` (u otro GBDT) además de `scikit-learn` (`HistGradientBoosting` / lineales) antes de editar `pyproject.toml`.
