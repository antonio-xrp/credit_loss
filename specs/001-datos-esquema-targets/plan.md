# Plan 001 — Datos, Esquema Anti-Leakage y Targets Reales

- **Spec:** [spec.md](spec.md) (`aprobada`)
- **Principios:** `docs/constitucion.md` (`v1.0`)

## Archivos a crear / modificar

- **Dependencias y configuración de paquete:**
  - `pyproject.toml`: añadir `polars>=1.20`, `pyarrow>=18.0`, `scikit-learn>=1.6` (runtime) y `matplotlib>=3.10`, `ipykernel>=6.29` (`dev`); apuntar `credit-loss` a `credit_loss.cli:main`.
- **Lógica pura determinística (sin E/S ni globales mutables):**
  - `src/credit_loss/data/schema.py`: partición exacta de 45 columnas (`ORIGINATION_COLUMNS`, `PERFORMANCE_COLUMNS`, `FORBIDDEN_COLUMNS`), guardias `validate_raw_columns`/`assert_no_leakage_columns` y contrato `OriginationLoan` (`extra="forbid"`).
  - `src/credit_loss/data/targets.py`: `compute_real_targets` (Opción A en Polars) y verificación de invariantes contables.
  - `src/credit_loss/data/splits.py`: `build_split` determinístico por `SEED` para `stratified`, `random` y `temporal` con `sample_size` opcional.
- **Borde de E/S y CLI:**
  - `src/credit_loss/data/ingest.py`: lectura *lazy* CSV→Parquet con *downcasting*, SHA-256 por chunks, separación física en `origination.parquet` y `targets.parquet`, y escritura de `dataset_manifest.json`.
  - `src/credit_loss/data/__init__.py`, `src/credit_loss/cli.py`, `src/credit_loss/__init__.py`: entrypoint `credit-loss prepare`.
- **Exploración y pruebas:**
  - `notebooks/eda/01_auditoria_datos.ipynb`: auditoría de calidad, nulos por año y distribuciones `EAD`/`LGD` en `train` (figuras en `notebooks/eda/figures/`).
  - `tests/test_no_leakage.py` y `tests/test_data_pipeline.py`.

## Interfaz externa y decisiones clave

- **CLI:** `uv run credit-loss` (estado actual) y `uv run credit-loss prepare [--config PATH] [--force]` (genera artefactos `data/interim/` y reporta totales, hashes y conteos de split).
- **Separación física anti-leakage:** guardar `origination.parquet` y `targets.parquet` por separado (unibles por `row_id`) en vez de un único Parquet combinado elimina la posibilidad de filtrar columnas de desempeño por descuido al entrenar `PD`.
- **Precisión numérica:** `Float32` para variables continuas de originación (ahorro de RAM/disco) y `Float64` en montos monetarios y targets reales (evita deriva acumulada al sumar >$3B).
- **Splits con `scikit-learn`:** implementados sobre `sklearn.model_selection.train_test_split` y arrays NumPy `uint32` para paridad exacta con `GEMINI.md`, velocidad y bajo consumo de RAM sobre 2.14M de filas.

## Bloques de ejecución

- [x] **Bloque 1 — Datos, dependencias y SDD:** trasladar `X.csv` y `target.csv` a `data/raw/` con SHA-256 verificado, limpiar origen en `Downloads`, actualizar `pyproject.toml`, `uv sync` y crear `specs/001-datos-esquema-targets/`. *(RF-3)*
  - **Hecho cuando:** `data/raw/{X.csv,target.csv}` verificados, `uv sync` ok y `spec.md`/`plan.md` creados.
- [x] **Bloque 2 — Esquema anti-leakage y targets reales:** implementar `schema.py` y `targets.py`. *(RF-1, RF-2, RF-4)*
  - **Hecho cuando:** contrato `OriginationLoan`, guardias y `compute_real_targets` listos y limpios en `ruff`.
- [x] **Bloque 3 — Ingesta Parquet, splits y CLI:** implementar `ingest.py`, `splits.py`, `data/__init__.py`, `cli.py` y actualizar `__init__.py`. *(RF-3, RF-5)*
  - **Hecho cuando:** `uv run credit-loss prepare` genera los Parquet y manifiesto sobre los 2.14M de filas verificando `$2,779,465,135.01` de `ECL_real`.
- [x] **Bloque 4 — Tests y auditoría EDA:** escribir `tests/test_no_leakage.py` y `tests/test_data_pipeline.py`, ejecutar `notebooks/eda/01_auditoria_datos.ipynb` e inspeccionar visualmente todas las gráficas. *(RF-1..RF-6)*
  - **Hecho cuando:** `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .` pasan al 100% y las figuras EDA están verificadas visualmente.
