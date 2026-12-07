# Handoff — `credit_loss`

## Objetivo activo
Fase 0 (Setup base) completada. Siguiente fase: **Fase 1 (`001-datos-esquema-targets`)** siguiendo el flujo SDD (`spec → plan → implement → validate`).

## Estado verificado (2026-12-06)
- **Hitos cerrados:** paquete `credit_loss` (`Python 3.13`, `uv`), `docs/constitucion.md` (`v1.0`), `docs/architecture.md`, skills `handoff` y `sdd`, `.gitignore` ampliado para `data/`, `models/` y MLflow.
- **Configuración activa (`config/config.yaml`):** `seed=42`, `split.strategy=stratified`, `test_size=0.2`, `sample_size=null`, `max_underestimation_rate=0.10`, `cv_folds=5`, `policy_profile=capital_optimal`.
- **Checks ejecutados:** `uv run pytest -q` (13 passed en `tests/test_config.py`), `uv run ruff check .` (sin errores), `uv run ruff format --check .` (ok), `uv run credit-loss` (ok).
- **Git:** cambios de cierre de Fase 0 listos en working tree sobre `master` (pendientes de commit).

## Decisiones vigentes
- **Dependencias incrementales (Principio 10):** Fase 0 incluye solo `pydantic`, `pyyaml` + `dev` (`pytest`, `ruff`); `polars` y `pyarrow` se añadirán en Fase 1 previa confirmación.
- **Configuración inmutable y estricta:** `src/credit_loss/config.py` usa Pydantic v2 con `extra="forbid"` y `frozen=True`.
- **Datos brutos pendientes:** `data/raw/X.csv` y `data/raw/target.csv` aún no existen localmente (ruta ignorada en `.gitignore`); verificar su ubicación antes de ejecutar EDA/ingesta.

## Archivos activos (rutas exactas)
- `docs/constitucion.md`
- `docs/architecture.md`
- `config/config.yaml`
- `src/credit_loss/config.py`
- `src/credit_loss/__init__.py`
- `tests/test_config.py`
- `pyproject.toml`
- `.agents/skills/sdd/SKILL.md`

## Próximo paso exacto
1. Confirmar ubicación de `data/raw/X.csv` y `data/raw/target.csv`.
2. Iniciar Fase 1 con la skill `sdd`: redactar `specs/001-datos-esquema-targets/spec.md` (`Estado: borrador`) cubriendo ingesta Polars→Parquet, `OriginationSchema` sin `grade`, targets reales (`EAD/LGD/ECL`), splits por `SEED` y pruebas anti-leakage.
