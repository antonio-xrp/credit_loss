# Fase · Plan (`<NNN-nombre>`)

Diseño técnico y plan de ejecución en un solo archivo (~50–70 líneas), sin escribir código ni tests todavía.

1. **Compuerta:** `specs/<NNN-nombre>/spec.md` debe estar en estado `aprobada` y sin `[NECESITA ACLARACIÓN]`.
2. Lee `docs/constitucion.md`, `docs/architecture.md`, `spec.md` y los módulos relevantes del repo.
3. Genera `specs/<NNN-nombre>/plan.md` cubriendo:
   - **Archivos a crear/modificar** y separación entre lógica pura determinística (`SEED` y parámetros inyectables, `fit` solo en `train`) y borde de E/S (Polars/Parquet, MLflow, HTTP); incluye notebook exploratorio en `notebooks/eda/` si implica exploración de datos, features o modelado/calibración.
   - **Interfaz externa** (CLI `credit-loss`, contrato API o salida observable) y **decisiones clave** (con alternativa descartada solo donde haya trade-off real).
   - **Bloques de ejecución (`- [ ]`):** divide la implementación en **3–5 bloques cohesivos** (por módulo/capa, no microtareas por función). Cada bloque indica archivos, `RF` cubiertos y un criterio **`Hecho cuando:`** verificable (`uv run pytest -q`, `uv run ruff`). Si supera ~5 bloques grandes, propón dividir la spec.
