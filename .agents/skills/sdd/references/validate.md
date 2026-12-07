# Fase · Validate (`<NNN-nombre>`)

Auditoría final en modo **solo lectura** (sin modificar archivos ni descargar datasets).

1. Lee `docs/constitucion.md`, `spec.md` y `plan.md`.
2. Ejecuta `uv run pytest -q --tb=short`, `uv run ruff check .` y `uv run ruff format --check .`.
3. Verifica cobertura de `spec.md` (`RF` → tests en `tests/` → `PASA` / `FALLA` / `SIN COBERTURA`) y que todo el checklist de `plan.md` esté en `[x]`.
4. Comprobaciones prácticas aplicables (sin escritura destructiva):
   - **Datos / ML:** cumplimiento de los principios aplicables de `docs/constitucion.md` (integridad de originación, aislamiento de `test`, reproducibilidad por `SEED`, puerta regulatoria ECL y paridad train/serve).
   - **CLI / API:** comandos y códigos de salida en `credit-loss`; endpoints/JSON frente a `docs/api_contract.md` (cuando exista).
   - **Visual (si aplica):** abre e inspecciona directamente los PNG/gráficos generados.
5. Confirma casos límite, criterios de cierre, ausencia de tests vacíos o *scope creep* y configuración externalizada (sin parámetros hardcodeados en `src/`).
6. Emite veredicto **`CUMPLIDA`** (proponiendo pasar a `Estado: implementada` y actualizar `HANDOFF.md` con la skill `handoff`) o **`NO CUMPLIDA`** detallando faltantes.
