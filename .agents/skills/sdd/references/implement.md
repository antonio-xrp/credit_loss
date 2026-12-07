# Fase · Implement (`<NNN-nombre> <bloque>`)

Implementa únicamente los bloques solicitados del checklist en `specs/<NNN-nombre>/plan.md`, sin avanzar a bloques no pedidos.

1. Lee `docs/constitucion.md`, `spec.md`, `plan.md` y los módulos implicados; avisa si falta completar una dependencia previa.
2. Implementa el código mínimo previsto junto con pruebas rápidas y determinísticas en `tests/` (con `SEED` fija y fixtures ligeros, sin cargar >2M filas en unit tests) derivadas de `spec.md` y sus casos límite; al corregir un bug, reproduce primero el fallo con un test. En notebooks o cierre documental, verifica directamente su `Hecho cuando:`.
3. Ejecuta y reporta el resultado real de `uv run pytest -q`, `uv run ruff check .` y `uv run ruff format --check .` (usa `-v` o guarda salida en archivo solo para diagnosticar fallos), corrigiendo hasta dejarlo en verde. Si se generan gráficos clave, guárdalos en PNG e inspecciónalos visualmente antes de cerrar.
4. Marca solo lo completado como `[x]` en `plan.md` y reporta archivos tocados, resultados reales, `RF` cubiertos e impacto en datos/modelos.
