---
name: sdd
description: Flujo SDD lean (spec, plan, implement, validate); úsala al definir, planificar, implementar o auditar specs en specs/.
---

# Spec-Driven Development (SDD)

Uso: `<spec|plan|implement|validate> [NNN-nombre] [bloque/contexto]`.
Flujo: `spec → plan → implement → validate`.

## Reglas transversales
- No avances de fase sin aprobación explícita del usuario.
- `specs/NNN-nombre/spec.md` manda; si cambia un requisito, edita `spec.md` primero y muestra el `git diff`. Si falta una decisión no inferible de `specs/`, pregunta brevemente.
- `docs/constitucion.md` tiene precedencia. Cuando una spec implique exploración de datos, ingeniería de variables o decisiones de modelado/calibración, valida primero en `notebooks/eda/`. En todo notebook, redacta encima de cada bloque de código una celda Markdown concisa en estilo *storytelling* (pregunta/propósito → hallazgo con cifras reales tras ejecutar → decisión que conecta con el siguiente bloque), además de cerrar los EDA con hallazgos y veredicto y mantener la celda final única de métricas en `notebooks/entrega_ecl.ipynb`.
- Antes de pasar de `notebooks/eda/` a `src/` o `config/config.yaml`, aplica la skill `ml-decisions` si hay decisiones metodológicas abiertas.
- Antes de marcar una `spec.md` como `implementada` o cerrar fase en `HANDOFF.md`, ejecuta la auditoría de solo lectura `validate` (`references/validate.md`), presenta directamente en la respuesta de terminal el resumen completo (archivos, tablas reales de métricas/escenarios, matriz `RF → tests → estado` y cómo inspeccionar figuras, notebooks o UI local si aplica, incluso si también se genera un artefacto `walkthrough.md`) y espera aprobación explícita del usuario.
- Al cambiar de fase o cerrar una spec, actualiza `HANDOFF.md` usando la skill `handoff` (o sugiérelo al usuario en fases de solo lectura). Para consultar el estado actual, lee `HANDOFF.md` y la spec activa.

## Fase solicitada (lee únicamente el archivo correspondiente)
- `spec` → [references/spec.md](references/spec.md)
- `plan` → [references/plan.md](references/plan.md)
- `implement` → [references/implement.md](references/implement.md)
- `validate` → [references/validate.md](references/validate.md)
