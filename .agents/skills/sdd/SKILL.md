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
- `docs/constitucion.md` tiene precedencia. Cuando una spec implique exploración de datos, ingeniería de variables o decisiones de modelado/calibración, valida primero en `notebooks/eda/` (cerrando el notebook exploratorio con una celda breve de hallazgos y veredicto para promover a `src/`); el notebook de entrega `notebooks/entrega_ecl.ipynb` mantiene su regla de celda final única de métricas.
- Antes de pasar de `notebooks/eda/` a `src/` o `config/config.yaml`, aplica la skill `ml-decisions` si hay decisiones metodológicas abiertas.
- Al cambiar de fase o cerrar una spec, actualiza `HANDOFF.md` usando la skill `handoff` (o sugiérelo al usuario en fases de solo lectura). Para consultar el estado actual, lee `HANDOFF.md` y la spec activa.

## Fase solicitada (lee únicamente el archivo correspondiente)
- `spec` → [references/spec.md](references/spec.md)
- `plan` → [references/plan.md](references/plan.md)
- `implement` → [references/implement.md](references/implement.md)
- `validate` → [references/validate.md](references/validate.md)
