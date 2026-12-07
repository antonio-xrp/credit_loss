---
name: handoff
description: Genera o actualiza HANDOFF.md con estado, decisiones y rutas activas al cambiar de fase/spec o abrir sesión limpia sin compactar.
---

# Handoff de Sesión (`HANDOFF.md`)

Escribe `HANDOFF.md` en la raíz del proyecto (breve, máx. ~45 líneas) para retomar el trabajo en una sesión nueva sin compactar.

## Pasos

1. Verifica contra fuentes primarias (`git status --short`, specs activas en `specs/*/` si existen, módulos/notebooks, artefactos recientes y el `HANDOFF.md` previo si existe) qué está realmente hecho y qué rutas están activas.
2. Sobrescribe `HANDOFF.md` descartando información vencida con estas secciones:
   - **Objetivo activo:** fase, spec o meta en curso.
   - **Estado verificado (fecha):** hitos cerrados, `SEED`/split activo y métricas confirmadas (`ECL` total vs real, `% incumplimiento ECL_j`, `MAE`/`MAPE`, tests) cuando existan.
   - **Decisiones vigentes:** solo decisiones, supuestos y deudas que condicionan lo siguiente.
   - **Archivos activos (rutas exactas):** archivos clave para la próxima sesión.
   - **Próximo paso exacto:** acción o comando inmediato al retomar.
3. No incluyas secretos, credenciales ni bloques largos de código o logs.
4. Al terminar, indica el mensaje exacto para pegar en la nueva sesión (p. ej. `Lee HANDOFF.md y continúa con el próximo paso.`). Si surge una línea de trabajo independiente a mitad de sesión (p. ej. inspección visual o refactor en paralelo), sugiere bifurcarla en una sesión separada en lugar de mezclarla o compactar.
