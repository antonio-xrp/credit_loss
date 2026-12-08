---
name: ml-decisions
description: >-
  Compuerta de decisiones metodológicas de Data Science y ML (valores faltantes,
  outliers, ingeniería de variables, familia de modelos/hiperparámetros y
  calibración). Úsala antes de implementar o modificar preprocesamiento,
  modelado o calibración en src/ o config/ para presentar opciones fundamentadas
  y esperar elección del usuario.
---

# Decisiones Metodológicas de Data Science (`ml-decisions`)

Salvo que el usuario ya haya indicado explícitamente su elección, antes de promover decisiones de EDA a `src/` o `config/config.yaml` pausa en el punto correspondiente y presenta opciones claras para que el usuario decida.

## Puntos de decisión

- **A — Valores faltantes:** mecanismo (MCAR/MAR/MNAR), imputadores (`fit` en `train`), `NaN` nativos e indicadores `is_null`.
- **B — Outliers y anomalías:** *clipping* de dominio, winsorización, transformaciones (`log1p`) y centinelas (sin eliminar filas).
- **C — Features y codificación:** variables derivadas, categóricas de alta cardinalidad, variables temporales y selección.
- **D — Modelos e hiperparámetros:** familia de modelos, función de pérdida, regularización, validación y *tuning*.
- **E — Calibración y política de decisión:** umbrales, multiplicadores conservadores, trade-off Pareto y métricas objetivo.

## Formato de consulta (conciso)

Agrupa compuertas afines del mismo paso en una sola consulta (p. ej., A+B tras el EDA) para mantener el ritmo ágil sin perder control:

1. **Evidencia en `train`:** conteos/métricas observadas y ruta a la figura PNG inspeccionada visualmente (si aplica). Nunca mirar `test`.
2. **2–3 opciones concretas** en tabla corta: *Opción* | *Qué hace* | *Pros* | *Contras / riesgo*.
3. **Recomendación fundamentada** (1–2 frases explicando el porqué según los datos y el objetivo de negocio).
4. **Pausa explícita:** espera la elección del usuario antes de escribir código en `src/` o cambiar `config/config.yaml`.

## Trazabilidad

Registra las decisiones aprobadas por el usuario en `specs/<NNN>/plan.md` y, al cerrar fase, en `HANDOFF.md` para no re-preguntarlas en la siguiente sesión.
