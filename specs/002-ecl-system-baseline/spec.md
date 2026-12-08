# Spec 002 — Sistema ECL Baseline (`PD × LGD × EAD`) y Evaluación

- **Estado:** implementada
- **Fase:** Fase 2 (`002-ecl-system-baseline`)
- **Principios rectores:** [constitucion.md](../../docs/constitucion.md) (Principios 1, 2, 3, 4, 5, 7, 8, 9 y 10)

## Contexto y objetivo

Construir el primer sistema reproducible de pérdida esperada (`ECL = PD × LGD × EAD`) sobre las variables de originación de Lending Club (`2,139,643` préstamos, sin `grade` ni variables de desempeño), validando primero el diagnóstico estadístico e imputación en `train`, comparando un baseline simple frente a un modelo basado en árboles con validación cruzada OOF y exponiendo métricas de competición y puerta regulatoria tanto por CLI como en el notebook de entrega.

## Requisitos verificables (EARS)

- **RF-1 (EDA estadístico y diagnóstico de faltantes solo en `train`):** EL SISTEMA DEBE documentar en un notebook exploratorio exclusivo sobre `train` las relaciones bivariadas con `y`, `CCF` y `LGD`, el mecanismo de cada grupo de valores faltantes y anomalías, y la comparación OOF del tratamiento de año de emisión (`stratified` vs `temporal`), cerrando con veredicto para modelado.
- **RF-2 (Preprocesamiento e ingeniería sin fuga y paridad train/serve):** CUANDO se ajusten y apliquen transformaciones de features, EL SISTEMA DEBE rechazar columnas de fuga (`grade`, desempeño, `y`), ajustar estadísticas/codificadores exclusivamente en `train`, manejar nulos estructurales, anomalías y categorías no vistas, y producir salidas equivalentes sobre lotes tabulares y registros validados individualmente.
- **RF-3 (Sistema compuesto desacoplado e invariantes de dominio):** EL SISTEMA DEBE estimar por separado `PD` (sobre toda la cartera de `train`), `CCF` (sobre defaults con `EAD_real > 0`, convirtiendo a `EAD = CCF × funded_amnt`) y `LGD` (sobre defaults con `EAD_real > 0`), combinándolos mediante una interfaz de política conservadora (política identidad en esta fase) y garantizando `PD ∈ [0, 1]`, `LGD ∈ [0, 1]` y `0 <= EAD <= funded_amnt`.
- **RF-4 (Validación cruzada OOF determinística y comparación contra baseline):** CUANDO se entrene el sistema con una `SEED` dada, EL SISTEMA DEBE generar predicciones OOF ajustando el preprocesador dentro de cada fold sin fuga, reentrenar los estimadores finales sobre el 100% de `train`, reproducir predicciones idénticas bajo la misma `SEED` y soportar comparación entre un baseline lineal simple y un modelo GBDT sin dependencias externas nuevas.
- **RF-5 (Métricas de evaluación y puerta regulatoria):** EL SISTEMA DEBE calcular métricas por componente (`PD`, `CCF`/`EAD`, `LGD`) y de cartera (`ECL_real_total`, `ECL_estimado_total`, ratio de cobertura, `MAE`, `WAPE`, `MAPE` en pérdidas positivas y tasa de subestimación individual), clasificando como `DISQUALIFIED` cualquier resultado que incumpla `ECL_estimado_total > ECL_real_total` o `tasa_subestimación <= 10%`.
- **RF-6 (Configuración externalizada de modelado):** EL SISTEMA DEBE gobernar la familia de modelo, el uso opcional del año de emisión (`include_issue_year`) y los hiperparámetros desde la configuración validada, sin parámetros de modelado fijos en código fuente.
- **RF-7 (Orquestación CLI y entrega reproducible):** EL SISTEMA DEBE exponer entrenamiento y evaluación por línea de comandos y ofrecer una primera versión del notebook de entrega controlado por una configuración única inicial y cerrado con una única celda final de métricas objetivo.

## Casos límite no obvios

- Préstamos con `ECL_j_real == 0` (`86.93%` de la cartera) o residuos IEEE-754 `< $1`: el cálculo de métricas no debe producir `NaN`, `inf` ni explosiones por división cercana a cero; se reportan `MAE` global, `WAPE` global y `MAPE` restringido a pérdidas reales `>= $1`.
- Valores ausentes y anomalías en inferencia/test: `emp_length == 'n/a'`, `dept_paym_income_ratio < 0`, `used_credit_share > 100`, `emp_title` o categorías nunca vistas en `train` y `NaN` en columnas sin nulos previos en `train` deben procesarse sin fallo ni eliminación de filas.
- Préstamos default con `EAD_real == 0`: se excluyen del ajuste condicional de `CCF` y `LGD` para evitar divisiones por cero, conservando su participación en `PD` y evaluación de cartera.
- Frontera exacta de la puerta regulatoria: `ECL_estimado_total == ECL_real_total` se marca `DISQUALIFIED` (cobertura estricta `>`), mientras que `tasa_subestimación == 0.10` cumple (`<= 0.10`) y `> 0.10` se marca `DISQUALIFIED`.

## Fuera de alcance

- Calibración conservadora OOF (`capital_optimal` / `accuracy_optimal`), frontera Pareto y *stress-tests* multi-seed/multi-split (Fase 3).
- Adición de `lightgbm` u otras dependencias externas en `pyproject.toml`.
- Tracking en MLflow, promoción `@champion`, bundle `models/champion/` y API FastAPI (Fases 4 y 5).

## Criterios de cierre

1. Notebook exploratorio `notebooks/eda/02_estadistica_y_features.ipynb` ejecutado sobre `train` con gráficas inspeccionadas visualmente y veredicto documentado.
2. Benchmark ejecutado sobre los `2,139,643` préstamos reales comparando baseline lineal vs `HistGradientBoosting` en OOF y `test`, con verificación de métricas y puerta regulatoria.
3. Notebook de entrega `notebooks/entrega_ecl.ipynb` ejecutado de principio a fin con una única celda final de métricas.
4. Pruebas automatizadas y linters en verde (`uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`).
