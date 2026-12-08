# Spec 003 — Calibración Conservadora OOF y Stress-Test Multi-Seed/Multi-Split

- **Estado:** implementada
- **Fase:** Fase 3 (`003-calibracion-stress-test`)
- **Principios rectores:** [constitucion.md](../../docs/constitucion.md) (Principios 1, 2, 3, 4, 5, 7, 8, 9 y 10)

## Contexto y objetivo

En la Fase 2, el sistema base sobre los `2,139,643` préstamos cumplió cobertura agregada (`1.0240x`), pero quedó descartado (`DISQUALIFIED`) por subestimar la pérdida individual en `12.78%` de la cartera (límite regulatorio `<= 10.00%`). El objetivo de la Fase 3 es incorporar una política conservadora ajustada exclusivamente sobre predicciones fuera de muestra internas de entrenamiento (OOF) que garantice el cumplimiento simultáneo de las dos restricciones regulatorias, exponga la frontera Pareto entre los perfiles `capital_optimal` y `accuracy_optimal`, y demuestre robustez mediante un *stress-test* multi-seed y multi-split antes de promover cualquier solución.

## Requisitos verificables (EARS)

- **RF-1 (Diagnóstico visual de calibración y residuos solo en entrenamiento/OOF):** EL SISTEMA DEBE documentar en un cuaderno exploratorio exclusivo sobre predicciones OOF de entrenamiento (estilo *storytelling* por bloque y gráficas inspeccionadas visualmente) la calibración probabilística de `PD` por decil y cohorte anual, la distribución de residuos de `CCF`, `LGD` y `ECL` entre préstamos en default y vigentes, la concentración de la subestimación individual y la simulación comparativa de frontera Pareto de familias candidatas de política conservadora; la incorporación de calibración probabilística previa de `PD` quedará condicionada a evidenciar mejora verificable en OOF durante la compuerta de decisiones metodológicas.
- **RF-2 (Ajuste de política conservadora sin fuga y paridad de inferencia):** CUANDO se entrene el sistema, EL SISTEMA DEBE ajustar los parámetros de la política conservadora únicamente con predicciones OOF y pérdidas reales de entrenamiento (sin consultar nunca `test`), aplicar exactamente la misma transformación sobre lotes tabulares y registros individuales de originación, y preservar invariantes financieros (`ECL_conservador >= 0`, finitud y reproducibilidad determinística por semilla).
- **RF-3 (Perfiles de negocio y margen de seguridad OOF):** CUANDO se seleccione desde configuración el perfil `capital_optimal` (minimizar `ECL_estimado_total`) o `accuracy_optimal` (minimizar error individual `MAE`/`MAPE`), EL SISTEMA DEBE calibrar la política sobre OOF apuntando a un margen de seguridad (*headroom*) configurable por debajo del `10%` de subestimación y por encima de cobertura `1.0x`, de modo que el cumplimiento regulatorio resista la variabilidad muestral al pasar a `test`.
- **RF-4 (Cumplimiento regulatorio y referencia contra baseline calibrado):** CUANDO se evalúe el sistema calibrado en la semilla y partición principales sobre la cartera completa (`2,139,643` préstamos), EL SISTEMA DEBE obtener veredicto `PASS` en la puerta regulatoria (`ECL_estimado_total > ECL_real_total` y tasa de subestimación `<= 10.00%`) tanto en OOF como en `test`, y compararse en igualdad de condiciones frente al baseline lineal calibrado en las dos métricas objetivo.
- **RF-5 (Stress-test multi-seed y multi-split con auditoría temporal):** CUANDO se ejecute el *stress-test*, EL SISTEMA DEBE evaluar de forma determinística una matriz controlada por configuración de múltiples semillas y particiones (`stratified`, `random` y `temporal`, con y sin año de emisión) sobre muestra representativa, complementada por validación sobre el 100% de la cartera en la semilla principal (`stratified` y `temporal`). SI algún escenario incumple la puerta regulatoria, ENTONCES EL SISTEMA DEBE registrarlo como `DISQUALIFIED` con sus motivos y métricas agregadas, exigiendo `PASS` en los tres tipos de partición y documentando aparte el sobrecosto de cobertura derivado de la censura temporal 2017–2018.
- **RF-6 (Configuración externalizada y orquestación por línea de comandos):** EL SISTEMA DEBE controlar todos los parámetros de calibración (perfil activo, *headroom* OOF, estrategia aprobada) y la matriz de *stress-test* (semillas, particiones, tamaños muestrales y conmutador de año de emisión) desde la configuración validada, sin literales en código fuente, exponiendo la ejecución del entrenamiento calibrado y del *stress-test* desde la interfaz de línea de comandos.
- **RF-7 (Actualización del cuaderno de entrega):** EL SISTEMA DEBE actualizar el cuaderno de entrega para operar con la política conservadora calibrada y el perfil configurado, manteniendo una única configuración inicial gobernable por semilla y cerrando con una única celda final que imprima las métricas objetivo y el veredicto de puerta regulatoria.

## Casos límite no obvios

- **Sobreajuste del margen en OOF:** calibrar exactamente al `10.00%` en OOF provoca descarte en `test` ante variaciones mínimas de muestreo (`+0.05%`); el *headroom* OOF debe acotar este riesgo sin inflar innecesariamente el capital.
- **Censura a la derecha en partición temporal (`2017`–`2018`):** la tasa observada de default cae fuertemente al final de la serie histórica; el sistema debe mantener `PASS` sin reajustar parámetros mirando `test`, separando en el reporte el cumplimiento regulatorio del sobrecosto esperado de sobreprovisión temporal.
- **Préstamos en extremos de riesgo o monto:** registros con `PD` cercana a `0` o `1`, `funded_amnt` atípico o categorías nunca vistas en entrenamiento no deben generar `NaN`, `inf`, pérdidas negativas ni divergencias entre inferencia por lote e individual.
- **Frontera exacta de descarte:** `ECL_estimado_total == ECL_real_total` o tasa de subestimación `10.0001%` deben clasificarse como `DISQUALIFIED`, tanto en evaluación individual como dentro de la matriz de *stress-test*.
- **Inexistencia de política factible en una muestra patológica:** SI en un subconjunto degenerado ninguna configuración satisface el objetivo OOF, ENTONCES EL SISTEMA DEBE aplicar el resguardo conservador más estricto disponible y dejar trazabilidad explícita en el reporte en lugar de fallar silenciosamente.

## Fuera de alcance

- Tracking local en MLflow (SQLite), registro de corridas, promoción `@champion` y empaquetado autocontenido `models/champion/` (Fase 4).
- Contrato HTTP y servicio FastAPI local (Fase 5).
- Adición de nuevas dependencias externas de modelado (`lightgbm` u otras) o modificación de la definición de targets reales de Fase 1.

## Criterios de cierre

1. Cuaderno `notebooks/eda/03_calibracion_y_residuos.ipynb` ejecutado sobre `train`/OOF con figuras inspeccionadas visualmente y decisión metodológica de calibración aprobada mediante la compuerta `ml-decisions`.
2. Política conservadora calibrada implementada y verificada en `OOF` y `test` sobre los `2,139,643` préstamos con veredicto `PASS` en ambos perfiles (`capital_optimal` y `accuracy_optimal`) y comparación frente al baseline lineal calibrado.
3. Reporte reproducible del *stress-test* multi-seed y multi-split (matriz muestral + corrida al 100% en semilla principal `stratified` y `temporal`) verificando cumplimiento regulatorio y documentando el sobrecosto temporal.
4. Cuaderno `notebooks/entrega_ecl.ipynb` ejecutado de principio a fin con veredicto `PASS` y única celda final de métricas.
5. Pruebas automatizadas y linters en verde (`uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`) y `HANDOFF.md` actualizado.
