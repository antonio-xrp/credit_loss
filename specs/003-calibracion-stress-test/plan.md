# Plan 003 — Calibración Conservadora OOF y Stress-Test Multi-Seed/Multi-Split

- **Spec:** [spec.md](spec.md) (`aprobada`)
- **Principios:** `docs/constitucion.md` (`v1.0`)

## Archivos a crear / modificar

- **Exploración y diagnóstico solo en `train`/OOF:**
  - `notebooks/eda/03_calibracion_y_residuos.ipynb` y figuras `notebooks/eda/figures/0{7,8,9}_*.png`: notebook estilo *storytelling* sobre las predicciones OOF reales de `train` (`1,711,714` filas, `SEED=42`, `stratified`, cero lectura de `test`):
    1. Calibración probabilística de `PD` (curvas de confiabilidad y ECE por decil y por `issue_date_year`) y prueba CV interna sobre OOF de Platt vs Isotónica.
    2. Anatomía de residuos de `CCF`, `LGD` y `ECL_raw` en defaults vs vigentes y concentración de la subestimación (`12.78%`) por decil de `PD`.
    3. Simulación de frontera Pareto con CV interno sobre OOF (midiendo generalización fold-a-fold sin mirar `test`) comparando 3 familias de `ConservativePolicy`: multiplicador global, política selectiva en cola de `PD` y escalado continuo monótono en `PD`, más sensibilidad a cota superior financiera (`<= funded_amnt` vs `<= ead` vs sin cota).
  - **Compuerta obligatoria `ml-decisions` (Punto E):** al cerrar este bloque se pausa para aprobar familia de política, *headroom* OOF, cota superior y activación (o descarte) de calibración previa de `PD`, registrando la elección aquí antes de tocar `src/` o `config/`.
- **Configuración externalizada:**
  - `config/config.yaml` y `src/credit_loss/config.py`: añadir `CalibrationConfig` (estrategia aprobada, *headroom* OOF de subestimación y cobertura mínima, parámetros de `capital_optimal` y `accuracy_optimal`, y flag opcional de calibración de `PD`) y `StressTestConfig` (`seeds`, `strategies`, `include_issue_year_values`, `sample_size`, `full_data_strategies`).
- **Lógica pura determinística (`src/credit_loss/modeling/` y `src/credit_loss/evaluation/`):**
  - `src/credit_loss/modeling/calibration.py`: implementación de la `ConservativePolicy` aprobada en `ml-decisions` (retrocompatible con el protocolo `ConservativePolicy`, soporte opcional de `funded_amnt` si el EDA lo justifica y resguardo seguro en muestras degeneradas) y fábrica `build_policy(modeling, regulatory)`.
  - `src/credit_loss/modeling/ecl_system.py` y `__init__.py`: cablear política calibrada por defecto desde configuración (manteniendo `IdentityPolicy` inyectable para pruebas/diagnóstico) y calibrador previo de `PD` dentro de OOF únicamente si `ml-decisions` lo aprueba.
  - `src/credit_loss/evaluation/stress_test.py` y `__init__.py`: runner determinístico (`run_stress_test`) sobre la matriz `(seed, strategy, include_issue_year, sample_size)` con reporte agregado de `PASS`/`DISQUALIFIED` por split y sección explícita de sobrecosto por censura temporal (`2017`–`2018`).
- **Borde de E/S, entrega y pruebas:**
  - `src/credit_loss/cli.py`: extender `credit-loss train` (`--policy-profile`, `--no-calibration`) y añadir subcomando `credit-loss stress-test` (`--matrix-only`, `--full-only`, `--output-csv`).
  - `notebooks/entrega_ecl.ipynb`: actualizar el orquestador fino al sistema calibrado (`PASS` en `OOF` y `TEST`, comparación con `linear_baseline` calibrado y perfiles `capital_optimal`/`accuracy_optimal`, conservando configuración única inicial y celda final única de métricas).
  - `tests/test_calibration.py`, `tests/test_stress_test.py` y ampliaciones en `tests/test_config.py` y `tests/test_ecl_system.py`.

## Interfaz externa y decisiones clave

- **CLI:**
  - `uv run credit-loss train [--config PATH] [--model-family hist_gbdt|linear_baseline] [--policy-profile capital_optimal|accuracy_optimal] [--no-calibration] [--compare-baseline] [--sample-size N]`
  - `uv run credit-loss stress-test [--config PATH] [--matrix-only | --full-only] [--output-csv PATH]`
- **Sin nuevas dependencias:** todo con `numpy`, `polars` y `scikit-learn` existentes (se descartan librerías externas de optimización o GBDT adicionales).
- **Cero sobreajuste a OOF ni fuga a `test`:** la elección de familia y *headroom* se valida con CV interno sobre los OOF de `train` en el Bloque 1; `test` se evalúa una sola vez por escenario sin reajustar parámetros.
- **Presupuesto de cómputo del *stress-test*:** matriz rápida reproducible en muestra controlada (`sample_size=200_000`, 3–5 semillas × `stratified`/`random`/`temporal` × `include_issue_year` on/off) complementada por validación al 100% (`2,139,643` filas) en `SEED=42` (`stratified` y `temporal`).
- **Decisiones metodológicas (`ml-decisions` Punto E — aprobadas 2026-12-08):**
  - Política híbrida por perfil: `EfficiencyKnapsack` (`PD / delta_cost`, `beta_grid=[1.05..1.50]`) en `capital_optimal` y `SmoothTailRamp` (`delta=0.03`, puro en `PD`, continuo para API) en `accuracy_optimal`.
  - *Headroom* OOF: `target_underestimation_rate=0.092` (`9.2%`), `min_coverage_ratio=1.01`.
  - Cota superior financiera `<= funded_amnt` y **sin** calibrador previo de `PD` (`ECE=0.00283` ya calibrado).

## Bloques de ejecución

- [x] **Bloque 1 — Diagnóstico visual OOF y compuerta `ml-decisions`:** crear y ejecutar `notebooks/eda/03_calibracion_y_residuos.ipynb` sobre `train` (`1,711,714` filas), inspeccionar visualmente `0{7,8,9}_*.png`, presentar opciones `ml-decisions` (Punto E) y registrar la elección en este plan. *(RF-1)*
  - **Hecho cuando:** notebook ejecutado de principio a fin solo sobre `train`/OOF, figuras `07`–`09` inspeccionadas visualmente y decisión metodológica aprobada por el usuario.
- [x] **Bloque 2 — Configuración externalizada y `ConservativePolicy` OOF:** ampliar `config/config.yaml` y `src/credit_loss/config.py`, implementar `src/credit_loss/modeling/calibration.py`, cablear `ECLSystem` y cubrir con `tests/test_config.py`, `tests/test_calibration.py` y `tests/test_ecl_system.py`. *(RF-2, RF-3, RF-6)*
  - **Hecho cuando:** pruebas de ajuste solo-OOF, ambos perfiles (`capital_optimal`/`accuracy_optimal`), resguardo en muestras degeneradas, determinismo y paridad lote/`OriginationLoan` pasan en `uv run pytest -q` y `uv run ruff check .`.
- [x] **Bloque 3 — Runner de *stress-test* y CLI:** implementar `src/credit_loss/evaluation/stress_test.py`, actualizar `src/credit_loss/cli.py` y añadir `tests/test_stress_test.py`. *(RF-4, RF-5, RF-6)*
  - **Hecho cuando:** `uv run pytest -q`, `uv run ruff check .` y una corrida smoke de `uv run credit-loss stress-test` y `uv run credit-loss train --compare-baseline` con muestra pequeña terminan limpias.
- [x] **Bloque 4 — `notebooks/entrega_ecl.ipynb` y verificación en cartera completa (`2.14M`):** actualizar y ejecutar `notebooks/entrega_ecl.ipynb` (`PASS` en `OOF` y `TEST`, comparación contra `linear_baseline` calibrado y ambos perfiles) y correr el *stress-test* completo (matriz muestral + `2.14M` en `SEED=42` `stratified` y `temporal`). *(RF-4, RF-5, RF-7)*
  - **Hecho cuando:** notebook ejecutado con veredicto `PASS` y única celda final de métricas, y reporte del *stress-test* confirmando `PASS` en los tres splits con sobrecosto temporal documentado.
- [x] **Bloque 5 — Validación SDD y cierre de Fase 3:** auditar `RF-1..RF-7` y `docs/constitucion.md`, ejecutar `uv run pytest -q`, `uv run ruff check .` y `uv run ruff format --check .`, pasar `spec.md` a `Estado: implementada` y actualizar `HANDOFF.md`. *(RF-1..RF-7)*
  - **Hecho cuando:** 100% de checks en verde, `spec.md` marcada como `implementada` y `HANDOFF.md` actualizado con métricas verificadas.
