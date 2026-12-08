# Spec 004 — MLOps Local (MLflow SQLite), Puerta de Promoción y Bundle `@champion`

- **Estado:** implementada
- **Fase:** Fase 4 (`004-mlops-mlflow-bundle`)
- **Principios rectores:** [constitucion.md](../../docs/constitucion.md) (Principios 1, 2, 3, 4, 5, 6, 7, 8, 9 y 10)

## Contexto y objetivo

Tras validar la calibración conservadora OOF y el *stress-test* `20/20 PASS` en la Fase 3, el sistema necesita trazabilidad reproducible de experimentos, gobernanza automática de promoción y un paquete de inferencia desacoplado de las herramientas de entrenamiento. El objetivo de la Fase 4 es integrar tracking local en MLflow sobre SQLite, bloquear automáticamente la promoción de cualquier corrida `DISQUALIFIED`, comparar candidatos `PASS` en la frontera Pareto (`capital_optimal` vs `accuracy_optimal`), gestionar aliases `@champion` en el Model Registry y exportar de forma atómica y verificada un bundle autocontenido listo para inferencia local sin servidor MLflow ni acceso a datos históricos.

## Requisitos verificables (EARS)

- **RF-1 (Tracking reproducible local con linaje completo):** CUANDO se ejecute un entrenamiento o *stress-test* con tracking activo, EL SISTEMA DEBE registrar la corrida en el almacén MLflow SQLite local sin requerir servidor HTTP, guardando configuración, `SEED`, estrategia de split, tamaño muestral, hashes SHA-256 de los datos brutos y configuración, estado del commit de Git, métricas por componente (`PD`, `CCF`, `EAD`, `LGD`) y de cartera (`ECL` en OOF y `test`), parámetros calibrados y artefactos de diagnóstico.
- **RF-2 (Preservación y bloqueo automático de corridas `DISQUALIFIED`):** SI una corrida incumple la puerta regulatoria en OOF o en `test` (`ECL_estimado_total <= ECL_real_total` o subestimación individual `> 10%`), ENTONCES EL SISTEMA DEBE conservar todas sus métricas y motivos de descarte en MLflow marcada como `DISQUALIFIED` y no promovible, bloqueando automáticamente su registro como versión promovible, la asignación de alias `@champion` y la exportación al bundle.
- **RF-3 (Comparación Pareto y promoción controlada por perfil):** CUANDO existan corridas `PASS` registradas, EL SISTEMA DEBE permitir listarlas y compararlas en la frontera Pareto (`capital_optimal` minimizando `ECL_estimado_total` vs `accuracy_optimal` minimizando error individual `MAE`/`MAPE`) y promover un candidato `PASS` explícito o el mejor de un perfil en el Model Registry, actualizando el alias específico del perfil (`@champion_capital_optimal` o `@champion_accuracy_optimal`) y el alias activo `@champion`.
- **RF-4 (Exportación atómica del bundle autocontenido sin dependencia de MLflow):** CUANDO se promueva un candidato `PASS`, EL SISTEMA DEBE exportar a un directorio autocontenido el preprocesador ajustado en entrenamiento, los modelos `PD`/`CCF`/`LGD`, la política conservadora, el esquema de variables de originación y un manifiesto validado con versión, linaje, métricas, límites financieros y checksums SHA-256; la exportación DEBE escribirse en staging temporal y reemplazar el bundle destino solo tras superar la verificación automática, garantizando que la carga e inferencia no importen MLflow ni accedan a los datos de entrenamiento.
- **RF-5 (Verificación de integridad y paridad train/serve del bundle):** CUANDO se cargue o verifique el bundle exportado, EL SISTEMA DEBE validar el manifiesto, verificar los checksums SHA-256 de cada artefacto, comprobar paridad numérica exacta entre inferencia por lote y por registro individual de originación (incluyendo categorías no vistas y nulos) y garantizar el cumplimiento de las cotas financieras (`PD ∈ [0, 1]`, `CCF ∈ [0, 1]`, `LGD ∈ [0, 1]`, `0 <= EAD <= funded_amnt`, `ECL >= 0`).
- **RF-6 (Configuración externalizada y orquestación CLI):** EL SISTEMA DEBE gobernar el experimento, nombre de modelo registrado, alias `@champion`, raíz de artefactos y criterio de compuerta desde la configuración validada sin literales en código, exponiendo el tracking integrado en entrenamiento y *stress-test* (con opción de desactivarlo) así como comandos dedicados para comparar/promover candidatos y verificar el bundle.
- **RF-7 (Evidencia verificada sobre la cartera completa):** EL SISTEMA DEBE ejecutar sobre la cartera completa (`2,139,643` préstamos) al menos los candidatos `PASS` de ambos perfiles Pareto y baseline lineal calibrado junto con una corrida `DISQUALIFIED` de control, verificando en SQLite el bloqueo de la corrida descartada, la promoción `@champion` y la verificación limpia del bundle exportado.

## Casos límite no obvios

- **Intento explícito de promover una corrida `DISQUALIFIED`:** invocar promoción pasando el identificador de una corrida descartada (o con métricas editadas/incompletas) DEBE fallar explícitamente sin alterar el alias `@champion` ni el bundle existente.
- **Corrupción o manipulación parcial del bundle:** alterar o eliminar cualquier archivo serializado o de esquema DEBE detectarse por verificación SHA-256 y rechazar la carga.
- **Fallo durante la exportación sobre un bundle existente:** cualquier error en serialización o verificación de paridad DEBE limpiar el directorio temporal y dejar intacto el bundle previo.
- **Ausencia de MLflow en runtime de inferencia:** importar y ejecutar el cargador del bundle y sus predicciones DEBE funcionar sin importar el paquete MLflow ni depender de `mlflow.db` ni de `data/`.
- **Resolución de rutas relativa al proyecto y entornos sin Git o sin manifiesto previo:** ejecutar el CLI desde cualquier subdirectorio debe resolver `sqlite:///mlflow.db` y `mlruns/` consistentemente; en tests sin repositorio Git o sin `dataset_manifest.json`, el linaje debe degradarse explícitamente (`unknown` / `null`) sin fallar.

## Fuera de alcance

- Contrato HTTP, endpoints y servicio FastAPI local (Fase 5).
- Servidor MLflow remoto, almacenamiento en la nube o bases de datos externas distintas de SQLite local.
- Modificaciones a las fórmulas de targets reales, ingeniería de variables o políticas conservadoras aprobadas en Fases 1–3.

## Criterios de cierre

1. Tracking MLflow local (`sqlite:///mlflow.db`), puerta de promoción Pareto (`@champion`) y exportación/verificación del bundle (`models/champion/`) implementados en `src/credit_loss/registry/` y expuestos vía `credit-loss`.
2. Evidencia ejecutada sobre `2,139,643` préstamos en `sqlite:///mlflow.db` con corridas `PASS` (`hist_gbdt` `capital_optimal`, `hist_gbdt` `accuracy_optimal`, `linear_baseline` `capital_optimal`), corrida `DISQUALIFIED` bloqueada, promoción `@champion` activa y `credit-loss verify-bundle` en verde sin importar MLflow.
3. Pruebas automatizadas y linters en verde (`uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`), aprobación explícita del usuario y actualización de `HANDOFF.md`.
