# Constitución — credit_loss (v1.0)

Principios innegociables del proyecto. Todo plan, spec, experimento e implementación DEBE cumplirlos.

1. **Integridad de originación (cero *data leakage*)**: el modelo de `PD` y toda entrada de inferencia/API utilizan exclusivamente variables disponibles en originación; quedan prohibidos `grade` de Lending Club y todas las variables de desempeño (pagos, intereses, comisiones, principal pendiente), que se aíslan para reconstruir `EAD_real`, `LGD_real` y `ECL_real`.

2. **Aislamiento estricto de `test`**: limpieza, imputación, ingeniería de variables, entrenamiento y calibración conservadora se ajustan (`fit`) únicamente sobre `train` (y validación/OOF interna de `train`). Prohibido excluir filas manualmente o inspeccionar `test` antes de la evaluación final.

3. **Reproducibilidad por semilla única**: una única `SEED` (junto con tipo de split y tamaño muestral) gobierna el `train_test_split`, la validación interna y todo `random_state`. Cada corrida queda identificada por hash de datos brutos, configuración, `SEED` y commit de Git.

4. **Puerta regulatoria innegociable**: todo modelo o política que incumpla `ECL_estimado_total > ECL_real_total` o que subestime `ECL_j_estimado < ECL_j_real` en más del 10% de la cartera queda descartado automáticamente (`DISQUALIFIED`) y bloqueado para promoción.

5. **Evaluación robusta y frontera Pareto**: ningún modelo se valida solo en `train` ni en una única semilla. Debe evaluarse frente a un baseline simple en las dos métricas objetivo (`ECL_total` y `MAE`/`MAPE` de `ECL_j`) y verificar cumplimiento regulatorio en *stress-tests* multi-seed y multi-split.

6. **Trazabilidad y promoción segura (MLflow local)**: las corridas descartadas conservan sus métricas en MLflow marcadas como `DISQUALIFIED`, sin promocionarse. Solo candidatos `PASS` pueden promoverse a `@champion` y exportarse al bundle `models/champion/`.

7. **Paridad train/serve y seguridad financiera en inferencia**: entrenamiento, notebook de entrega y API ejecutan exactamente las mismas transformaciones sobre `OriginationLoan` (`extra="forbid"`), aplicando *clipping* de dominio (`PD ∈ [0, 1]`, `LGD ∈ [0, 1]`, `0 <= EAD <= funded_amnt`) y manejo explícito de categorías no vistas, sin depender de un servidor MLflow activo en runtime.

8. **Calidad verificable e incremental**: todo invariante crítico (anti-leakage, determinismo por `SEED`, puerta regulatoria, paridad train/serve y contrato HTTP) cuenta con pruebas rápidas y determinísticas en `tests/`. Tras cada bloque implementado se ejecutan `uv run pytest` y `uv run ruff` antes de avanzar.

9. **Configuración externalizada y entrega fiel al reto**: ningún parámetro del sistema (rutas, `SEED`, splits, hiperparámetros, umbrales) se codifica como literal en `src/`; viven en `config/config.yaml` validado con Pydantic. El notebook de entrega (`notebooks/entrega_ecl.ipynb`) es un orquestador fino controlado por la configuración inicial y cierra con una única celda que imprime las métricas objetivo.

10. **Simplicidad proporcional al alcance local**: ejecución local hasta API backend FastAPI (sin frontend ni Kubernetes). Toda nueva dependencia, modelo o herramienta debe justificar qué problema real resuelve que la opción más simple no resuelve.

## Gobernanza

- **Versión:** `v1.0` (constitución inicial de `credit_loss`).
- Esta constitución tiene precedencia sobre cualquier spec, plan o cambio que la contradiga. Si un cambio viola un principio, se corrige el cambio antes de implementarlo.
- Modificar un principio exige evidencia técnica del proyecto y actualización del número de versión.
