Modelo de riesgo de crédito en Python (ejecución local) para estimar la pérdida esperada (`ECL = PD × LGD × EAD`) sobre préstamos individuales de Lending Club (`X.csv`, `target.csv`, >2M filas), con sesgo conservador para provisiones y exposición mediante API backend.

## Reglas de negocio y anti-leakage
- **PD sin fuga de datos**: usa solo variables de originación; excluye `grade` de Lending Club y todas las variables de desempeño (pagos, intereses, comisiones, principal pendiente), que solo se usan para reconstruir LGD, EAD y la pérdida real.
- **Reproducibilidad y split estricto**: una única `SEED` (junto con el tipo de split y tamaño muestral) al inicio controla `train_test_split` y todo `random_state`. Limpieza, ingeniería de variables y ajuste se entrenan solo en train y se aplican después a test, sin excluir filas manualmente ni mirar test antes de evaluar.
- **Restricciones duras de evaluación**: el modelo queda descartado si `ECL_estimado_total <= ECL_real_total` o si `ECL_j_estimado < ECL_j_real` en más del 10% de la cartera. El objetivo es minimizar el ECL total y el MAE/MAPE de `ECL_j` cumpliendo ambas restricciones; el notebook de entrega termina con una única celda que imprime las métricas objetivo.

## Criterio del repo
- Escribe código conciso, legible, mantenible y tipado en español (DRY, cohesivo, sin código muerto, boilerplate ni sobreingeniería; proporcional al problema y alineado al estilo existente); prioriza claridad sobre ingenio y comenta solo el porqué cuando no sea obvio.
- Mantén la lógica reutilizable en módulos de `src/` (preparada para pruebas y la API backend) y deja el notebook como orquestador fino controlado por la configuración inicial.
- Ejecuta comandos Python vía `uv run` y mantén salidas/logs acotados (guarda trazas extensas en archivo en lugar de volcarlas al contexto).
- Al cambiar de fase (p. ej. EDA → modelado → calibración → API), redacta un breve traspaso (objetivo, decisiones verificadas y rutas exactas) en lugar de arrastrar sesiones largas.
- Al concluir cambios en archivos, sugiere un mensaje de commit conciso (Conventional Commits en español) sin ejecutar `git commit` automáticamente.

## Seguridad y verificación
- Pide confirmación antes de cambiar dependencias (`pyproject.toml`), descargar datasets o sobrescribir/borrar `data/` o modelos/artefactos guardados.
- Verifica afirmaciones, métricas y restricciones contra salidas reales de ejecución o archivos primarios; al generar gráficas, inspecciónalas visualmente antes de dar la tarea por cerrada.
