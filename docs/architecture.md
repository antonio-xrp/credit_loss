# Arquitectura — credit_loss

## Visión General

`credit_loss` es un sistema local de riesgo de crédito en Python para estimar la pérdida esperada (**ECL = PD × LGD × EAD**) sobre la cartera de préstamos individuales de Lending Club (>2M filas), optimizando precisión bajo **restricciones regulatorias conservadoras**, con trazabilidad MLOps local (MLflow + bundle autocontenido) y exposición mediante **API backend FastAPI**.

```mermaid
flowchart LR
    subgraph Data["1. Datos y Cortafuegos (Polars)"]
        RAW["data/raw (X.csv, target.csv)"] --> ING["Ingesta + Parquet + OriginationSchema"]
        ING --> SPLIT["Split determinístico (SEED, tipo, muestra)"]
    end

    subgraph Core["2. ECLSystem Compuesto (solo Train)"]
        SPLIT --> FEAT["Features de originación (sin grade)"]
        SPLIT --> TGT["Targets desde desempeño (EAD, LGD, ECL reales)"]
        FEAT --> COMP["Componentes intercambiables: PD, LGD, EAD (OOF)"]
        TGT --> COMP
        COMP --> CAL["Política conservadora ajustada en OOF"]
    end

    subgraph MLOps["3. Evaluación, Stress-Test y MLOps Local"]
        CAL --> EVAL["Evaluación Test + Stress-Test multi-seed/split"]
        EVAL --> GATE{"Puerta Regulatoria (PASS / DISQUALIFIED)"}
        GATE -- "PASS (Pareto: Capital vs Accuracy)" --> MLF["MLflow local (SQLite) + Bundle models/champion/"]
        GATE -- "FAIL" --> REJ["MLflow Run (descartado)"]
    end

    subgraph Delivery["4. Entrega y API Backend Local"]
        COMP --> NB["notebooks/entrega_ecl.ipynb (orquestador fino)"]
        MLF --> INF["api/predictor.py (sin dependencia MLflow)"]
        INF --> API["FastAPI local (/health, /model/info, /predict, /predict/batch)"]
    end
```

## Decisiones Arquitectónicas Clave

1. **Sistema compuesto `ECLSystem` (4 piezas desacopladas):**
   `PD` (clasificación calibrada sobre toda la cartera `train`), `LGD` (condicional a default, bimodal en `[0, 1]`), `EAD`/`CCF` (condicional a default, acotado por principal) y `ConservativePolicy` (calibración de margen ajustada exclusivamente sobre predicciones OOF de `train`). Cada componente puede evolucionar o reemplazarse sin romper los demás.
2. **Cortafuegos anti-leakage por contrato único:**
   `data/schema.py` define dos conjuntos disjuntos: *originación* (excluyendo `grade`) y *desempeño*. El contrato Pydantic `OriginationLoan` (`extra="forbid"`) se reutiliza en ingesta, modelado y API; las columnas de desempeño solo existen en la reconstrucción de `EAD_real`, `LGD_real` y `ECL_real` durante entrenamiento/evaluación, verificado con `tests/test_no_leakage.py`.
3. **Motor tabular pragmático (>2M filas):**
   - **Polars** para conversión única *lazy* `CSV -> Parquet` con *downcasting* (`float32`/`int32`/categorías), EDA, limpieza y agregaciones pesadas en local.
   - **PyArrow** únicamente como capa puente en memoria (`Polars -> Pandas` e interoperabilidad Parquet).
   - **Pandas / NumPy** en la frontera de librerías ML (`scikit-learn`, `LightGBM`, etc.) y gráficas sobre datos ya agregados o muestreados.
4. **Frontera Pareto y stress-test multi-seed/split:**
   Como el reto evalúa dos métricas ganadoras (**menor `ECL_total`** y **mejor `MAE/MAPE` de `ECL_j`**) bajo dos restricciones de descarte automático (`ECL_est_total > ECL_real_total` y tasa de subestimación `ECL_j_est < ECL_j_real <= 10%`), `evaluation/` separa la **Puerta Regulatoria** de la selección de política (`capital_optimal` vs `accuracy_optimal`) y ejecuta stress-tests sobre múltiples semillas, tipos de split (estratificado, aleatorio, temporal) y tamaños muestrales antes de aprobar un calibrador.
5. **Núcleo reutilizable vs entrega fina:**
   Toda la lógica vive en `src/credit_loss/`. `notebooks/entrega_ecl.ipynb` es un orquestador fino controlado por una sola `SEED` (y parámetros de split/muestra) al inicio y una única celda final de métricas.

## Estructura del Repositorio (5 paquetes cohesivos)

```text
credti_loss/
├── GEMINI.md                     # Reglas de negocio, anti-leakage y criterio del repo
├── HANDOFF.md                    # Estado vivo entre sesiones (skill handoff)
├── pyproject.toml                # Paquete `credit-loss`, dependencias, Ruff y Pytest (uv)
├── .agents/skills/handoff/       # Skill bajo demanda para traspaso entre fases/specs
├── config/config.yaml            # Parámetros centrales (rutas, SEED, split, políticas)
├── docs/
│   ├── constitucion.md           # Principios innegociables del proyecto (v1.0)
│   ├── architecture.md           # Este documento
│   └── api_contract.md           # [Spec 005] Contrato HTTP exacto (tras auditar X.csv)
├── specs/                        # Especificaciones y planes por fase (SDD)
├── data/
│   ├── raw/                      # X.csv y target.csv inmutables (gitignored)
│   └── interim/                  # Parquet tipado generado con Polars (gitignored)
├── models/
│   └── champion/                 # Bundle autocontenido de inferencia (gitignored)
├── src/credit_loss/
│   ├── config.py                 # Carga tipada Pydantic de config/config.yaml
│   ├── cli.py                    # Entrypoint `credit-loss` (prepare, train, evaluate, serve)
│   ├── data/                     # Ingesta Polars->Parquet, OriginationSchema, targets reales y splits
│   ├── modeling/                 # Features (fit en train), PD, LGD, EAD, calibrador OOF y ECLSystem
│   ├── evaluation/               # Métricas ECL, puerta regulatoria, stress-test multi-seed y gráficas
│   ├── registry/                 # Tracking MLflow local (SQLite), gate Pareto y bundle champion
│   └── api/                      # Predictor tipado (clipping + unseen categories) y FastAPI
├── notebooks/
│   ├── eda/                      # Exploración y auditoría visual con Polars + gráficas
│   └── entrega_ecl.ipynb         # Orquestador reproducible de competición (1 SEED, 1 celda final)
└── tests/                        # Anti-leakage, determinismo, calibración, bundle y API
```

## Diseño de MLOps Local (MLflow + Bundle)

- **Tracking (MLflow sobre SQLite local):** `mlflow.db` registra por corrida: `SEED`, estrategia de split, tamaño muestral, hash SHA-256 de los datos brutos, commit de Git, métricas por componente (`PD AUC/Brier`, `LGD MAE`, `EAD MAE`), métricas de competición (`ECL_total`, `ECL_real`, `MAE`, `MAPE`, `% subestimación`), resultado del stress-test y estado de puerta (`PASS` / `DISQUALIFIED`).
- **Puerta regulatoria y perfiles:** ningún modelo `DISQUALIFIED` puede promocionarse. Los modelos `PASS` se comparan en ambas métricas objetivo (`capital_optimal` vs `accuracy_optimal`), eligiendo explícitamente qué perfil se promueve al alias `@champion`.
- **Bundle autocontenido (`models/champion/`):** exporta preprocesadores ajustados en `train`, modelos `PD/LGD/EAD`, calibrador conservador, `feature_schema.json` y `manifest.json` (versión, `SEED`, métricas y límites financieros). En inferencia no se requiere servidor MLflow activo ni acceso a `data/`.
- **Calidad local automatizada:** `uv run ruff check .` y `uv run pytest` (invariantes anti-leakage, reproducibilidad por `SEED`, paridad train/serve y tests de API).
- **Runbook de release reproducible (limpio):**
  1. `git commit` del código y `config/config.yaml` (garantiza `git_dirty: false` en linaje).
  2. `uv run credit-loss train --run-name <release>` (entrena en `train`, evalúa OOF/TEST y registra en `sqlite:///mlflow.db`).
  3. `uv run credit-loss stress-test --attach-run-id <run_id>` (adjunta matriz multi-seed/split al candidato).
  4. `uv run credit-loss promote --run-id <run_id>` (promueve `@champion` y exporta atómicamente `models/champion/`).
  5. `uv run credit-loss verify-bundle` y `uv run credit-loss serve` (verifica SHA-256/paridad y levanta la API local).

## Diseño de la API Backend Local

- **Ejecución local:** FastAPI + Pydantic v2 lanzado vía `uv run credit-loss serve` (`uvicorn`), cargando exclusivamente `models/champion/`.
- **Seguridad de inferencia financiera:**
  - Validación de entrada mediante `OriginationLoan` (`extra="forbid"` rechaza columnas de desempeño o `grade` con `422`).
  - Manejo explícito de categorías no vistas en `train` y *clipping* de dominio (`PD ∈ [0, 1]`, `LGD ∈ [0, 1]`, `0 <= EAD <= funded_amnt`).
- **Endpoints mínimos:**
  - `GET /health`: liveness y estado del bundle cargado.
  - `GET /model/info`: metadatos del `manifest.json` (versión, perfil, métricas y esquema).
  - `POST /predict`: estima `pd`, `lgd`, `ead`, `ecl_raw` y `ecl_conservative` para un préstamo individual.
  - `POST /predict/batch`: estima una cartera completa devolviendo detalle por préstamo y `portfolio_ecl_total`.

## Roadmap por Fases (SDD)

| Fase | Spec | Objetivo | Entregables clave |
| :--- | :--- | :--- | :--- |
| **Fase 0** | Setup base | Paquete y estándares mínimos | Renombrado a `credit_loss`, `docs/architecture.md`, `config/config.yaml`, dependencias base (`uv`), `ruff` y `pytest`. |
| **Fase 1** | `001-datos-esquema-targets` | Datos, EDA y pérdida real | Ingesta Polars→Parquet, auditoría de columnas (`OriginationSchema`), reconstrucción de `EAD/LGD/ECL` reales, splits por `SEED` y `tests/test_no_leakage.py`. |
| **Fase 2** | `002-ecl-system-baseline` | Pipeline `ECLSystem` reproducible | Features (fit en train), modelos `PD` (sin `grade`), `LGD` y `EAD` con OOF interno, evaluación base y primera versión de `notebooks/entrega_ecl.ipynb`. |
| **Fase 3** | `003-calibracion-stress-test` | Cumplimiento regulatorio robusto | Calibración conservadora OOF (`capital_optimal` / `accuracy_optimal`), stress-test multi-seed/multi-split y diagnóstico visual de calibración y residuos. |
| **Fase 4** | `004-mlops-mlflow-bundle` | Trazabilidad y empaquetado | MLflow local (SQLite), puerta regulatoria automática, promoción `@champion` y generación verificada de `models/champion/`. |
| **Fase 5** | `005-api-backend-local` | Servicio backend local | `docs/api_contract.md` (con esquema verificado), `api/predictor.py`, FastAPI (`/health`, `/model/info`, `/predict`, `/predict/batch`) y `tests/test_api.py`. |
