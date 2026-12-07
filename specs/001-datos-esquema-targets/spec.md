# Spec 001 — Datos, Esquema Anti-Leakage y Targets Reales

- **Estado:** aprobada
- **Fase:** Fase 1 (`001-datos-esquema-targets`)
- **Principios rectores:** [constitucion.md](../../docs/constitucion.md) (Principios 1, 2, 3, 7, 8, 9 y 10)

## Contexto y objetivo

Establecer la capa de datos reproducible y el cortafuegos anti-leakage sobre la cartera de Lending Club (`2,139,643` préstamos, `45` columnas en `X.csv`, variable binaria `y` en `target.csv`), separando físicamente las variables de originación de las columnas prohibidas y de desempeño, reconstruyendo los targets reales (`EAD_real`, `LGD_real`, `ECL_real`) y habilitando particiones `train`/`test` determinísticas por `SEED`.

## Requisitos verificables (EARS)

- **RF-1 (Partición estricta del esquema):** EL SISTEMA DEBE clasificar de forma exacta y disjunta las 45 columnas de entrada en 1 columna prohibida (`grade`), 5 columnas de desempeño post-originación y 39 columnas de originación; SI falta alguna columna o aparece una inesperada, ENTONCES la ingesta debe fallar explícitamente.
- **RF-2 (Cortafuegos anti-leakage):** CUANDO se valide una tabla de features o un préstamo individual de entrada, EL SISTEMA DEBE rechazar automáticamente `grade`, cualquier columna de desempeño, la variable `y` o cualquier campo no declarado.
- **RF-3 (Ingesta eficiente y trazable):** CUANDO se ejecute la preparación de datos desde los CSV brutos, EL SISTEMA DEBE verificar igualdad de longitud entre `X` y `target`, persistir por separado las variables de originación y los targets en formato columnar tipado, y registrar hashes SHA-256 de los archivos fuente y estadísticas agregadas en un manifiesto.
- **RF-4 (Reconstrucción de targets reales — Opción A):** PARA CADA préstamo, EL SISTEMA DEBE calcular `EAD_real = clip(funded_amnt - princ_rec, 0, funded_amnt)`, `recoveries_implied = max(0, paym_rec_for_tot_amnt_fund - (princ_rec + interest_rec + late_fees_rec))`, `LGD_real = clip((EAD_real - recoveries_implied) / EAD_real, 0, 1)` cuando `y = 1` y `EAD_real > 0` (y `0` en otro caso), y `ECL_real = y * LGD_real * EAD_real`.
- **RF-5 (Splits determinísticos por semilla única):** CUANDO se genere un split `train`/`test` con estrategia `stratified`, `random` o `temporal` y un `sample_size` opcional, EL SISTEMA DEBE producir índices idénticos bajo la misma `SEED`, garantizar `train ∩ test = ∅`, conservar ambas clases en ambos conjuntos y respetar el orden cronológico en `temporal`.
- **RF-6 (Auditoría exploratoria sin fuga de `test`):** EL SISTEMA DEBE documentar en un notebook exploratorio la calidad de datos, el patrón de nulos estructurales por año y las distribuciones de `EAD`/`LGD` observadas exclusivamente sobre `train`, cerrando con hallazgos accionables para la Fase 2.

## Casos límite no obvios

- Préstamos con `y = 1` y `EAD_real == 0` (`92` filas reales): `LGD_real = 0` y `ECL_real = 0`, sin división por cero ni `NaN`.
- Préstamos con `y = 1` y `recoveries_implied > EAD_real` (`929` filas reales): `LGD_real` acotado a `0.0` (nunca negativo).
- Préstamos con `y = 0` y `princ_rec > funded_amnt` (`7` filas reales): `EAD_real` acotado a `0.0` y `ECL_real = 0.0`.
- Defaults aún abiertos (`remaining_princ > 0`, `recoveries_implied = 0`): reciben `LGD_real = 1.0`, coherente con sesgo conservador.
- Valores nulos estructurales en 9 variables de buró pre-dic-2015 (~40.46%) y `mths_since_*` (51%–77%): se preservan como nulos en Parquet sin imputar antes del split.

## Fuera de alcance

- Imputación de nulos, codificación categórica o ingeniería de variables (Fase 2, `fit` exclusivo en `train`).
- Entrenamiento de modelos `PD`, `LGD`, `EAD` o calibración conservadora (Fases 2 y 3).
- Registro en MLflow y servicio HTTP FastAPI (Fases 4 y 5).

## Criterios de cierre

1. Artefactos `origination.parquet`, `targets.parquet` y `dataset_manifest.json` generados sobre los `2,139,643` registros reales con `0` columnas prohibidas/desempeño en `origination.parquet`.
2. `ECL_real` total reconstruido verificado contra la auditoría primaria (`$2,779,465,135.01`).
3. Pruebas automáticas de anti-leakage, targets, splits y CLI aprobadas (`uv run pytest -q`) y linter limpio (`uv run ruff check .` y `ruff format --check .`).
4. Notebook exploratorio ejecutado de principio a fin con gráficas inspeccionadas visualmente y veredicto para Fase 2.
