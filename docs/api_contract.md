# Contrato HTTP — API Backend Local (`credit_loss`)

Servicio local de inferencia de pérdida esperada (**ECL = PD × LGD × EAD**) construido con **FastAPI + Pydantic v2** sobre el bundle autocontenido `models/champion/` (**cero dependencia de MLflow y cero acceso a `data/` en runtime**).

- **Arranque local:** `uv run credit-loss serve [--host 127.0.0.1] [--port 8000] [--bundle-dir models/champion]`
- **Documentación interactiva (OpenAPI / Swagger):** `http://127.0.0.1:8000/docs`
- **Política de arranque:** *fail-fast* — al iniciar verifica `manifest.json`, `gate_status == "PASS"` y los checksums SHA-256 de los 6 artefactos del bundle (`api.verify_checksums_on_startup: true`).

---

## Endpoints

| Método | Ruta | Propósito | Códigos HTTP |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | Estado operativo del servicio y resumen mínimo del bundle cargado. | `200`, `503` |
| `GET` | `/model/info` | Metadatos auditables de `manifest.json` (versión, perfil, política, linaje, métricas OOF/test, cotas financieras y esquema). | `200`, `503` |
| `POST` | `/predict` | Estimación individual de `pd`, `ccf`, `ead`, `lgd`, `ecl_raw` y `ecl_conservative` para un `OriginationLoan`. | `200`, `422`, `503` |
| `POST` | `/predict/batch` | Estimación vectorizada para una cartera (`1 <= len(loans) <= api.max_batch_size`) con detalle por préstamo y totales agregados. | `200`, `422`, `503` |

---

## Contrato de entrada (`OriginationLoan`)

Configuración Pydantic estricta: `extra="forbid"`, `allow_inf_nan=False`, `validate_by_alias=True`, `validate_by_name=True`.

### Cortafuegos anti-leakage (columnas prohibidas → HTTP `422`)
Cualquier solicitud que incluya alguna de las siguientes columnas (u otro campo desconocido) es rechazada automáticamente con `422 Unprocessable Content`:
- `grade`
- `remaining_princ_for_tot_amnt_fund`
- `paym_rec_for_tot_amnt_fund`
- `princ_rec`
- `interest_rec`
- `late_fees_rec`
- `y`

### Las 39 variables de originación

| Campo JSON | Tipo | Nulable | Restricción / Notas |
| :--- | :--- | :---: | :--- |
| `funded_amnt` | `number` | No | `> 0` (finito; admite decimales) |
| `interest_rate` | `number` | No | `>= 0` (tasa porcentual anual, p. ej. `13.5`) |
| `monthly_payment` | `number` | No | `>= 0` |
| `emp_title` | `string` | Sí | Texto libre; títulos no vistos reciben frecuencia `0.0` |
| `emp_length` | `string` | No | P. ej. `"< 1 year"`, `"5 years"`, `"10+ years"`, `"n/a"` |
| `home_ownership_status` | `string` | No | Categorías no vistas manejadas explícitamente |
| `annual_income` | `number` | No | `>= 0` |
| `verification_status` | `string` | No | Categorías no vistas manejadas explícitamente |
| `loan_purpose` | `string` | No | Categorías no vistas manejadas explícitamente |
| `addr_state` | `string` | No | Estado US (categorías no vistas manejadas explícitamente) |
| `dept_paym_income_ratio` | `number` | No | Finito; valores `< 0` (p. ej. `-1.0`) activan centinela `dti_is_negative` |
| `num_30+_delinq_in_2yrs` | `integer` | No | `>= 0` (también acepta alias Python `num_30_plus_delinq_in_2yrs`) |
| `num_inq_in_6mths` | `integer` | No | `>= 0` |
| `mths_since_last_delinq` | `integer` | Sí | `>= 0` o `null` |
| `num_open_credit_lines` | `integer` | No | `>= 0` |
| `num_derogatory_pub_rec` | `integer` | No | `>= 0` |
| `total_credit_revolving_bal` | `integer` | No | `>= 0` |
| `used_credit_share` | `number` | No | `>= 0` (valores `> 100` activan indicador y se acotan a `200.0`) |
| `tot_num_credit_lines` | `integer` | No | `>= 0` |
| `initial_list_status` | `string` | No | Categorías no vistas manejadas explícitamente |
| `num_open_trades_in_6mths` | `integer` | Sí | `>= 0` o `null` (buró post-2015) |
| `num_installment_acc_op_in_12mths` | `integer` | Sí | `>= 0` o `null` |
| `num_installment_acc_op_in_24mths` | `integer` | Sí | `>= 0` o `null` |
| `mths_since_last_installment_acc_op` | `integer` | Sí | `>= 0` o `null` |
| `num_rev_trades_op_in_12mths` | `integer` | Sí | `>= 0` o `null` |
| `num_rev_trades_op_in_24mths` | `integer` | Sí | `>= 0` o `null` |
| `max_bal_owed` | `integer` | Sí | `>= 0` o `null` |
| `bal_to_cred_lim` | `integer` | Sí | `>= 0` o `null` |
| `num_inq` | `integer` | Sí | `>= 0` o `null` |
| `num_inq_in_12mths` | `integer` | No | `>= 0` |
| `mths_since_recent_bankcard_delinq` | `integer` | Sí | `>= 0` o `null` |
| `mths_since_recent_revol_delinq` | `integer` | Sí | `>= 0` o `null` |
| `disbursement_method` | `string` | No | Categorías no vistas manejadas explícitamente |
| `loan_term_months` | `integer` | No | `> 0` (p. ej. `36`, `60`) |
| `issue_date_month` | `string` | No | Enum: `Jan`..`Dec` |
| `issue_date_year` | `integer` | No | `1990 <= x <= 2100` |
| `region_code` | `integer` | No | `>= 0` |
| `earliest_cr_line_month` | `string` | No | Enum: `Jan`..`Dec` |
| `earliest_cr_line_year` | `integer` | No | `1900 <= x <= 2100` |

---

## Cotas financieras garantizadas en salida

Toda predicción devuelta por `/predict` y `/predict/batch` es finita (`not NaN/Inf`) y satisface:
- `0.0 <= pd <= 1.0`
- `0.0 <= ccf <= 1.0`
- `0.0 <= lgd <= 1.0`
- `0.0 <= ead <= funded_amnt` (con `ead = ccf * funded_amnt` acotado)
- `ecl_raw = pd * lgd * ead`
- `0.0 <= ecl_conservative <= funded_amnt` (cuando `financial_bounds.ecl_cap_to_funded_amnt == true`)

---

## Ejemplos de uso

### 1. `GET /health`

```bash
curl -s http://127.0.0.1:8000/health
```

```json
{
  "status": "ok",
  "bundle_loaded": true,
  "gate_status": "PASS",
  "registered_model_name": "credit_loss_ecl",
  "model_version": "2",
  "alias": "champion",
  "policy_profile": "capital_optimal",
  "model_family": "hist_gbdt"
}
```

### 2. `GET /model/info`

```bash
curl -s http://127.0.0.1:8000/model/info
```

Devuelve el manifiesto auditable completo (`bundle_format_version`, `created_at_utc`, `gate_status`, `oof_gate_status`, `test_gate_status`, `mlflow_run_id`, `git_commit`, `seed`, `model_family`, `policy_profile`, `policy_name`, `policy_summary`, `oof_metrics`, `test_metrics`, `financial_bounds`, `runtime_versions`), las 39 `origination_columns`, las 7 `forbidden_columns` y `max_batch_size`.

### 3. `POST /predict`

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "funded_amnt": 15000.0,
    "interest_rate": 13.5,
    "monthly_payment": 509.0,
    "emp_title": "Software Engineer",
    "emp_length": "5 years",
    "home_ownership_status": "MORTGAGE",
    "annual_income": 85000.0,
    "verification_status": "Verified",
    "loan_purpose": "debt_consolidation",
    "addr_state": "CA",
    "dept_paym_income_ratio": 16.4,
    "num_30+_delinq_in_2yrs": 0,
    "num_inq_in_6mths": 1,
    "mths_since_last_delinq": 24,
    "num_open_credit_lines": 10,
    "num_derogatory_pub_rec": 0,
    "total_credit_revolving_bal": 12500,
    "used_credit_share": 42.5,
    "tot_num_credit_lines": 22,
    "initial_list_status": "w",
    "num_open_trades_in_6mths": 1,
    "num_installment_acc_op_in_12mths": 1,
    "num_installment_acc_op_in_24mths": 2,
    "mths_since_last_installment_acc_op": 10,
    "num_rev_trades_op_in_12mths": 2,
    "num_rev_trades_op_in_24mths": 3,
    "max_bal_owed": 5000,
    "bal_to_cred_lim": 48,
    "num_inq": 2,
    "num_inq_in_12mths": 1,
    "mths_since_recent_bankcard_delinq": null,
    "mths_since_recent_revol_delinq": null,
    "disbursement_method": "Cash",
    "loan_term_months": 36,
    "issue_date_month": "Jun",
    "issue_date_year": 2017,
    "region_code": 9,
    "earliest_cr_line_month": "Mar",
    "earliest_cr_line_year": 2006
  }'
```

Respuesta (`200 OK`):

```json
{
  "funded_amnt": 15000.0,
  "pd": 0.0894,
  "ccf": 0.6712,
  "ead": 10068.0,
  "lgd": 0.8791,
  "ecl_raw": 791.25,
  "ecl_conservative": 0.0,
  "model_version": "2",
  "alias": "champion",
  "policy_profile": "capital_optimal",
  "policy_name": "efficiency_knapsack"
}
```

### 4. `POST /predict/batch`

Solicitud:

```json
{
  "loans": [
    { "...OriginationLoan 1..." },
    { "...OriginationLoan 2..." }
  ]
}
```

Respuesta (`200 OK`):

```json
{
  "n_loans": 2,
  "portfolio_funded_amnt_total": 40000.0,
  "portfolio_ecl_raw_total": 4210.45,
  "portfolio_ecl_total": 18250.0,
  "model_version": "2",
  "alias": "champion",
  "policy_profile": "capital_optimal",
  "policy_name": "efficiency_knapsack",
  "predictions": [
    {
      "funded_amnt": 15000.0,
      "pd": 0.0894,
      "ccf": 0.6712,
      "ead": 10068.0,
      "lgd": 0.8791,
      "ecl_raw": 791.25,
      "ecl_conservative": 0.0
    }
  ]
}
```

---

## Manejo de errores

- **`422 Unprocessable Content`:**
  - Falta una variable requerida o el tipo/rango es inválido (`funded_amnt <= 0`, `loan_term_months <= 0`, `issue_date_month` fuera de `Jan..Dec`, `NaN`/`Infinity`).
  - Se incluye `grade`, `y`, alguna columna de desempeño o cualquier campo extra (`extra="forbid"`).
  - En `/predict/batch`, `loans` está vacío (`[]`) o excede `api.max_batch_size` (default `10,000`).
- **`503 Service Unavailable`:**
  - El servicio recibe tráfico sin un `ChampionPredictor` inicializado en `app.state`.
