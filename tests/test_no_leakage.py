"""Pruebas de cortafuegos anti-leakage sobre esquema, Pydantic y Parquet."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from pydantic import ValidationError

from credit_loss.config import PROJECT_ROOT
from credit_loss.data import (
    ALL_RAW_X_COLUMNS,
    FORBIDDEN_COLUMNS,
    LEAKAGE_COLUMNS,
    ORIGINATION_COLUMNS,
    ORIGINATION_PARQUET_NAME,
    ORIGINATION_POLARS_SCHEMA,
    PERFORMANCE_COLUMNS,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    OriginationLoan,
    assert_no_leakage_columns,
    validate_raw_columns,
)


def _valid_origination_payload() -> dict[str, Any]:
    return {
        "funded_amnt": 15000.0,
        "interest_rate": 12.5,
        "monthly_payment": 501.8,
        "emp_title": "Data Analyst",
        "emp_length": "5 years",
        "home_ownership_status": "RENT",
        "annual_income": 75000.0,
        "verification_status": "Verified",
        "loan_purpose": "debt_consolidation",
        "addr_state": "CA",
        "dept_paym_income_ratio": 16.4,
        "num_30+_delinq_in_2yrs": 0,
        "num_inq_in_6mths": 1,
        "mths_since_last_delinq": None,
        "num_open_credit_lines": 8,
        "num_derogatory_pub_rec": 0,
        "total_credit_revolving_bal": 12500,
        "used_credit_share": 34.2,
        "tot_num_credit_lines": 22,
        "initial_list_status": "w",
        "num_open_trades_in_6mths": 1,
        "num_installment_acc_op_in_12mths": 1,
        "num_installment_acc_op_in_24mths": 2,
        "mths_since_last_installment_acc_op": 6,
        "num_rev_trades_op_in_12mths": 1,
        "num_rev_trades_op_in_24mths": 3,
        "max_bal_owed": 4200,
        "bal_to_cred_lim": 45,
        "num_inq": 1,
        "num_inq_in_12mths": 2,
        "mths_since_recent_bankcard_delinq": None,
        "mths_since_recent_revol_delinq": None,
        "disbursement_method": "Cash",
        "loan_term_months": 36,
        "issue_date_month": "Dec",
        "issue_date_year": 2018,
        "region_code": 9,
        "earliest_cr_line_month": "Apr",
        "earliest_cr_line_year": 2005,
    }


def test_raw_schema_partition_is_exact_and_disjoint() -> None:
    orig = set(ORIGINATION_COLUMNS)
    perf = set(PERFORMANCE_COLUMNS)
    forb = set(FORBIDDEN_COLUMNS)

    assert len(ORIGINATION_COLUMNS) == 39
    assert len(PERFORMANCE_COLUMNS) == 5
    assert FORBIDDEN_COLUMNS == ("grade",)
    assert len(ALL_RAW_X_COLUMNS) == 45

    assert orig.isdisjoint(perf)
    assert orig.isdisjoint(forb)
    assert perf.isdisjoint(forb)
    assert TARGET_COLUMN not in orig
    assert (orig | perf | forb) == ALL_RAW_X_COLUMNS

    validate_raw_columns(list(ALL_RAW_X_COLUMNS))


def test_validate_raw_columns_rejects_missing_or_extra() -> None:
    incomplete = [c for c in ALL_RAW_X_COLUMNS if c != "funded_amnt"]
    with pytest.raises(ValueError, match="faltantes"):
        validate_raw_columns(incomplete)

    with_extra = [*ALL_RAW_X_COLUMNS, "unexpected_col"]
    with pytest.raises(ValueError, match="inesperadas"):
        validate_raw_columns(with_extra)


def test_origination_loan_accepts_valid_payload_and_excludes_leakage() -> None:
    loan = OriginationLoan.model_validate(_valid_origination_payload())
    assert loan.funded_amnt == 15000.0
    assert loan.num_30_plus_delinq_in_2yrs == 0

    declared_aliases = {field.alias or name for name, field in OriginationLoan.model_fields.items()}
    assert declared_aliases == set(ORIGINATION_COLUMNS)
    assert declared_aliases.isdisjoint(LEAKAGE_COLUMNS)


@pytest.mark.parametrize("forbidden_col", sorted(LEAKAGE_COLUMNS))
def test_origination_loan_rejects_every_leakage_column(forbidden_col: str) -> None:
    payload = _valid_origination_payload()
    payload[forbidden_col] = "B2" if forbidden_col == "grade" else 1.0
    with pytest.raises(ValidationError):
        OriginationLoan.model_validate(payload)


@pytest.mark.parametrize("forbidden_col", sorted(LEAKAGE_COLUMNS))
def test_assert_no_leakage_columns_flags_every_forbidden_column(forbidden_col: str) -> None:
    with pytest.raises(ValueError, match="Fuga de datos"):
        assert_no_leakage_columns(["funded_amnt", forbidden_col])


def test_interim_origination_parquet_has_zero_leakage_when_present() -> None:
    parquet_path = PROJECT_ROOT / "data" / "interim" / ORIGINATION_PARQUET_NAME
    if not parquet_path.is_file():
        pytest.skip("data/interim/origination.parquet aún no generado en este entorno.")

    schema = pl.read_parquet_schema(parquet_path)
    assert_no_leakage_columns(list(schema.names()))
    expected = pl.Schema({ROW_ID_COLUMN: pl.UInt32(), **ORIGINATION_POLARS_SCHEMA})
    assert schema == expected
