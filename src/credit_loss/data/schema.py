"""Contratos de esquema y cortafuegos anti-leakage para Lending Club."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

ROW_ID_COLUMN = "row_id"
TARGET_COLUMN = "y"

FORBIDDEN_COLUMNS: tuple[str, ...] = ("grade",)

PERFORMANCE_COLUMNS: tuple[str, ...] = (
    "remaining_princ_for_tot_amnt_fund",
    "paym_rec_for_tot_amnt_fund",
    "princ_rec",
    "interest_rec",
    "late_fees_rec",
)

ORIGINATION_POLARS_SCHEMA = pl.Schema(
    {
        "funded_amnt": pl.Int32(),
        "interest_rate": pl.Float32(),
        "monthly_payment": pl.Float32(),
        "emp_title": pl.String(),
        "emp_length": pl.String(),
        "home_ownership_status": pl.String(),
        "annual_income": pl.Float32(),
        "verification_status": pl.String(),
        "loan_purpose": pl.String(),
        "addr_state": pl.String(),
        "dept_paym_income_ratio": pl.Float32(),
        "num_30+_delinq_in_2yrs": pl.Int16(),
        "num_inq_in_6mths": pl.Int16(),
        "mths_since_last_delinq": pl.Int16(),
        "num_open_credit_lines": pl.Int16(),
        "num_derogatory_pub_rec": pl.Int16(),
        "total_credit_revolving_bal": pl.Int32(),
        "used_credit_share": pl.Float32(),
        "tot_num_credit_lines": pl.Int16(),
        "initial_list_status": pl.String(),
        "num_open_trades_in_6mths": pl.Int16(),
        "num_installment_acc_op_in_12mths": pl.Int16(),
        "num_installment_acc_op_in_24mths": pl.Int16(),
        "mths_since_last_installment_acc_op": pl.Int16(),
        "num_rev_trades_op_in_12mths": pl.Int16(),
        "num_rev_trades_op_in_24mths": pl.Int16(),
        "max_bal_owed": pl.Int32(),
        "bal_to_cred_lim": pl.Int16(),
        "num_inq": pl.Int16(),
        "num_inq_in_12mths": pl.Int16(),
        "mths_since_recent_bankcard_delinq": pl.Int16(),
        "mths_since_recent_revol_delinq": pl.Int16(),
        "disbursement_method": pl.String(),
        "loan_term_months": pl.Int16(),
        "issue_date_month": pl.String(),
        "issue_date_year": pl.Int16(),
        "region_code": pl.Int16(),
        "earliest_cr_line_month": pl.String(),
        "earliest_cr_line_year": pl.Int16(),
    }
)

ORIGINATION_COLUMNS: tuple[str, ...] = tuple(ORIGINATION_POLARS_SCHEMA.names())

PERFORMANCE_POLARS_SCHEMA = pl.Schema({col: pl.Float64() for col in PERFORMANCE_COLUMNS})

ALL_RAW_X_COLUMNS: frozenset[str] = frozenset(
    (*ORIGINATION_COLUMNS, *FORBIDDEN_COLUMNS, *PERFORMANCE_COLUMNS)
)

LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    (*FORBIDDEN_COLUMNS, *PERFORMANCE_COLUMNS, TARGET_COLUMN)
)

MONTH_TO_NUM: dict[str, int] = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}

MonthAbbrev = Literal[
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]


def validate_raw_columns(columns: Sequence[str]) -> None:
    """Verifica que las columnas de X.csv coincidan exactamente con las 45 esperadas."""
    seen = set(columns)
    if len(seen) != len(columns):
        raise ValueError("X.csv contiene nombres de columnas duplicados.")

    missing = sorted(ALL_RAW_X_COLUMNS - seen)
    unexpected = sorted(seen - ALL_RAW_X_COLUMNS)
    if missing or unexpected:
        parts: list[str] = []
        if missing:
            parts.append(f"faltantes={missing}")
        if unexpected:
            parts.append(f"inesperadas={unexpected}")
        raise ValueError(f"Esquema inválido en X.csv: {', '.join(parts)}")


def assert_no_leakage_columns(columns: Sequence[str]) -> None:
    """Falla explícitamente si aparece grade, y o alguna columna de desempeño."""
    found = sorted(set(columns) & LEAKAGE_COLUMNS)
    if found:
        raise ValueError(f"Fuga de datos detectada; columnas prohibidas presentes: {found}")


class OriginationLoan(BaseModel):
    """Contrato estricto de un préstamo en originación (reutilizable en ingesta y API)."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        validate_by_alias=True,
        validate_by_name=True,
    )

    funded_amnt: float = Field(gt=0.0)
    interest_rate: float = Field(ge=0.0)
    monthly_payment: float = Field(ge=0.0)
    emp_title: str | None = None
    emp_length: str
    home_ownership_status: str
    annual_income: float = Field(ge=0.0)
    verification_status: str
    loan_purpose: str
    addr_state: str
    # El dataset contiene -1.0 en algunos registros; se preserva aquí y se trata en train (Fase 2).
    dept_paym_income_ratio: float
    num_30_plus_delinq_in_2yrs: int = Field(alias="num_30+_delinq_in_2yrs", ge=0)
    num_inq_in_6mths: int = Field(ge=0)
    mths_since_last_delinq: int | None = Field(default=None, ge=0)
    num_open_credit_lines: int = Field(ge=0)
    num_derogatory_pub_rec: int = Field(ge=0)
    total_credit_revolving_bal: int = Field(ge=0)
    used_credit_share: float = Field(ge=0.0)
    tot_num_credit_lines: int = Field(ge=0)
    initial_list_status: str
    num_open_trades_in_6mths: int | None = Field(default=None, ge=0)
    num_installment_acc_op_in_12mths: int | None = Field(default=None, ge=0)
    num_installment_acc_op_in_24mths: int | None = Field(default=None, ge=0)
    mths_since_last_installment_acc_op: int | None = Field(default=None, ge=0)
    num_rev_trades_op_in_12mths: int | None = Field(default=None, ge=0)
    num_rev_trades_op_in_24mths: int | None = Field(default=None, ge=0)
    max_bal_owed: int | None = Field(default=None, ge=0)
    bal_to_cred_lim: int | None = Field(default=None, ge=0)
    num_inq: int | None = Field(default=None, ge=0)
    num_inq_in_12mths: int = Field(ge=0)
    mths_since_recent_bankcard_delinq: int | None = Field(default=None, ge=0)
    mths_since_recent_revol_delinq: int | None = Field(default=None, ge=0)
    disbursement_method: str
    loan_term_months: int = Field(gt=0)
    issue_date_month: MonthAbbrev
    issue_date_year: int = Field(ge=1990, le=2100)
    region_code: int = Field(ge=0)
    earliest_cr_line_month: MonthAbbrev
    earliest_cr_line_year: int = Field(ge=1900, le=2100)
