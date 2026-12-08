"""Fixtures sintéticas determinísticas compartidas por la suite de pruebas."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from credit_loss.config import PROJECT_ROOT
from credit_loss.data.schema import ORIGINATION_POLARS_SCHEMA, ROW_ID_COLUMN, TARGET_COLUMN


def _snapshot_path(path: Path) -> tuple[bool, int, int]:
    """Retorna huella ligera (existe, n_entradas, suma mtime_ns+tamaño) de un archivo o carpeta."""
    if not path.exists():
        return (False, 0, 0)
    if path.is_file():
        st = path.stat()
        return (True, 1, st.st_mtime_ns + st.st_size)
    count = 0
    digest = 0
    for item in path.rglob("*"):
        try:
            st = item.stat()
        except FileNotFoundError:
            continue
        count += 1
        digest += st.st_mtime_ns + st.st_size
    return (True, count, digest)


@pytest.fixture(scope="session", autouse=True)
def _guard_root_mlops_artifacts() -> Iterator[None]:
    """Protege mlflow.db, mlruns/ y models/champion/ contra mutaciones accidentales en tests."""
    guarded = (
        PROJECT_ROOT / "mlflow.db",
        PROJECT_ROOT / "mlruns",
        PROJECT_ROOT / "models" / "champion",
    )
    before = {p: _snapshot_path(p) for p in guarded}
    yield
    changed = [str(p.relative_to(PROJECT_ROOT)) for p in guarded if _snapshot_path(p) != before[p]]
    assert not changed, (
        "Alguna prueba modificó artefactos productivos de la raíz del proyecto: "
        f"{', '.join(changed)}. Usa tmp_path en tests."
    )


def _build_sample_rows(n: int = 40, seed: int = 42) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    emp_lens = ["< 1 year", "2 years", "5 years", "10+ years", "n/a"]
    homes = ["RENT", "MORTGAGE", "OWN"]
    purposes = ["debt_consolidation", "credit_card", "small_business"]
    states = ["CA", "NY", "TX", "FL"]
    rows: list[dict[str, object]] = []
    for i in range(n):
        is_pre_2016 = i % 2 == 0
        rows.append(
            {
                "funded_amnt": int(rng.integers(3_000, 35_000)),
                "interest_rate": float(np.round(rng.uniform(6.0, 26.0), 2)),
                "monthly_payment": float(np.round(rng.uniform(100.0, 1100.0), 2)),
                "emp_title": None if i % 7 == 0 else f"  Engineer {i % 5} ",
                "emp_length": emp_lens[i % len(emp_lens)],
                "home_ownership_status": homes[i % len(homes)],
                "annual_income": float(np.round(rng.uniform(25_000.0, 180_000.0), 2)),
                "verification_status": "Verified" if i % 2 == 0 else "Not Verified",
                "loan_purpose": purposes[i % len(purposes)],
                "addr_state": states[i % len(states)],
                "dept_paym_income_ratio": -1.0
                if i == 3
                else float(np.round(rng.uniform(2, 35), 2)),
                "num_30+_delinq_in_2yrs": int(rng.integers(0, 3)),
                "num_inq_in_6mths": int(rng.integers(0, 4)),
                "mths_since_last_delinq": None if i % 3 == 0 else int(rng.integers(1, 72)),
                "num_open_credit_lines": int(rng.integers(2, 18)),
                "num_derogatory_pub_rec": int(rng.integers(0, 2)),
                "total_credit_revolving_bal": int(rng.integers(500, 45_000)),
                "used_credit_share": 115.5 if i == 5 else float(np.round(rng.uniform(5, 95), 1)),
                "tot_num_credit_lines": int(rng.integers(5, 40)),
                "initial_list_status": "w" if i % 2 == 0 else "f",
                "num_open_trades_in_6mths": None if is_pre_2016 else int(rng.integers(0, 4)),
                "num_installment_acc_op_in_12mths": None
                if is_pre_2016
                else int(rng.integers(0, 4)),
                "num_installment_acc_op_in_24mths": None
                if is_pre_2016
                else int(rng.integers(0, 6)),
                "mths_since_last_installment_acc_op": (
                    None if is_pre_2016 else int(rng.integers(1, 36))
                ),
                "num_rev_trades_op_in_12mths": None if is_pre_2016 else int(rng.integers(0, 5)),
                "num_rev_trades_op_in_24mths": None if is_pre_2016 else int(rng.integers(0, 8)),
                "max_bal_owed": None if is_pre_2016 else int(rng.integers(500, 15_000)),
                "bal_to_cred_lim": None if is_pre_2016 else int(rng.integers(10, 95)),
                "num_inq": None if is_pre_2016 else int(rng.integers(0, 6)),
                "num_inq_in_12mths": int(rng.integers(0, 6)),
                "mths_since_recent_bankcard_delinq": (
                    None if i % 4 != 0 else int(rng.integers(1, 60))
                ),
                "mths_since_recent_revol_delinq": None if i % 3 != 0 else int(rng.integers(1, 60)),
                "disbursement_method": "Cash" if i % 4 != 0 else "DirectPay",
                "loan_term_months": 36 if i % 3 != 0 else 60,
                "issue_date_month": months[i % 12],
                "issue_date_year": 2014 if is_pre_2016 else 2017,
                "region_code": i % 10,
                "earliest_cr_line_month": months[(i + 4) % 12],
                "earliest_cr_line_year": 2002 + (i % 10),
            }
        )
    return rows


@pytest.fixture
def sample_rows_factory() -> Callable[[int, int], list[dict[str, object]]]:
    return _build_sample_rows


@pytest.fixture(scope="session")
def synthetic_ecl_dataset_factory() -> Callable[
    [int, int], tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]
]:
    def _build(
        n: int = 240, seed: int = 42
    ) -> tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]:
        rows = _build_sample_rows(n, seed=seed)
        x_df = pl.DataFrame(rows, schema=ORIGINATION_POLARS_SCHEMA).with_row_index(ROW_ID_COLUMN)

        rng = np.random.default_rng(seed + 100)
        rates = x_df["interest_rate"].to_numpy().astype(np.float64)
        funded = x_df["funded_amnt"].to_numpy().astype(np.float64)
        terms = x_df["loan_term_months"].to_numpy().astype(np.float64)

        logits = -2.8 + 0.12 * rates + 0.015 * (terms - 36.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(np.int8)
        y[:40] = 1
        y[40:80] = 0

        ccf = np.clip(0.55 + 0.008 * rates + rng.normal(0.0, 0.06, size=n), 0.1, 1.0)
        ead_real = np.where(y == 1, funded * ccf, 0.0)
        ead_real[0] = 0.0
        lgd_real = np.where(
            (y == 1) & (ead_real > 0.0),
            np.clip(0.85 + rng.normal(0.0, 0.08, size=n), 0.0, 1.0),
            0.0,
        )
        ecl_real = np.where(y == 1, ead_real * lgd_real, 0.0)

        targets_df = pl.DataFrame(
            {
                ROW_ID_COLUMN: x_df[ROW_ID_COLUMN],
                TARGET_COLUMN: pl.Series(TARGET_COLUMN, y, dtype=pl.Int8),
                "funded_amnt": pl.Series("funded_amnt", funded, dtype=pl.Float64),
                "ead_real": pl.Series("ead_real", ead_real, dtype=pl.Float64),
                "lgd_real": pl.Series("lgd_real", lgd_real, dtype=pl.Float64),
                "ecl_real": pl.Series("ecl_real", ecl_real, dtype=pl.Float64),
            }
        )
        return x_df, targets_df, rows

    return _build
