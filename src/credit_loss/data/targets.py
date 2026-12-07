"""Reconstrucción determinística de targets reales (EAD, LGD, ECL — Opción A)."""

from __future__ import annotations

from typing import overload

import polars as pl

from credit_loss.data.schema import MONTH_TO_NUM, PERFORMANCE_COLUMNS, TARGET_COLUMN

TARGET_FORMULA_ID = "option_a_principal_minus_implied_recoveries"

REQUIRED_TARGET_INPUT_COLUMNS: tuple[str, ...] = (
    "funded_amnt",
    "issue_date_year",
    "issue_date_month",
    TARGET_COLUMN,
    *PERFORMANCE_COLUMNS,
)


@overload
def compute_real_targets(df: pl.DataFrame) -> pl.DataFrame: ...


@overload
def compute_real_targets(df: pl.LazyFrame) -> pl.LazyFrame: ...


def compute_real_targets(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Agrega issue_ym, ead_real, recoveries_implied, lgd_real y ecl_real (Opción A)."""
    cols = set(df.collect_schema().names())
    missing = sorted(set(REQUIRED_TARGET_INPUT_COLUMNS) - cols)
    if missing:
        raise ValueError(f"Faltan columnas requeridas para calcular targets reales: {missing}")

    funded = pl.col("funded_amnt").cast(pl.Float64)
    princ = pl.col("princ_rec").cast(pl.Float64)
    interest = pl.col("interest_rec").cast(pl.Float64)
    late_fees = pl.col("late_fees_rec").cast(pl.Float64).clip(lower_bound=0.0)
    paym = pl.col("paym_rec_for_tot_amnt_fund").cast(pl.Float64)
    y = pl.col(TARGET_COLUMN).cast(pl.Int8)

    issue_month_num = pl.col("issue_date_month").replace_strict(
        MONTH_TO_NUM,
        return_dtype=pl.Int32,
    )
    issue_ym = (pl.col("issue_date_year").cast(pl.Int32) * 100 + issue_month_num).alias("issue_ym")

    # Etapas encadenadas para calcular cada columna una sola vez incluso en modo eager (DataFrame).
    return (
        df.with_columns(
            issue_ym,
            (funded - princ).clip(0.0, funded).alias("ead_real"),
            # En Lending Club total_pymnt incluye recoveries tras charge-off.
            (paym - (princ + interest + late_fees))
            .clip(lower_bound=0.0)
            .alias("recoveries_implied"),
        )
        .with_columns(
            pl.when(y == 1, pl.col("ead_real") > 0.0)
            .then(
                ((pl.col("ead_real") - pl.col("recoveries_implied")) / pl.col("ead_real")).clip(
                    0.0, 1.0
                )
            )
            .otherwise(0.0)
            .alias("lgd_real")
        )
        .with_columns(
            pl.when(y == 1)
            .then(pl.col("ead_real") * pl.col("lgd_real"))
            .otherwise(0.0)
            .alias("ecl_real")
        )
    )


def validate_target_invariants(targets: pl.DataFrame) -> None:
    """Verifica invariantes financieros y de dominio sobre los targets reconstruidos."""
    target_cols = ("ead_real", "recoveries_implied", "lgd_real", "ecl_real")
    checks = targets.select(
        null_y=pl.col(TARGET_COLUMN).is_null().sum(),
        invalid_y=(~pl.col(TARGET_COLUMN).is_in([0, 1]).fill_null(False)).sum(),
        null_targets=pl.any_horizontal(pl.col(*target_cols).is_null()).sum(),
        bad_ead=(~pl.col("ead_real").is_between(0.0, pl.col("funded_amnt") + 1e-6)).sum(),
        bad_lgd=(~pl.col("lgd_real").is_between(0.0, 1.0 + 1e-9)).sum(),
        bad_ecl=(pl.col("ecl_real") < 0.0).sum(),
        nonzero_ecl_when_y0=((pl.col(TARGET_COLUMN) == 0) & (pl.col("ecl_real") != 0.0)).sum(),
        nonzero_lgd_when_y0=((pl.col(TARGET_COLUMN) == 0) & (pl.col("lgd_real") != 0.0)).sum(),
    ).row(0, named=True)

    violations = {k: int(v) for k, v in checks.items() if v > 0}
    if violations:
        raise ValueError(f"Violación de invariantes en targets reales: {violations}")
