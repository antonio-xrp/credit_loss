"""Pruebas unitarias para OriginationFeaturePipeline y paridad train/serve."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from credit_loss.data.schema import (
    ORIGINATION_POLARS_SCHEMA,
    ROW_ID_COLUMN,
    OriginationLoan,
)
from credit_loss.modeling.features import OriginationFeaturePipeline

RowsFactory = Callable[[int, int], list[dict[str, object]]]


def _make_df(sample_rows_factory: RowsFactory, n: int = 40, seed: int = 42) -> pl.DataFrame:
    return pl.DataFrame(
        sample_rows_factory(n, seed), schema=ORIGINATION_POLARS_SCHEMA
    ).with_row_index(ROW_ID_COLUMN)


@pytest.mark.parametrize("bad_col", ["grade", "princ_rec", "y"])
def test_pipeline_rejects_leakage_columns(sample_rows_factory: RowsFactory, bad_col: str) -> None:
    df = _make_df(sample_rows_factory, 20)
    bad_df = df.with_columns(pl.lit(1).alias(bad_col))

    pipe = OriginationFeaturePipeline(mode="tree")
    with pytest.raises(ValueError, match="Fuga de datos"):
        pipe.fit(bad_df)

    pipe.fit(df)
    with pytest.raises(ValueError, match="Fuga de datos"):
        pipe.transform(bad_df)


def test_include_issue_year_toggle(sample_rows_factory: RowsFactory) -> None:
    df = _make_df(sample_rows_factory, 24)
    p_with = OriginationFeaturePipeline(mode="tree", include_issue_year=True).fit(df)
    p_without = OriginationFeaturePipeline(mode="tree", include_issue_year=False).fit(df)

    assert "issue_date_year" in p_with.numeric_columns
    assert "issue_date_year" not in p_without.numeric_columns
    assert p_with.transform(df).matrix.shape[1] == p_without.transform(df).matrix.shape[1] + 1


@pytest.mark.parametrize("mode", ["tree", "linear"])
def test_handles_anomalies_nulls_and_unseen_categories(
    sample_rows_factory: RowsFactory, mode: str
) -> None:
    train_df = _make_df(sample_rows_factory, 40, seed=11)
    pipe = OriginationFeaturePipeline(mode=mode, include_issue_year=True).fit(train_df)  # type: ignore[arg-type]

    unseen_row = sample_rows_factory(1, 99)[0]
    unseen_row["addr_state"] = "ZZ_UNSEEN"
    unseen_row["loan_purpose"] = "space_program"
    unseen_row["emp_title"] = "Totally Unseen Chief Astronaut"
    unseen_row["emp_length"] = "n/a"
    unseen_row["dept_paym_income_ratio"] = -1.0
    unseen_row["used_credit_share"] = 180.0
    unseen_row["bal_to_cred_lim"] = None

    test_df = pl.DataFrame([unseen_row], schema=ORIGINATION_POLARS_SCHEMA)
    feat = pipe.transform(test_df)

    assert feat.matrix.shape == (1, len(feat.feature_names))
    if mode == "linear":
        dense = feat.matrix.toarray()
        assert np.all(np.isfinite(dense))
    else:
        assert feat.matrix.dtype == np.float32
        assert np.isnan(feat.matrix[0, feat.feature_names.index("addr_state")])
        assert feat.matrix[0, feat.feature_names.index("dti_is_negative")] == pytest.approx(1.0)
        assert feat.matrix[
            0, feat.feature_names.index("used_credit_share_gt_100")
        ] == pytest.approx(1.0)
        assert feat.matrix[0, feat.feature_names.index("emp_length_is_na")] == pytest.approx(1.0)
        assert feat.matrix[0, feat.feature_names.index("emp_title_log_freq")] == pytest.approx(0.0)


@pytest.mark.parametrize("mode", ["tree", "linear"])
def test_parity_between_polars_dataframe_and_origination_loan(
    sample_rows_factory: RowsFactory, mode: str
) -> None:
    train_df = _make_df(sample_rows_factory, 40, seed=7)
    pipe = OriginationFeaturePipeline(mode=mode, include_issue_year=True).fit(train_df)  # type: ignore[arg-type]

    raw_rows = sample_rows_factory(8, 123)
    loans = [OriginationLoan.model_validate(r) for r in raw_rows]
    batch_df = pl.DataFrame(raw_rows, schema=ORIGINATION_POLARS_SCHEMA)

    from_df = pipe.transform(batch_df)
    from_loans = pipe.transform_loans(loans)

    assert from_df.feature_names == from_loans.feature_names
    assert from_df.categorical_indices == from_loans.categorical_indices
    np.testing.assert_allclose(from_df.funded_amnt, from_loans.funded_amnt, equal_nan=True)

    arr_df = from_df.matrix if isinstance(from_df.matrix, np.ndarray) else from_df.matrix.toarray()
    arr_loans = (
        from_loans.matrix
        if isinstance(from_loans.matrix, np.ndarray)
        else from_loans.matrix.toarray()
    )
    np.testing.assert_allclose(arr_df, arr_loans, equal_nan=True)
