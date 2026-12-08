"""Preprocesamiento e ingeniería de variables de originación sin fuga de datos."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from credit_loss.data.schema import (
    MONTH_TO_NUM,
    ORIGINATION_COLUMNS,
    ORIGINATION_POLARS_SCHEMA,
    ROW_ID_COLUMN,
    OriginationLoan,
    assert_no_leakage_columns,
)

FeatureMode = Literal["tree", "linear"]

EMP_LENGTH_YEARS_MAP: dict[str, float] = {
    "< 1 year": 0.5,
    "1 year": 1.0,
    "2 years": 2.0,
    "3 years": 3.0,
    "4 years": 4.0,
    "5 years": 5.0,
    "6 years": 6.0,
    "7 years": 7.0,
    "8 years": 8.0,
    "9 years": 9.0,
    "10+ years": 10.0,
}

# Todas estas categóricas tienen cardinalidad <= 51 (verificado en EDA 02 sobre train).
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "home_ownership_status",
    "verification_status",
    "loan_purpose",
    "addr_state",
    "initial_list_status",
    "disbursement_method",
    "region_code_cat",
)

BASE_NUMERIC_FEATURES: tuple[str, ...] = (
    "funded_amnt",
    "interest_rate",
    "monthly_payment",
    "annual_income",
    "dept_paym_income_ratio",
    "num_30+_delinq_in_2yrs",
    "num_inq_in_6mths",
    "mths_since_last_delinq",
    "num_open_credit_lines",
    "num_derogatory_pub_rec",
    "total_credit_revolving_bal",
    "used_credit_share",
    "tot_num_credit_lines",
    "num_open_trades_in_6mths",
    "num_installment_acc_op_in_12mths",
    "num_installment_acc_op_in_24mths",
    "mths_since_last_installment_acc_op",
    "num_rev_trades_op_in_12mths",
    "num_rev_trades_op_in_24mths",
    "max_bal_owed",
    "bal_to_cred_lim",
    "num_inq",
    "num_inq_in_12mths",
    "mths_since_recent_bankcard_delinq",
    "mths_since_recent_revol_delinq",
    "loan_term_months",
    "emp_length_years",
    "credit_history_months",
    "issue_month_sin",
    "issue_month_cos",
    "payment_to_income",
    "loan_to_income",
    "revolving_bal_to_income",
    "open_to_total_lines",
    "log1p_annual_income",
    "log1p_revolving_bal",
    "emp_title_log_freq",
    "emp_length_is_na",
    "dti_is_negative",
    "used_credit_share_gt_100",
    "has_bureau_post2015",
    "has_delinq_history",
    "has_bankcard_delinq_history",
    "has_revol_delinq_history",
    "has_installment_acc_history",
    "has_emp_title",
)

EMP_TITLE_NORM_COL = "_emp_title_norm"


@dataclass(frozen=True, slots=True)
class FeatureMatrix:
    """Matriz de features lista para estimadores junto con metadatos de dominio."""

    matrix: np.ndarray | sparse.csr_matrix
    feature_names: tuple[str, ...]
    categorical_indices: tuple[int, ...]
    funded_amnt: np.ndarray


def _build_loan_inference_schema() -> pl.Schema:
    """Esquema Polars de inferencia: preserva Float32 exacto, evita truncar funded_amnt y Int16."""
    fields: dict[str, pl.DataType] = {}
    for col, dtype in ORIGINATION_POLARS_SCHEMA.items():
        if col == "funded_amnt":
            fields[col] = pl.Float64()
        elif dtype.is_integer():
            fields[col] = pl.Int64()
        else:
            fields[col] = dtype
    return pl.Schema(fields)


_LOAN_INFERENCE_POLARS_SCHEMA = _build_loan_inference_schema()


def loans_to_origination_frame(loans: Sequence[OriginationLoan]) -> pl.DataFrame:
    """Convierte registros Pydantic OriginationLoan al esquema Polars preservando precisión."""
    if not loans:
        return pl.DataFrame(schema=_LOAN_INFERENCE_POLARS_SCHEMA)
    rows = [loan.model_dump(by_alias=True) for loan in loans]
    return pl.DataFrame(rows, schema=_LOAN_INFERENCE_POLARS_SCHEMA)


def _validate_origination_input(df: pl.DataFrame) -> None:
    assert_no_leakage_columns(df.columns)
    present = set(df.columns) - {ROW_ID_COLUMN}
    missing = sorted(set(ORIGINATION_COLUMNS) - present)
    if missing:
        raise ValueError(f"Faltan columnas de originación requeridas: {missing}")


def _extract_deterministic_frame(df: pl.DataFrame, *, include_issue_year: bool) -> pl.DataFrame:
    """Capa 1 pura (sin estadísticas de muestra): parseo, ratios y banderas de nulos/anomalías."""
    _validate_origination_input(df)

    issue_m = pl.col("issue_date_month").replace_strict(
        MONTH_TO_NUM, default=None, return_dtype=pl.Int32
    )
    earliest_m = pl.col("earliest_cr_line_month").replace_strict(
        MONTH_TO_NUM, default=None, return_dtype=pl.Int32
    )
    credit_history_months = (
        (pl.col("issue_date_year").cast(pl.Int32) - pl.col("earliest_cr_line_year").cast(pl.Int32))
        * 12
        + (issue_m - earliest_m)
    ).clip(lower_bound=0)

    angle = issue_m.cast(pl.Float64) * (2.0 * math.pi / 12.0)
    annual_inc = pl.col("annual_income").cast(pl.Float64).clip(lower_bound=0.0)
    rev_bal = pl.col("total_credit_revolving_bal").cast(pl.Float64).clip(lower_bound=0.0)
    dti = pl.col("dept_paym_income_ratio").cast(pl.Float64)
    util = pl.col("used_credit_share").cast(pl.Float64)

    emp_len_norm = pl.col("emp_length").cast(pl.String).str.strip_chars().str.to_lowercase()
    emp_title_norm = (
        pl.col("emp_title").cast(pl.String).str.strip_chars().str.to_lowercase().fill_null("")
    )

    exprs: list[pl.Expr] = [
        pl.col("funded_amnt").cast(pl.Float32),
        pl.col("interest_rate").cast(pl.Float32),
        pl.col("monthly_payment").cast(pl.Float32),
        annual_inc.cast(pl.Float32).alias("annual_income"),
        pl.when(dti < 0.0)
        .then(None)
        .otherwise(dti)
        .cast(pl.Float32)
        .alias("dept_paym_income_ratio"),
        pl.col("num_30+_delinq_in_2yrs").cast(pl.Float32),
        pl.col("num_inq_in_6mths").cast(pl.Float32),
        pl.col("mths_since_last_delinq").cast(pl.Float32),
        pl.col("num_open_credit_lines").cast(pl.Float32),
        pl.col("num_derogatory_pub_rec").cast(pl.Float32),
        rev_bal.cast(pl.Float32).alias("total_credit_revolving_bal"),
        util.clip(0.0, 200.0).cast(pl.Float32).alias("used_credit_share"),
        pl.col("tot_num_credit_lines").cast(pl.Float32),
        pl.col("num_open_trades_in_6mths").cast(pl.Float32),
        pl.col("num_installment_acc_op_in_12mths").cast(pl.Float32),
        pl.col("num_installment_acc_op_in_24mths").cast(pl.Float32),
        pl.col("mths_since_last_installment_acc_op").cast(pl.Float32),
        pl.col("num_rev_trades_op_in_12mths").cast(pl.Float32),
        pl.col("num_rev_trades_op_in_24mths").cast(pl.Float32),
        pl.col("max_bal_owed").cast(pl.Float32),
        pl.col("bal_to_cred_lim").cast(pl.Float32),
        pl.col("num_inq").cast(pl.Float32),
        pl.col("num_inq_in_12mths").cast(pl.Float32),
        pl.col("mths_since_recent_bankcard_delinq").cast(pl.Float32),
        pl.col("mths_since_recent_revol_delinq").cast(pl.Float32),
        pl.col("loan_term_months").cast(pl.Float32),
        emp_len_norm.replace_strict(
            EMP_LENGTH_YEARS_MAP, default=None, return_dtype=pl.Float32
        ).alias("emp_length_years"),
        credit_history_months.cast(pl.Float32).alias("credit_history_months"),
        angle.sin().cast(pl.Float32).alias("issue_month_sin"),
        angle.cos().cast(pl.Float32).alias("issue_month_cos"),
        (pl.col("monthly_payment").cast(pl.Float64) * 12.0 / (annual_inc + 1.0))
        .clip(0.0, 10.0)
        .cast(pl.Float32)
        .alias("payment_to_income"),
        (pl.col("funded_amnt").cast(pl.Float64) / (annual_inc + 1.0))
        .clip(0.0, 20.0)
        .cast(pl.Float32)
        .alias("loan_to_income"),
        (rev_bal / (annual_inc + 1.0))
        .clip(0.0, 20.0)
        .cast(pl.Float32)
        .alias("revolving_bal_to_income"),
        (
            pl.col("num_open_credit_lines").cast(pl.Float64)
            / pl.col("tot_num_credit_lines").cast(pl.Float64).clip(lower_bound=1.0)
        )
        .clip(0.0, 2.0)
        .cast(pl.Float32)
        .alias("open_to_total_lines"),
        annual_inc.log1p().cast(pl.Float32).alias("log1p_annual_income"),
        rev_bal.log1p().cast(pl.Float32).alias("log1p_revolving_bal"),
        (emp_len_norm.is_null() | (emp_len_norm == "n/a"))
        .cast(pl.Float32)
        .alias("emp_length_is_na"),
        (dti < 0.0).fill_null(False).cast(pl.Float32).alias("dti_is_negative"),
        (util > 100.0).fill_null(False).cast(pl.Float32).alias("used_credit_share_gt_100"),
        pl.col("bal_to_cred_lim").is_not_null().cast(pl.Float32).alias("has_bureau_post2015"),
        pl.col("mths_since_last_delinq").is_not_null().cast(pl.Float32).alias("has_delinq_history"),
        pl.col("mths_since_recent_bankcard_delinq")
        .is_not_null()
        .cast(pl.Float32)
        .alias("has_bankcard_delinq_history"),
        pl.col("mths_since_recent_revol_delinq")
        .is_not_null()
        .cast(pl.Float32)
        .alias("has_revol_delinq_history"),
        pl.col("mths_since_last_installment_acc_op")
        .is_not_null()
        .cast(pl.Float32)
        .alias("has_installment_acc_history"),
        (emp_title_norm != "").cast(pl.Float32).alias("has_emp_title"),
        emp_title_norm.alias(EMP_TITLE_NORM_COL),
        pl.col("home_ownership_status").cast(pl.String).str.strip_chars(),
        pl.col("verification_status").cast(pl.String).str.strip_chars(),
        pl.col("loan_purpose").cast(pl.String).str.strip_chars(),
        pl.col("addr_state").cast(pl.String).str.strip_chars(),
        pl.col("initial_list_status").cast(pl.String).str.strip_chars(),
        pl.col("disbursement_method").cast(pl.String).str.strip_chars(),
        pl.col("region_code").cast(pl.String).alias("region_code_cat"),
    ]
    if include_issue_year:
        exprs.append(pl.col("issue_date_year").cast(pl.Float32))

    return df.select(exprs)


class OriginationFeaturePipeline:
    """Pipeline de features con fit exclusivo en train y transform determinístico."""

    def __init__(
        self,
        *,
        mode: FeatureMode = "tree",
        include_issue_year: bool = True,
        min_category_frequency: float = 0.001,
    ) -> None:
        if mode not in ("tree", "linear"):
            raise ValueError(f"Modo de features no soportado: {mode}")
        self.mode: FeatureMode = mode
        self.include_issue_year = include_issue_year
        self.min_category_frequency = min_category_frequency

        self._emp_title_freq_df: pl.DataFrame | None = None
        self._ordinal_encoder: OrdinalEncoder | None = None
        self._num_imputer: SimpleImputer | None = None
        self._num_scaler: StandardScaler | None = None
        self._ohe: OneHotEncoder | None = None
        self._feature_names: tuple[str, ...] = ()
        self._categorical_indices: tuple[int, ...] = ()
        self._is_fitted = False

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        if self.include_issue_year:
            return (*BASE_NUMERIC_FEATURES, "issue_date_year")
        return BASE_NUMERIC_FEATURES

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _fit_emp_title_freq(self, base_df: pl.DataFrame) -> pl.DataFrame:
        return (
            base_df.filter(pl.col(EMP_TITLE_NORM_COL) != "")
            .group_by(EMP_TITLE_NORM_COL)
            .agg(pl.len().cast(pl.Float64).log1p().cast(pl.Float32).alias("emp_title_log_freq"))
        )

    def _attach_emp_title_freq(self, base_df: pl.DataFrame) -> pl.DataFrame:
        assert self._emp_title_freq_df is not None
        return base_df.join(
            self._emp_title_freq_df,
            on=EMP_TITLE_NORM_COL,
            how="left",
            maintain_order="left",
        ).with_columns(pl.col("emp_title_log_freq").fill_null(0.0).cast(pl.Float32))

    def _extract_cat_object_matrix(self, df: pl.DataFrame) -> np.ndarray:
        cols = [df[c].to_numpy() for c in CATEGORICAL_FEATURES]
        # Mantenemos dtype=object para aceptar categorías nulas o no vistas de forma uniforme.
        return np.column_stack(cols).astype(object, copy=False)

    def fit(self, df: pl.DataFrame) -> OriginationFeaturePipeline:
        """Ajusta frecuencias, imputadores y codificadores únicamente sobre train."""
        if df.height == 0:
            raise ValueError("No se puede ajustar OriginationFeaturePipeline con 0 filas.")

        base_df = _extract_deterministic_frame(df, include_issue_year=self.include_issue_year)
        self._emp_title_freq_df = self._fit_emp_title_freq(base_df)
        enriched = self._attach_emp_title_freq(base_df)

        num_cols = list(self.numeric_columns)
        x_num = enriched.select(num_cols).to_numpy().astype(np.float32, copy=False)
        x_cat = self._extract_cat_object_matrix(enriched)

        if self.mode == "tree":
            self._ordinal_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=np.nan,
                encoded_missing_value=np.nan,
                dtype=np.float32,
            )
            self._ordinal_encoder.fit(x_cat)
            self._feature_names = (*self.numeric_columns, *CATEGORICAL_FEATURES)
            n_num = len(self.numeric_columns)
            self._categorical_indices = tuple(range(n_num, n_num + len(CATEGORICAL_FEATURES)))
        else:
            self._num_imputer = SimpleImputer(strategy="median")
            x_num_imp = self._num_imputer.fit_transform(x_num)
            self._num_scaler = StandardScaler()
            self._num_scaler.fit(x_num_imp)

            min_freq: float | None = self.min_category_frequency if df.height >= 1000 else None
            self._ohe = OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=min_freq,
                sparse_output=True,
                dtype=np.float32,
            )
            self._ohe.fit(x_cat)
            ohe_names = tuple(str(n) for n in self._ohe.get_feature_names_out(CATEGORICAL_FEATURES))
            self._feature_names = (*self.numeric_columns, *ohe_names)
            self._categorical_indices = ()

        self._is_fitted = True
        return self

    def transform(self, df: pl.DataFrame) -> FeatureMatrix:
        """Aplica las transformaciones aprendidas en train sin modificar estado."""
        if not self._is_fitted:
            raise RuntimeError("OriginationFeaturePipeline debe ajustarse con fit() antes de usar.")

        base_df = _extract_deterministic_frame(df, include_issue_year=self.include_issue_year)
        funded_amnt = df["funded_amnt"].to_numpy().astype(np.float64, copy=False)

        if df.height == 0:
            empty: np.ndarray | sparse.csr_matrix = (
                np.empty((0, len(self._feature_names)), dtype=np.float32)
                if self.mode == "tree"
                else sparse.csr_matrix((0, len(self._feature_names)), dtype=np.float32)
            )
            return FeatureMatrix(
                matrix=empty,
                feature_names=self._feature_names,
                categorical_indices=self._categorical_indices,
                funded_amnt=funded_amnt,
            )

        enriched = self._attach_emp_title_freq(base_df)
        num_cols = list(self.numeric_columns)
        x_num = enriched.select(num_cols).to_numpy().astype(np.float32, copy=False)
        x_cat = self._extract_cat_object_matrix(enriched)

        if self.mode == "tree":
            assert self._ordinal_encoder is not None
            x_cat_enc = self._ordinal_encoder.transform(x_cat).astype(np.float32, copy=False)
            matrix: np.ndarray | sparse.csr_matrix = np.hstack((x_num, x_cat_enc))
        else:
            assert self._num_imputer is not None
            assert self._num_scaler is not None
            assert self._ohe is not None
            x_num_imp = self._num_imputer.transform(x_num)
            x_num_scaled = self._num_scaler.transform(x_num_imp).astype(np.float32, copy=False)
            x_cat_ohe = self._ohe.transform(x_cat)
            matrix = sparse.hstack(
                (sparse.csr_matrix(x_num_scaled), x_cat_ohe),
                format="csr",
                dtype=np.float32,
            )

        return FeatureMatrix(
            matrix=matrix,
            feature_names=self._feature_names,
            categorical_indices=self._categorical_indices,
            funded_amnt=funded_amnt,
        )

    def fit_transform(self, df: pl.DataFrame) -> FeatureMatrix:
        """Atajo seguro para ajustar y transformar sobre train."""
        return self.fit(df).transform(df)

    def transform_loans(self, loans: Sequence[OriginationLoan]) -> FeatureMatrix:
        """Transforma registros Pydantic individuales con paridad exacta respecto a Polars."""
        return self.transform(loans_to_origination_frame(loans))
