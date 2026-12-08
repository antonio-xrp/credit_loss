"""Sistema compuesto ECLSystem (PD, CCF->EAD, LGD y ConservativePolicy) con CV OOF."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.model_selection import StratifiedKFold

from credit_loss.config import ModelFamily, ModelingConfig, PolicyProfile
from credit_loss.data.schema import (
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    OriginationLoan,
    assert_no_leakage_columns,
)
from credit_loss.modeling.calibration import build_conservative_policy
from credit_loss.modeling.components import (
    CCFModel,
    ConservativePolicy,
    HistGBDTCCFModel,
    HistGBDTLGDModel,
    HistGBDTPDModel,
    LGDModel,
    LinearCCFModel,
    LinearLGDModel,
    LinearPDModel,
    PDModel,
)
from credit_loss.modeling.features import (
    FeatureMatrix,
    FeatureMode,
    OriginationFeaturePipeline,
)

REQUIRED_FIT_TARGET_COLUMNS: tuple[str, ...] = (
    TARGET_COLUMN,
    "funded_amnt",
    "ead_real",
    "lgd_real",
    "ecl_real",
)


@dataclass(frozen=True, slots=True)
class ECLPredictions:
    """Predicciones desagregadas y acotadas financieramente para una cartera."""

    pd: np.ndarray
    ccf: np.ndarray
    ead: np.ndarray
    lgd: np.ndarray
    ecl_raw: np.ndarray
    ecl_conservative: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.pd.size)


def _slice_features(features: FeatureMatrix, mask: np.ndarray) -> FeatureMatrix:
    return FeatureMatrix(
        matrix=features.matrix[mask],
        feature_names=features.feature_names,
        categorical_indices=features.categorical_indices,
        funded_amnt=features.funded_amnt[mask],
    )


def _validate_alignment(x_df: pl.DataFrame, targets_df: pl.DataFrame) -> None:
    assert_no_leakage_columns(x_df.columns)
    if x_df.height != targets_df.height:
        raise ValueError(
            f"Desalineación entre features ({x_df.height}) y targets ({targets_df.height})."
        )
    missing = sorted(set(REQUIRED_FIT_TARGET_COLUMNS) - set(targets_df.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas en targets_train: {missing}")

    if ROW_ID_COLUMN in x_df.columns and ROW_ID_COLUMN in targets_df.columns:
        x_ids = x_df[ROW_ID_COLUMN].to_numpy()
        t_ids = targets_df[ROW_ID_COLUMN].to_numpy()
        if not np.array_equal(x_ids, t_ids):
            raise ValueError("row_id no está alineado entre X_train y targets_train.")


def _build_predictions(
    *,
    pd_vals: np.ndarray,
    ccf_vals: np.ndarray,
    lgd_vals: np.ndarray,
    funded_amnt: np.ndarray,
    policy: ConservativePolicy,
) -> ECLPredictions:
    pd_clip = np.clip(np.asarray(pd_vals, dtype=np.float64), 0.0, 1.0)
    ccf_clip = np.clip(np.asarray(ccf_vals, dtype=np.float64), 0.0, 1.0)
    lgd_clip = np.clip(np.asarray(lgd_vals, dtype=np.float64), 0.0, 1.0)
    funded = np.asarray(funded_amnt, dtype=np.float64)
    ead_clip = np.clip(ccf_clip * funded, 0.0, funded)
    ecl_raw = pd_clip * lgd_clip * ead_clip
    ecl_cons = np.clip(
        np.asarray(
            policy.apply(
                pd=pd_clip,
                lgd=lgd_clip,
                ead=ead_clip,
                funded_amnt=funded,
            ),
            dtype=np.float64,
        ),
        0.0,
        None,
    )
    return ECLPredictions(
        pd=pd_clip,
        ccf=ccf_clip,
        ead=ead_clip,
        lgd=lgd_clip,
        ecl_raw=ecl_raw,
        ecl_conservative=ecl_cons,
    )


class ECLSystem:
    """Orquestador desacoplado de PD, CCF->EAD, LGD y política conservadora."""

    def __init__(
        self,
        *,
        seed: int,
        modeling: ModelingConfig,
        model_family: ModelFamily | None = None,
        include_issue_year: bool | None = None,
        policy_profile: PolicyProfile | None = None,
        policy: ConservativePolicy | None = None,
    ) -> None:
        self.seed = seed
        self.modeling = modeling
        self.model_family: ModelFamily = model_family or modeling.model_family
        self.include_issue_year: bool = (
            modeling.include_issue_year if include_issue_year is None else include_issue_year
        )
        self.policy_profile: PolicyProfile = policy_profile or modeling.policy_profile
        self.policy: ConservativePolicy = (
            policy
            if policy is not None
            else build_conservative_policy(modeling, profile=self.policy_profile)
        )

        self.feature_pipeline: OriginationFeaturePipeline | None = None
        self.pd_model: PDModel | None = None
        self.ccf_model: CCFModel | None = None
        self.lgd_model: LGDModel | None = None
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def _feature_mode(self) -> FeatureMode:
        return "tree" if self.model_family == "hist_gbdt" else "linear"

    def _make_feature_pipeline(self) -> OriginationFeaturePipeline:
        return OriginationFeaturePipeline(
            mode=self._feature_mode(),
            include_issue_year=self.include_issue_year,
            min_category_frequency=self.modeling.linear.min_category_frequency,
        )

    def _make_components(self, *, seed: int) -> tuple[PDModel, CCFModel, LGDModel]:
        if self.model_family == "hist_gbdt":
            cfg = self.modeling.hist_gbdt
            return (
                HistGBDTPDModel(config=cfg, seed=seed),
                HistGBDTCCFModel(config=cfg, seed=seed),
                HistGBDTLGDModel(config=cfg, seed=seed),
            )
        cfg_lin = self.modeling.linear
        return (
            LinearPDModel(config=cfg_lin, seed=seed),
            LinearCCFModel(config=cfg_lin, seed=seed),
            LinearLGDModel(config=cfg_lin, seed=seed),
        )

    def _fit_component_bundle(
        self,
        x_df: pl.DataFrame,
        y: np.ndarray,
        ead_real: np.ndarray,
        lgd_real: np.ndarray,
        funded_amnt: np.ndarray,
        *,
        seed: int,
    ) -> tuple[OriginationFeaturePipeline, PDModel, CCFModel, LGDModel]:
        feat_pipe = self._make_feature_pipeline()
        x_feat = feat_pipe.fit_transform(x_df)

        pd_model, ccf_model, lgd_model = self._make_components(seed=seed)
        pd_model.fit(x_feat, y)

        # CCF y LGD se entrenan solo en defaults con exposición positiva (evita división por 0).
        def_mask = (y == 1) & (ead_real > 0.0) & (funded_amnt > 0.0)
        if not np.any(def_mask):
            raise ValueError("No existen defaults con EAD_real > 0 para ajustar CCF y LGD.")

        x_def = _slice_features(x_feat, def_mask)
        ccf_target = np.clip(ead_real[def_mask] / funded_amnt[def_mask], 0.0, 1.0)
        lgd_target = np.clip(lgd_real[def_mask], 0.0, 1.0)

        ccf_model.fit(x_def, ccf_target)
        lgd_model.fit(x_def, lgd_target)
        return feat_pipe, pd_model, ccf_model, lgd_model

    def fit_with_oof(
        self,
        x_train: pl.DataFrame,
        targets_train: pl.DataFrame,
    ) -> ECLPredictions:
        """Ejecuta CV OOF determinístico en train (sin fuga) y reentrena sobre 100% de train."""
        _validate_alignment(x_train, targets_train)

        n_rows = x_train.height
        y = targets_train[TARGET_COLUMN].to_numpy().astype(np.int8, copy=False)
        funded = targets_train["funded_amnt"].to_numpy().astype(np.float64, copy=False)
        ead_real = targets_train["ead_real"].to_numpy().astype(np.float64, copy=False)
        lgd_real = targets_train["lgd_real"].to_numpy().astype(np.float64, copy=False)
        ecl_real = targets_train["ecl_real"].to_numpy().astype(np.float64, copy=False)

        oof_pd = np.empty(n_rows, dtype=np.float64)
        oof_ccf = np.empty(n_rows, dtype=np.float64)
        oof_lgd = np.empty(n_rows, dtype=np.float64)

        skf = StratifiedKFold(
            n_splits=self.modeling.cv_folds,
            shuffle=True,
            random_state=self.seed,
        )
        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n_rows, dtype=np.int8), y)):
            fold_seed = self.seed + fold_idx + 1
            x_fold_tr = x_train[tr_idx]
            x_fold_va = x_train[va_idx]

            feat_pipe, pd_m, ccf_m, lgd_m = self._fit_component_bundle(
                x_fold_tr,
                y[tr_idx],
                ead_real[tr_idx],
                lgd_real[tr_idx],
                funded[tr_idx],
                seed=fold_seed,
            )
            x_va_feat = feat_pipe.transform(x_fold_va)
            oof_pd[va_idx] = pd_m.predict_pd(x_va_feat)
            oof_ccf[va_idx] = ccf_m.predict_ccf(x_va_feat)
            oof_lgd[va_idx] = lgd_m.predict_lgd(x_va_feat)

        oof_ead = np.clip(oof_ccf * funded, 0.0, funded)
        self.policy.fit(
            pd_oof=np.clip(oof_pd, 0.0, 1.0),
            lgd_oof=np.clip(oof_lgd, 0.0, 1.0),
            ead_oof=oof_ead,
            ecl_real=ecl_real,
            funded_amnt=funded,
        )
        oof_preds = _build_predictions(
            pd_vals=oof_pd,
            ccf_vals=oof_ccf,
            lgd_vals=oof_lgd,
            funded_amnt=funded,
            policy=self.policy,
        )

        # Reentrenamiento final sobre el 100% de train con la semilla raíz.
        (
            self.feature_pipeline,
            self.pd_model,
            self.ccf_model,
            self.lgd_model,
        ) = self._fit_component_bundle(
            x_train,
            y,
            ead_real,
            lgd_real,
            funded,
            seed=self.seed,
        )
        self._is_fitted = True
        return oof_preds

    def _predict_from_features(self, features: FeatureMatrix) -> ECLPredictions:
        if (
            not self._is_fitted
            or self.pd_model is None
            or self.ccf_model is None
            or self.lgd_model is None
        ):
            raise RuntimeError("ECLSystem debe ajustarse con fit_with_oof() antes de predecir.")
        return _build_predictions(
            pd_vals=self.pd_model.predict_pd(features),
            ccf_vals=self.ccf_model.predict_ccf(features),
            lgd_vals=self.lgd_model.predict_lgd(features),
            funded_amnt=features.funded_amnt,
            policy=self.policy,
        )

    def predict(self, x_df: pl.DataFrame) -> ECLPredictions:
        """Predice PD, CCF, EAD, LGD, ECL_raw y ECL_conservative para un DataFrame Polars."""
        if not self._is_fitted or self.feature_pipeline is None:
            raise RuntimeError("ECLSystem debe ajustarse con fit_with_oof() antes de predecir.")
        return self._predict_from_features(self.feature_pipeline.transform(x_df))

    def predict_loans(self, loans: Sequence[OriginationLoan]) -> ECLPredictions:
        """Predice para préstamos Pydantic individuales garantizando paridad train/serve."""
        if not self._is_fitted or self.feature_pipeline is None:
            raise RuntimeError("ECLSystem debe ajustarse con fit_with_oof() antes de predecir.")
        return self._predict_from_features(self.feature_pipeline.transform_loans(loans))
