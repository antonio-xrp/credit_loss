"""Componentes desacoplados del sistema ECL: PD, CCF, LGD y política conservadora."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from credit_loss.config import HistGBDTModelConfig, LinearModelConfig
from credit_loss.modeling.features import FeatureMatrix


@runtime_checkable
class PDModel(Protocol):
    """Estimador calibrable de probabilidad de default PD ∈ [0, 1]."""

    def fit(self, features: FeatureMatrix, y: np.ndarray) -> PDModel: ...

    def predict_pd(self, features: FeatureMatrix) -> np.ndarray: ...


@runtime_checkable
class CCFModel(Protocol):
    """Estimador condicional de Credit Conversion Factor CCF ∈ [0, 1]."""

    def fit(self, features: FeatureMatrix, ccf: np.ndarray) -> CCFModel: ...

    def predict_ccf(self, features: FeatureMatrix) -> np.ndarray: ...


@runtime_checkable
class LGDModel(Protocol):
    """Estimador condicional de Loss Given Default LGD ∈ [0, 1]."""

    def fit(self, features: FeatureMatrix, lgd: np.ndarray) -> LGDModel: ...

    def predict_lgd(self, features: FeatureMatrix) -> np.ndarray: ...


@runtime_checkable
class ConservativePolicy(Protocol):
    """Política conservadora ajustada sobre OOF para transformar componentes a ECL."""

    @property
    def name(self) -> str: ...

    def fit(
        self,
        *,
        pd_oof: np.ndarray,
        lgd_oof: np.ndarray,
        ead_oof: np.ndarray,
        ecl_real: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> ConservativePolicy: ...

    def apply(
        self,
        *,
        pd: np.ndarray,
        lgd: np.ndarray,
        ead: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> np.ndarray: ...


class IdentityPolicy:
    """Política identidad (ECL_raw = PD × LGD × EAD) para diagnóstico base de Fase 2."""

    @property
    def name(self) -> str:
        return "identity"

    def fit(
        self,
        *,
        pd_oof: np.ndarray,
        lgd_oof: np.ndarray,
        ead_oof: np.ndarray,
        ecl_real: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> IdentityPolicy:
        del pd_oof, lgd_oof, ead_oof, ecl_real, funded_amnt
        return self

    def apply(
        self,
        *,
        pd: np.ndarray,
        lgd: np.ndarray,
        ead: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> np.ndarray:
        del funded_amnt
        return (
            np.asarray(pd, dtype=np.float64)
            * np.asarray(lgd, dtype=np.float64)
            * np.asarray(ead, dtype=np.float64)
        )


class LinearPDModel:
    """Baseline lineal de PD usando LogisticRegression (lbfgs, sklearn 1.9)."""

    def __init__(self, *, config: LinearModelConfig, seed: int) -> None:
        self._estimator = LogisticRegression(
            C=config.pd_c,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=config.pd_max_iter,
            random_state=seed,
        )

    def fit(self, features: FeatureMatrix, y: np.ndarray) -> LinearPDModel:
        self._estimator.fit(features.matrix, y)
        return self

    def predict_pd(self, features: FeatureMatrix) -> np.ndarray:
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        probs = self._estimator.predict_proba(features.matrix)[:, 1]
        return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)


class LinearCCFModel:
    """Baseline lineal de CCF condicional a default usando Ridge."""

    def __init__(self, *, config: LinearModelConfig, seed: int) -> None:
        self._estimator = Ridge(alpha=config.ridge_alpha, random_state=seed)

    def fit(self, features: FeatureMatrix, ccf: np.ndarray) -> LinearCCFModel:
        self._estimator.fit(features.matrix, ccf)
        return self

    def predict_ccf(self, features: FeatureMatrix) -> np.ndarray:
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        preds = self._estimator.predict(features.matrix)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)


class LinearLGDModel:
    """Baseline lineal de LGD condicional a default usando Ridge."""

    def __init__(self, *, config: LinearModelConfig, seed: int) -> None:
        self._estimator = Ridge(alpha=config.ridge_alpha, random_state=seed)

    def fit(self, features: FeatureMatrix, lgd: np.ndarray) -> LinearLGDModel:
        self._estimator.fit(features.matrix, lgd)
        return self

    def predict_lgd(self, features: FeatureMatrix) -> np.ndarray:
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        preds = self._estimator.predict(features.matrix)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)


class HistGBDTPDModel:
    """Modelo GBDT de PD con soporte nativo de NaN y categóricas (scikit-learn)."""

    def __init__(self, *, config: HistGBDTModelConfig, seed: int) -> None:
        self._config = config
        self._seed = seed
        self._estimator: HistGradientBoostingClassifier | None = None

    def fit(self, features: FeatureMatrix, y: np.ndarray) -> HistGBDTPDModel:
        cat_idx = list(features.categorical_indices) if features.categorical_indices else None
        self._estimator = HistGradientBoostingClassifier(
            max_iter=self._config.max_iter,
            learning_rate=self._config.learning_rate,
            max_leaf_nodes=self._config.max_leaf_nodes,
            min_samples_leaf=self._config.min_samples_leaf,
            l2_regularization=self._config.l2_regularization,
            early_stopping=self._config.early_stopping,
            categorical_features=cat_idx,
            random_state=self._seed,
        )
        self._estimator.fit(features.matrix, y)
        return self

    def predict_pd(self, features: FeatureMatrix) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("HistGBDTPDModel debe ajustarse antes de predecir.")
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        probs = self._estimator.predict_proba(features.matrix)[:, 1]
        return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)


class HistGBDTCCFModel:
    """Modelo GBDT de CCF condicional a default con soporte nativo de NaN y categóricas."""

    def __init__(self, *, config: HistGBDTModelConfig, seed: int) -> None:
        self._config = config
        self._seed = seed
        self._estimator: HistGradientBoostingRegressor | None = None

    def fit(self, features: FeatureMatrix, ccf: np.ndarray) -> HistGBDTCCFModel:
        cat_idx = list(features.categorical_indices) if features.categorical_indices else None
        self._estimator = HistGradientBoostingRegressor(
            max_iter=self._config.max_iter,
            learning_rate=self._config.learning_rate,
            max_leaf_nodes=self._config.max_leaf_nodes,
            min_samples_leaf=self._config.min_samples_leaf,
            l2_regularization=self._config.l2_regularization,
            early_stopping=self._config.early_stopping,
            categorical_features=cat_idx,
            random_state=self._seed,
        )
        self._estimator.fit(features.matrix, ccf)
        return self

    def predict_ccf(self, features: FeatureMatrix) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("HistGBDTCCFModel debe ajustarse antes de predecir.")
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        preds = self._estimator.predict(features.matrix)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)


class HistGBDTLGDModel:
    """Modelo GBDT de LGD condicional a default con soporte nativo de NaN y categóricas."""

    def __init__(self, *, config: HistGBDTModelConfig, seed: int) -> None:
        self._config = config
        self._seed = seed
        self._estimator: HistGradientBoostingRegressor | None = None

    def fit(self, features: FeatureMatrix, lgd: np.ndarray) -> HistGBDTLGDModel:
        cat_idx = list(features.categorical_indices) if features.categorical_indices else None
        self._estimator = HistGradientBoostingRegressor(
            max_iter=self._config.max_iter,
            learning_rate=self._config.learning_rate,
            max_leaf_nodes=self._config.max_leaf_nodes,
            min_samples_leaf=self._config.min_samples_leaf,
            l2_regularization=self._config.l2_regularization,
            early_stopping=self._config.early_stopping,
            categorical_features=cat_idx,
            random_state=self._seed,
        )
        self._estimator.fit(features.matrix, lgd)
        return self

    def predict_lgd(self, features: FeatureMatrix) -> np.ndarray:
        if self._estimator is None:
            raise RuntimeError("HistGBDTLGDModel debe ajustarse antes de predecir.")
        if features.funded_amnt.size == 0:
            return np.empty(0, dtype=np.float64)
        preds = self._estimator.predict(features.matrix)
        return np.clip(np.asarray(preds, dtype=np.float64), 0.0, 1.0)
