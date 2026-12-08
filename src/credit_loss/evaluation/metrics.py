"""Métricas determinísticas por componente (PD, CCF, EAD, LGD) y de cartera ECL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)

from credit_loss.data.schema import TARGET_COLUMN
from credit_loss.modeling.ecl_system import ECLPredictions


@dataclass(frozen=True, slots=True)
class ComponentMetrics:
    """Métricas de desempeño de los estimadores individuales PD, CCF/EAD y LGD."""

    n_rows: int
    n_defaults_eval: int
    pd_roc_auc: float
    pd_pr_auc: float
    pd_brier: float
    pd_log_loss: float
    ccf_mae: float
    ccf_rmse: float
    ead_mae: float
    lgd_mae: float
    lgd_rmse: float


@dataclass(frozen=True, slots=True)
class ECLMetrics:
    """Métricas de cartera e individuales del reto ECL."""

    n_rows: int
    n_positive_ecl: int
    ecl_real_total: float
    ecl_estimated_total: float
    coverage_ratio: float
    total_gap_dollars: float
    underestimation_rate: float
    mae_ecl: float
    wape_ecl: float
    mape_ecl_defaults: float
    mae_ecl_defaults: float
    mape_min_ecl: float = 1.0


def compute_component_metrics(
    targets: pl.DataFrame,
    predictions: ECLPredictions,
) -> ComponentMetrics:
    """Evalúa PD sobre toda la cartera y CCF/EAD/LGD sobre defaults con EAD_real > 0."""
    y = targets[TARGET_COLUMN].to_numpy().astype(np.int8, copy=False)
    funded = targets["funded_amnt"].to_numpy().astype(np.float64, copy=False)
    ead_real = targets["ead_real"].to_numpy().astype(np.float64, copy=False)
    lgd_real = targets["lgd_real"].to_numpy().astype(np.float64, copy=False)

    if y.size != predictions.n_rows:
        raise ValueError(
            f"Longitud incompatible entre targets ({y.size}) y predicciones ({predictions.n_rows})."
        )
    if y.size == 0:
        raise ValueError("No se pueden calcular métricas sobre 0 filas.")

    pd_safe = np.clip(predictions.pd, 1e-7, 1.0 - 1e-7)
    has_both_classes = bool(np.any(y == 0) and np.any(y == 1))
    pd_roc_auc = float(roc_auc_score(y, predictions.pd)) if has_both_classes else float("nan")
    pd_pr_auc = (
        float(average_precision_score(y, predictions.pd)) if has_both_classes else float("nan")
    )
    pd_brier = float(brier_score_loss(y, predictions.pd))
    pd_logloss = float(log_loss(y, pd_safe, labels=[0, 1]))

    def_mask = (y == 1) & (ead_real > 0.0) & (funded > 0.0)
    n_def = int(np.sum(def_mask))
    if n_def > 0:
        ccf_real = np.clip(ead_real[def_mask] / funded[def_mask], 0.0, 1.0)
        ccf_pred = predictions.ccf[def_mask]
        ead_pred = predictions.ead[def_mask]
        lgd_pred = predictions.lgd[def_mask]
        ccf_mae = float(mean_absolute_error(ccf_real, ccf_pred))
        ccf_rmse = float(root_mean_squared_error(ccf_real, ccf_pred))
        ead_mae = float(mean_absolute_error(ead_real[def_mask], ead_pred))
        lgd_mae = float(mean_absolute_error(lgd_real[def_mask], lgd_pred))
        lgd_rmse = float(root_mean_squared_error(lgd_real[def_mask], lgd_pred))
    else:
        ccf_mae = ccf_rmse = ead_mae = lgd_mae = lgd_rmse = 0.0

    return ComponentMetrics(
        n_rows=int(y.size),
        n_defaults_eval=n_def,
        pd_roc_auc=pd_roc_auc,
        pd_pr_auc=pd_pr_auc,
        pd_brier=pd_brier,
        pd_log_loss=pd_logloss,
        ccf_mae=ccf_mae,
        ccf_rmse=ccf_rmse,
        ead_mae=ead_mae,
        lgd_mae=lgd_mae,
        lgd_rmse=lgd_rmse,
    )


def compute_ecl_metrics(
    ecl_real: np.ndarray,
    ecl_estimated: np.ndarray,
    *,
    mape_min_ecl: float = 1.0,
) -> ECLMetrics:
    """Calcula métricas ECL evitando divisiones por cero o ruido IEEE-754 (~1e-13)."""
    real = np.asarray(ecl_real, dtype=np.float64)
    est = np.asarray(ecl_estimated, dtype=np.float64)
    if real.shape != est.shape:
        raise ValueError(f"Formas incompatibles: real={real.shape}, est={est.shape}")
    if real.size == 0:
        raise ValueError("No se pueden calcular métricas ECL sobre 0 filas.")
    if mape_min_ecl <= 0.0:
        raise ValueError(f"mape_min_ecl debe ser > 0; recibido={mape_min_ecl}")

    real_total = float(np.sum(real))
    est_total = float(np.sum(est))
    coverage = est_total / real_total if real_total > 0.0 else float("inf")
    gap = est_total - real_total

    abs_err = np.abs(est - real)
    mae_ecl = float(np.mean(abs_err))
    wape_ecl = float(np.sum(abs_err) / real_total) if real_total > 0.0 else 0.0
    underestimation_rate = float(np.mean(est < real))

    # Umbral monetario mínimo (por defecto $1) para filtrar residuos IEEE-754 de resta exacta.
    pos_mask = real >= mape_min_ecl
    n_pos = int(np.sum(pos_mask))
    if n_pos > 0:
        mape_defaults = float(np.mean(abs_err[pos_mask] / real[pos_mask]))
        mae_defaults = float(np.mean(abs_err[pos_mask]))
    else:
        mape_defaults = 0.0
        mae_defaults = 0.0

    return ECLMetrics(
        n_rows=int(real.size),
        n_positive_ecl=n_pos,
        ecl_real_total=real_total,
        ecl_estimated_total=est_total,
        coverage_ratio=coverage,
        total_gap_dollars=gap,
        underestimation_rate=underestimation_rate,
        mae_ecl=mae_ecl,
        wape_ecl=wape_ecl,
        mape_ecl_defaults=mape_defaults,
        mae_ecl_defaults=mae_defaults,
        mape_min_ecl=mape_min_ecl,
    )
