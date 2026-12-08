"""Pruebas unitarias para métricas ECL, Puerta Regulatoria y CLI train."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from credit_loss.cli import main as cli_main
from credit_loss.config import DEFAULT_CONFIG_PATH, RegulatoryConfig
from credit_loss.data import ORIGINATION_PARQUET_NAME, TARGETS_PARQUET_NAME
from credit_loss.evaluation import (
    compute_ecl_metrics,
    evaluate_predictions,
    evaluate_regulatory_gate,
    format_evaluation_report,
)
from credit_loss.modeling import ECLPredictions

DatasetFactory = Callable[[int, int], tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]]


def test_compute_ecl_metrics_with_zero_ecl_rows_has_no_nan_or_inf() -> None:
    real = np.array([0.0, 0.0, 4.55e-13, 100.0, 300.0], dtype=np.float64)
    est = np.array([10.0, 5.0, 5.0, 120.0, 270.0], dtype=np.float64)

    metrics = compute_ecl_metrics(real, est)

    assert metrics.n_rows == 5
    assert metrics.n_positive_ecl == 2
    assert metrics.ecl_real_total == pytest.approx(400.0)
    assert metrics.ecl_estimated_total == pytest.approx(410.0)
    assert metrics.coverage_ratio == pytest.approx(410.0 / 400.0)
    assert metrics.total_gap_dollars == pytest.approx(10.0)
    assert metrics.underestimation_rate == pytest.approx(1.0 / 5.0)
    assert metrics.mae_ecl == pytest.approx((10 + 5 + 5 + 20 + 30) / 5.0)
    assert metrics.wape_ecl == pytest.approx(70.0 / 400.0)
    assert metrics.mape_ecl_defaults == pytest.approx((20 / 100 + 30 / 300) / 2.0)
    assert np.isfinite(metrics.mape_ecl_defaults)
    assert np.isfinite(metrics.wape_ecl)


@pytest.mark.parametrize(
    ("est_total", "under_rate", "expected_status", "expected_cov", "expected_under"),
    [
        (1000.01, 0.10, "PASS", True, True),
        (1000.00, 0.05, "DISQUALIFIED", False, True),  # igualdad exacta falla cobertura estricta >
        (999.99, 0.00, "DISQUALIFIED", False, True),
        (1200.00, 0.100001, "DISQUALIFIED", True, False),
        (900.00, 0.25, "DISQUALIFIED", False, False),
    ],
)
def test_regulatory_gate_exact_boundaries(
    est_total: float,
    under_rate: float,
    expected_status: str,
    expected_cov: bool,
    expected_under: bool,
) -> None:
    reg = RegulatoryConfig(max_underestimation_rate=0.10, require_strict_total_coverage=True)
    # Construimos un ECLMetrics sintético con las cantidades exactas de frontera.
    metrics = compute_ecl_metrics(np.array([1000.0]), np.array([est_total]))
    from dataclasses import replace

    boundary_metrics = replace(metrics, underestimation_rate=under_rate)
    gate = evaluate_regulatory_gate(boundary_metrics, reg)

    assert gate.status == expected_status
    assert gate.passes_total_coverage is expected_cov
    assert gate.passes_underestimation_rate is expected_under
    assert gate.passed is (expected_status == "PASS")
    if expected_status == "PASS":
        assert gate.reasons == ()
    else:
        assert len(gate.reasons) >= 1


def test_evaluate_predictions_and_format_report(
    synthetic_ecl_dataset_factory: DatasetFactory,
) -> None:
    _, targets_df, _ = synthetic_ecl_dataset_factory(60, 13)
    funded = targets_df["funded_amnt"].to_numpy()
    preds = ECLPredictions(
        pd=np.full(60, 0.25),
        ccf=np.full(60, 0.70),
        ead=funded * 0.70,
        lgd=np.full(60, 0.90),
        ecl_raw=funded * 0.25 * 0.70 * 0.90,
        ecl_conservative=funded * 0.25 * 0.70 * 0.90,
    )
    reg = RegulatoryConfig(max_underestimation_rate=0.10, require_strict_total_coverage=True)
    report = evaluate_predictions(targets_df, preds, reg)
    text = format_evaluation_report("TEST", report)

    assert "Puerta Regulatoria:" in text
    assert "ECL_real_total" in text
    assert "MAE(ECL_j)" in text


def test_cli_train_smoke_on_synthetic_parquets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    synthetic_ecl_dataset_factory: DatasetFactory,
) -> None:
    x_df, targets_df, _ = synthetic_ecl_dataset_factory(200, 42)
    interim_dir = tmp_path / "interim"
    interim_dir.mkdir()
    x_df.write_parquet(interim_dir / ORIGINATION_PARQUET_NAME)
    targets_df.write_parquet(interim_dir / TARGETS_PARQUET_NAME)

    cfg = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["paths"]["interim_dir"] = str(interim_dir)
    cfg["modeling"]["cv_folds"] = 2
    cfg["modeling"]["hist_gbdt"]["max_iter"] = 10
    cfg["modeling"]["hist_gbdt"]["min_samples_leaf"] = 5
    cfg["modeling"]["hist_gbdt"]["early_stopping"] = False
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    cli_main(["train", "--config", str(cfg_path), "--compare-baseline", "--no-track"])
    captured = capsys.readouterr().out

    assert "Familia: linear_baseline" in captured
    assert "Familia: hist_gbdt" in captured
    assert "Puerta Regulatoria:" in captured
