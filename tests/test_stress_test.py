"""Pruebas unitarias para el runner de stress-test multi-seed y multi-split."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import polars as pl

from credit_loss.config import (
    AppConfig,
    HistGBDTModelConfig,
    LinearModelConfig,
    ModelingConfig,
    PathsConfig,
    RegulatoryConfig,
    SplitConfig,
    StressTestConfig,
)
from credit_loss.evaluation import (
    StressScenario,
    build_stress_scenarios,
    format_stress_test_summary,
    run_stress_test,
    stress_results_to_frame,
)

DatasetFactory = Callable[[int, int], tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]]


def _make_test_config() -> AppConfig:
    return AppConfig(
        seed=42,
        paths=PathsConfig(
            raw_x=Path("data/raw/X.csv"),
            raw_target=Path("data/raw/target.csv"),
            interim_dir=Path("data/interim"),
            champion_dir=Path("models/champion"),
            mlflow_tracking_uri="sqlite:///mlflow.db",
        ),
        split=SplitConfig(strategy="stratified", test_size=0.25, sample_size=None),
        regulatory=RegulatoryConfig(
            max_underestimation_rate=0.10,
            require_strict_total_coverage=True,
        ),
        modeling=ModelingConfig(
            cv_folds=3,
            policy_profile="capital_optimal",
            model_family="linear_baseline",
            include_issue_year=True,
            linear=LinearModelConfig(pd_c=1.0, pd_max_iter=100, ridge_alpha=5.0),
            hist_gbdt=HistGBDTModelConfig(
                max_iter=15, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=10
            ),
        ),
        stress_test=StressTestConfig(
            seeds=(42, 7),
            strategies=("stratified", "random", "temporal"),
            include_issue_year_values=(True, False),
            sample_size=1000,
            full_data_strategies=("stratified", "temporal"),
        ),
    )


def test_build_stress_scenarios_modes() -> None:
    cfg = _make_test_config()
    matrix_sc = build_stress_scenarios(cfg, mode="matrix")
    full_sc = build_stress_scenarios(cfg, mode="full")
    all_sc = build_stress_scenarios(cfg, mode="all")

    assert len(matrix_sc) == 2 * 3 * 2
    assert len(full_sc) == 2
    assert len(all_sc) == len(matrix_sc) + len(full_sc)
    assert all(sc.sample_size == 1000 for sc in matrix_sc)
    assert all(sc.sample_size is None for sc in full_sc)


def test_run_stress_test_determinism_and_reporting(
    synthetic_ecl_dataset_factory: DatasetFactory,
) -> None:
    x_all, t_all, _ = synthetic_ecl_dataset_factory(300, 42)
    # Añadir issue_ym sintético determinístico para soportar split temporal.
    issue_ym = (x_all["issue_date_year"].cast(pl.Int32) * 100 + pl.lit(6, dtype=pl.Int32)).alias(
        "issue_ym"
    )
    t_with_ym = t_all.with_columns(issue_ym)

    cfg = _make_test_config()
    scenarios = [
        StressScenario(
            seed=42,
            strategy="stratified",
            include_issue_year=True,
            sample_size=240,
            policy_profile="capital_optimal",
            model_family="linear_baseline",
        ),
        StressScenario(
            seed=42,
            strategy="temporal",
            include_issue_year=False,
            sample_size=240,
            policy_profile="accuracy_optimal",
            model_family="linear_baseline",
        ),
    ]

    res_a = run_stress_test(x_all, t_with_ym, scenarios=scenarios, config=cfg)
    res_b = run_stress_test(x_all, t_with_ym, scenarios=scenarios, config=cfg)

    assert len(res_a) == 2
    assert res_a[0].test_report.ecl.ecl_estimated_total == (
        res_b[0].test_report.ecl.ecl_estimated_total
    )
    assert res_a[1].policy_name == "smooth_tail_ramp"

    frame = stress_results_to_frame(res_a)
    assert frame.height == 2
    assert "test_status" in frame.columns
    assert "fallback_triggered" in frame.columns

    summary = format_stress_test_summary(res_a)
    assert "Auditoría censura temporal" in summary
    assert "stratified" in summary
    assert "temporal" in summary
