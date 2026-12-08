"""Runner determinístico de stress-test multi-seed y multi-split con auditoría temporal."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from credit_loss.config import AppConfig, ModelFamily, PolicyProfile, SplitStrategy
from credit_loss.data.schema import ROW_ID_COLUMN
from credit_loss.data.splits import build_split
from credit_loss.evaluation import EvaluationReport, evaluate_predictions
from credit_loss.modeling import ECLSystem

StressMode = Literal["all", "matrix", "full"]


@dataclass(frozen=True, slots=True)
class StressScenario:
    """Escenario individual de evaluación en la matriz de stress-test."""

    seed: int
    strategy: SplitStrategy
    include_issue_year: bool
    sample_size: int | None
    policy_profile: PolicyProfile
    model_family: ModelFamily

    @property
    def scope(self) -> str:
        return "full" if self.sample_size is None else f"n={self.sample_size:,}"


@dataclass(frozen=True, slots=True)
class StressScenarioResult:
    """Resultado completo de OOF y TEST para un escenario de stress-test."""

    scenario: StressScenario
    n_train: int
    n_test: int
    elapsed_seconds: float
    oof_report: EvaluationReport
    test_report: EvaluationReport
    policy_name: str
    fallback_triggered: bool

    @property
    def passed(self) -> bool:
        return self.test_report.gate.passed


def build_stress_scenarios(
    config: AppConfig,
    *,
    mode: StressMode = "all",
    policy_profile: PolicyProfile | None = None,
    model_family: ModelFamily | None = None,
    sample_size_override: int | None = None,
) -> list[StressScenario]:
    """Construye la lista ordenada y sin duplicados de escenarios de stress-test."""
    eff_profile: PolicyProfile = policy_profile or config.modeling.policy_profile
    eff_family: ModelFamily = model_family or config.modeling.model_family
    st = config.stress_test

    scenarios: list[StressScenario] = []
    if mode in ("all", "matrix"):
        eff_sample = sample_size_override if sample_size_override is not None else st.sample_size
        for strategy in st.strategies:
            for seed in st.seeds:
                for inc_year in st.include_issue_year_values:
                    scenarios.append(
                        StressScenario(
                            seed=seed,
                            strategy=strategy,
                            include_issue_year=inc_year,
                            sample_size=eff_sample,
                            policy_profile=eff_profile,
                            model_family=eff_family,
                        )
                    )

    if mode in ("all", "full"):
        for strategy in st.full_data_strategies:
            scenarios.append(
                StressScenario(
                    seed=config.seed,
                    strategy=strategy,
                    include_issue_year=config.modeling.include_issue_year,
                    sample_size=None,
                    policy_profile=eff_profile,
                    model_family=eff_family,
                )
            )

    # Deduplicar preservando orden determinístico.
    seen: set[StressScenario] = set()
    unique: list[StressScenario] = []
    for sc in scenarios:
        if sc not in seen:
            seen.add(sc)
            unique.append(sc)
    return unique


def run_stress_test(
    x_all: pl.DataFrame,
    targets_all: pl.DataFrame,
    *,
    scenarios: Sequence[StressScenario],
    config: AppConfig,
) -> list[StressScenarioResult]:
    """Ejecuta escenarios de stress-test aislando test en cada corrida."""
    results: list[StressScenarioResult] = []
    for sc in scenarios:
        t0 = time.perf_counter()
        split = build_split(
            targets_all,
            seed=sc.seed,
            strategy=sc.strategy,
            test_size=config.split.test_size,
            sample_size=sc.sample_size,
        )
        train_ids = split.train_ids.to_frame()
        test_ids = split.test_ids.to_frame()

        x_train = x_all.join(train_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)
        y_train = targets_all.join(train_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)
        x_test = x_all.join(test_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)
        y_test = targets_all.join(test_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)

        system = ECLSystem(
            seed=sc.seed,
            modeling=config.modeling,
            model_family=sc.model_family,
            include_issue_year=sc.include_issue_year,
            policy_profile=sc.policy_profile,
        )
        oof_preds = system.fit_with_oof(x_train, y_train)
        test_preds = system.predict(x_test)
        elapsed = time.perf_counter() - t0

        oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
        test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
        summary = getattr(system.policy, "summary", None)
        fallback = bool(summary.fallback_triggered) if summary is not None else False

        results.append(
            StressScenarioResult(
                scenario=sc,
                n_train=x_train.height,
                n_test=x_test.height,
                elapsed_seconds=elapsed,
                oof_report=oof_report,
                test_report=test_report,
                policy_name=system.policy.name,
                fallback_triggered=fallback,
            )
        )
    return results


def stress_results_to_frame(results: Sequence[StressScenarioResult]) -> pl.DataFrame:
    """Convierte los resultados del stress-test a un DataFrame Polars auditable."""
    rows: list[dict[str, object]] = []
    for r in results:
        sc = r.scenario
        te_ecl = r.test_report.ecl
        te_cmp = r.test_report.component
        oof_ecl = r.oof_report.ecl
        rows.append(
            {
                "scope": sc.scope,
                "seed": sc.seed,
                "strategy": sc.strategy,
                "include_issue_year": sc.include_issue_year,
                "model_family": sc.model_family,
                "policy_profile": sc.policy_profile,
                "policy_name": r.policy_name,
                "n_train": r.n_train,
                "n_test": r.n_test,
                "oof_status": r.oof_report.gate.status,
                "test_status": r.test_report.gate.status,
                "oof_coverage": oof_ecl.coverage_ratio,
                "oof_under_rate": oof_ecl.underestimation_rate,
                "test_ecl_real_total": te_ecl.ecl_real_total,
                "test_ecl_est_total": te_ecl.ecl_estimated_total,
                "test_coverage": te_ecl.coverage_ratio,
                "test_under_rate": te_ecl.underestimation_rate,
                "test_mae": te_ecl.mae_ecl,
                "test_wape": te_ecl.wape_ecl,
                "test_mape_defaults": te_ecl.mape_ecl_defaults,
                "test_pd_auc": te_cmp.pd_roc_auc,
                "fallback_triggered": r.fallback_triggered,
                "elapsed_seconds": r.elapsed_seconds,
                "reasons": "; ".join(r.test_report.gate.reasons),
            }
        )
    return pl.DataFrame(rows)


def format_stress_test_summary(results: Sequence[StressScenarioResult]) -> str:
    """Formatea tabla detallada, agregado por split y auditoría de sobrecosto temporal."""
    if not results:
        return "Stress-test sin escenarios ejecutados."

    lines = [
        "=== Reporte Stress-Test Multi-Seed / Multi-Split ===",
        (
            f"{'Scope':10s} {'Seed':>4s} {'Split':10s} {'Yr':3s} | {'TEST':12s} "
            f"| {'Cov(x)':>7s} | {'Under':>6s} | {'MAE($)':>8s} | {'MAPE_d':>7s} "
            f"| {'AUC':>6s} | {'t(s)':>5s}"
        ),
    ]
    for r in results:
        sc = r.scenario
        e = r.test_report.ecl
        c = r.test_report.component
        yr_lbl = "on" if sc.include_issue_year else "off"
        lines.append(
            f"{sc.scope:10s} {sc.seed:4d} {sc.strategy:10s} {yr_lbl:3s} "
            f"| {r.test_report.gate.status:12s} | {e.coverage_ratio:7.4f} "
            f"| {e.underestimation_rate:6.2%} | {e.mae_ecl:8.2f} "
            f"| {e.mape_ecl_defaults:7.2%} | {c.pd_roc_auc:6.4f} | {r.elapsed_seconds:5.1f}"
        )
        if r.test_report.gate.reasons:
            lines.append(f"  -> Descarte: {'; '.join(r.test_report.gate.reasons)}")

    n_total = len(results)
    n_pass = sum(1 for r in results if r.passed)
    lines.append(f"\nResumen global: {n_pass}/{n_total} escenarios PASS ({n_pass / n_total:.1%})")

    for strategy in ("stratified", "random", "temporal"):
        sub = [r for r in results if r.scenario.strategy == strategy]
        if not sub:
            continue
        p_cnt = sum(1 for r in sub if r.passed)
        covs = [r.test_report.ecl.coverage_ratio for r in sub]
        unds = [r.test_report.ecl.underestimation_rate for r in sub]
        maes = [r.test_report.ecl.mae_ecl for r in sub]
        lines.append(
            f"  {strategy:10s}: {p_cnt}/{len(sub)} PASS | cov=[{min(covs):.2f}x, {max(covs):.2f}x] "
            f"| under_max={max(unds):.2%} | MAE_mean=${float(np.mean(maes)):,.2f}"
        )

    strat_res = [r for r in results if r.scenario.strategy == "stratified"]
    temp_res = [r for r in results if r.scenario.strategy == "temporal"]
    if strat_res and temp_res:
        strat_cov = float(np.mean([r.test_report.ecl.coverage_ratio for r in strat_res]))
        temp_cov = float(np.mean([r.test_report.ecl.coverage_ratio for r in temp_res]))
        temp_on = [r for r in temp_res if r.scenario.include_issue_year]
        temp_off = [r for r in temp_res if not r.scenario.include_issue_year]
        lines.append(
            f"\nAuditoría censura temporal (2017-2018): cobertura media temporal={temp_cov:.2f}x "
            f"vs stratified={strat_cov:.2f}x (sobrecosto={temp_cov - strat_cov:+.2f}x)."
        )
        if temp_on and temp_off:
            cov_on = float(np.mean([r.test_report.ecl.coverage_ratio for r in temp_on]))
            cov_off = float(np.mean([r.test_report.ecl.coverage_ratio for r in temp_off]))
            lines.append(
                f"  Sensibilidad issue_date_year temporal: on={cov_on:.2f}x vs off={cov_off:.2f}x."
            )

    return "\n".join(lines)
