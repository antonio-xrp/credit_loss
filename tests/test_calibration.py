"""Pruebas unitarias para políticas conservadoras calibradas sobre OOF."""

from __future__ import annotations

import numpy as np
import pytest

from credit_loss.config import CalibrationConfig, ModelingConfig, RegulatoryConfig
from credit_loss.evaluation import compute_ecl_metrics, evaluate_regulatory_gate
from credit_loss.modeling import (
    EfficiencyKnapsackPolicy,
    SmoothTailRampPolicy,
    build_conservative_policy,
)


def _synthetic_oof_portfolio(
    n_rows: int = 8000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pd_vals = np.clip(rng.beta(1.5, 9.5, size=n_rows), 0.005, 0.95)
    funded = rng.uniform(2_000.0, 35_000.0, size=n_rows)
    ccf_hat = np.clip(rng.normal(0.72, 0.12, size=n_rows), 0.15, 0.98)
    lgd_hat = np.clip(rng.normal(0.88, 0.06, size=n_rows), 0.30, 0.99)
    ead_hat = ccf_hat * funded

    y = (rng.uniform(size=n_rows) < pd_vals).astype(np.int8)
    ccf_real = np.clip(ccf_hat + rng.normal(0.0, 0.12, size=n_rows), 0.05, 1.0)
    lgd_real = np.clip(lgd_hat + rng.normal(0.0, 0.07, size=n_rows), 0.10, 1.0)
    ecl_real = np.where(y == 1, lgd_real * ccf_real * funded, 0.0)
    return pd_vals, lgd_hat, ead_hat, ecl_real, funded


@pytest.mark.parametrize("profile", ["capital_optimal", "accuracy_optimal"])
def test_policies_pass_regulatory_gate_and_cap_to_funded(profile: str) -> None:
    pd_tr, lgd_tr, ead_tr, real_tr, funded_tr = _synthetic_oof_portfolio(10_000, seed=42)
    pd_te, lgd_te, ead_te, real_te, funded_te = _synthetic_oof_portfolio(4_000, seed=99)

    modeling = ModelingConfig(cv_folds=3, policy_profile=profile)  # type: ignore[arg-type]
    policy = build_conservative_policy(modeling)
    policy.fit(
        pd_oof=pd_tr,
        lgd_oof=lgd_tr,
        ead_oof=ead_tr,
        ecl_real=real_tr,
        funded_amnt=funded_tr,
    )

    oof_est = policy.apply(pd=pd_tr, lgd=lgd_tr, ead=ead_tr, funded_amnt=funded_tr)
    te_est = policy.apply(pd=pd_te, lgd=lgd_te, ead=ead_te, funded_amnt=funded_te)

    assert np.all(np.isfinite(te_est))
    assert np.all(te_est >= 0.0)
    assert np.all(te_est <= funded_te + 1e-9)

    reg = RegulatoryConfig(max_underestimation_rate=0.10, require_strict_total_coverage=True)
    oof_gate = evaluate_regulatory_gate(compute_ecl_metrics(real_tr, oof_est), reg)
    te_gate = evaluate_regulatory_gate(compute_ecl_metrics(real_te, te_est), reg)
    assert oof_gate.passed
    assert te_gate.passed


def test_knapsack_uses_less_capital_than_smooth_ramp() -> None:
    pd_tr, lgd_tr, ead_tr, real_tr, funded_tr = _synthetic_oof_portfolio(10_000, seed=42)
    cfg = CalibrationConfig()

    knap = EfficiencyKnapsackPolicy(cfg).fit(
        pd_oof=pd_tr, lgd_oof=lgd_tr, ead_oof=ead_tr, ecl_real=real_tr, funded_amnt=funded_tr
    )
    ramp = SmoothTailRampPolicy(cfg).fit(
        pd_oof=pd_tr, lgd_oof=lgd_tr, ead_oof=ead_tr, ecl_real=real_tr, funded_amnt=funded_tr
    )

    est_knap = knap.apply(pd=pd_tr, lgd=lgd_tr, ead=ead_tr, funded_amnt=funded_tr)
    est_ramp = ramp.apply(pd=pd_tr, lgd=lgd_tr, ead=ead_tr, funded_amnt=funded_tr)
    assert float(np.sum(est_knap)) < float(np.sum(est_ramp))
    assert not knap.summary.fallback_triggered
    assert not ramp.summary.fallback_triggered


def test_smooth_ramp_is_monotone_and_continuous_in_pd() -> None:
    pd_tr, lgd_tr, ead_tr, real_tr, funded_tr = _synthetic_oof_portfolio(6_000, seed=7)
    ramp = SmoothTailRampPolicy(CalibrationConfig()).fit(
        pd_oof=pd_tr, lgd_oof=lgd_tr, ead_oof=ead_tr, ecl_real=real_tr, funded_amnt=funded_tr
    )

    pd_grid = np.linspace(0.01, 0.99, 200)
    lgd = np.full_like(pd_grid, 0.90)
    ead = np.full_like(pd_grid, 8_000.0)
    funded = np.full_like(pd_grid, 10_000.0)

    preds = ramp.apply(pd=pd_grid, lgd=lgd, ead=ead, funded_amnt=funded)
    diffs = np.diff(preds)
    assert np.all(diffs >= -1e-9)
    # Sin saltos discontinuos: variación máxima entre pasos contiguos de 0.005 en PD acotada.
    assert float(np.max(diffs)) < 3_000.0


def test_batch_and_single_row_inference_parity() -> None:
    pd_tr, lgd_tr, ead_tr, real_tr, funded_tr = _synthetic_oof_portfolio(4_000, seed=13)
    for cls in (EfficiencyKnapsackPolicy, SmoothTailRampPolicy):
        policy = cls(CalibrationConfig()).fit(
            pd_oof=pd_tr, lgd_oof=lgd_tr, ead_oof=ead_tr, ecl_real=real_tr, funded_amnt=funded_tr
        )
        batch = policy.apply(
            pd=pd_tr[:20], lgd=lgd_tr[:20], ead=ead_tr[:20], funded_amnt=funded_tr[:20]
        )
        singles = np.array(
            [
                policy.apply(
                    pd=pd_tr[i : i + 1],
                    lgd=lgd_tr[i : i + 1],
                    ead=ead_tr[i : i + 1],
                    funded_amnt=funded_tr[i : i + 1],
                )[0]
                for i in range(20)
            ]
        )
        np.testing.assert_allclose(batch, singles)


def test_degenerate_portfolio_triggers_explicit_fallback() -> None:
    # Todos los préstamos pierden 1.5x funded_amnt (imposible de cubrir bajo cap=funded_amnt).
    n = 200
    pd_vals = np.full(n, 0.25)
    lgd_vals = np.full(n, 0.9)
    ead_vals = np.full(n, 8_000.0)
    funded = np.full(n, 10_000.0)
    ecl_real = np.full(n, 15_000.0)

    cfg = CalibrationConfig(target_underestimation_rate=0.05)
    for cls in (EfficiencyKnapsackPolicy, SmoothTailRampPolicy):
        policy = cls(cfg).fit(
            pd_oof=pd_vals,
            lgd_oof=lgd_vals,
            ead_oof=ead_vals,
            ecl_real=ecl_real,
            funded_amnt=funded,
        )
        assert policy.summary.fallback_triggered is True
        est = policy.apply(pd=pd_vals, lgd=lgd_vals, ead=ead_vals, funded_amnt=funded)
        assert np.all(np.isfinite(est))
        assert np.all(est <= funded + 1e-9)
