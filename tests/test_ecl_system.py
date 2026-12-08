"""Pruebas unitarias para ECLSystem: determinismo por SEED, invariantes y paridad."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from credit_loss.config import HistGBDTModelConfig, LinearModelConfig, ModelingConfig
from credit_loss.data.schema import OriginationLoan
from credit_loss.modeling import ECLSystem, IdentityPolicy

DatasetFactory = Callable[[int, int], tuple[pl.DataFrame, pl.DataFrame, list[dict[str, object]]]]


def _fast_modeling_config(model_family: str) -> ModelingConfig:
    return ModelingConfig(
        cv_folds=3,
        policy_profile="capital_optimal",
        model_family=model_family,  # type: ignore[arg-type]
        include_issue_year=True,
        linear=LinearModelConfig(pd_c=1.0, pd_max_iter=100, ridge_alpha=5.0),
        hist_gbdt=HistGBDTModelConfig(
            max_iter=20,
            learning_rate=0.1,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            early_stopping=False,
        ),
    )


@pytest.mark.parametrize("family", ["hist_gbdt", "linear_baseline"])
def test_ecl_system_determinism_invariants_and_loan_parity(
    synthetic_ecl_dataset_factory: DatasetFactory,
    family: str,
) -> None:
    x_all, t_all, rows = synthetic_ecl_dataset_factory(240, 42)
    x_tr, t_tr = x_all[:180], t_all[:180]
    x_te = x_all[180:]
    te_loans = [OriginationLoan.model_validate(r) for r in rows[180:190]]

    cfg = _fast_modeling_config(family)
    sys_a = ECLSystem(seed=42, modeling=cfg)
    sys_b = ECLSystem(seed=42, modeling=cfg)

    oof_a = sys_a.fit_with_oof(x_tr, t_tr)
    oof_b = sys_b.fit_with_oof(x_tr, t_tr)

    np.testing.assert_allclose(oof_a.pd, oof_b.pd)
    np.testing.assert_allclose(oof_a.ccf, oof_b.ccf)
    np.testing.assert_allclose(oof_a.lgd, oof_b.lgd)
    np.testing.assert_allclose(oof_a.ecl_conservative, oof_b.ecl_conservative)

    pred_a = sys_a.predict(x_te)
    pred_b = sys_b.predict(x_te)
    np.testing.assert_allclose(pred_a.ecl_raw, pred_b.ecl_raw)

    funded_te = x_te["funded_amnt"].to_numpy().astype(np.float64)
    assert np.all((pred_a.pd >= 0.0) & (pred_a.pd <= 1.0))
    assert np.all((pred_a.ccf >= 0.0) & (pred_a.ccf <= 1.0))
    assert np.all((pred_a.lgd >= 0.0) & (pred_a.lgd <= 1.0))
    assert np.all((pred_a.ead >= 0.0) & (pred_a.ead <= funded_te + 1e-9))
    assert np.all(pred_a.ecl_raw >= 0.0)
    assert np.all(pred_a.ecl_conservative >= 0.0)
    assert np.all(pred_a.ecl_conservative <= funded_te + 1e-9)

    pred_loans = sys_a.predict_loans(te_loans)
    np.testing.assert_allclose(pred_a.ecl_conservative[:10], pred_loans.ecl_conservative)


def test_ecl_system_supports_explicit_identity_and_accuracy_profile(
    synthetic_ecl_dataset_factory: DatasetFactory,
) -> None:
    x_all, t_all, rows = synthetic_ecl_dataset_factory(200, 11)
    x_tr, t_tr = x_all[:150], t_all[:150]
    x_te = x_all[150:]
    te_loans = [OriginationLoan.model_validate(r) for r in rows[150:160]]

    cfg = _fast_modeling_config("linear_baseline")
    sys_id = ECLSystem(seed=11, modeling=cfg, policy=IdentityPolicy())
    sys_id.fit_with_oof(x_tr, t_tr)
    pred_id = sys_id.predict(x_te)
    np.testing.assert_allclose(pred_id.ecl_raw, pred_id.ecl_conservative)

    sys_acc = ECLSystem(seed=11, modeling=cfg, policy_profile="accuracy_optimal")
    sys_acc.fit_with_oof(x_tr, t_tr)
    pred_acc = sys_acc.predict(x_te)
    pred_acc_loans = sys_acc.predict_loans(te_loans)
    assert sys_acc.policy.name == "smooth_tail_ramp"
    np.testing.assert_allclose(pred_acc.ecl_conservative[:10], pred_acc_loans.ecl_conservative)


def test_ecl_system_rejects_misaligned_row_ids(
    synthetic_ecl_dataset_factory: DatasetFactory,
) -> None:
    x_all, t_all, _ = synthetic_ecl_dataset_factory(120, 7)
    cfg = _fast_modeling_config("linear_baseline")
    sys_m = ECLSystem(seed=7, modeling=cfg)

    with pytest.raises(ValueError, match="row_id no está alineado"):
        sys_m.fit_with_oof(x_all, t_all.reverse())
