"""Pruebas del bundle autocontenido models/champion/ y aislamiento sin MLflow."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from credit_loss.config import (
    AppConfig,
    CalibrationConfig,
    HistGBDTModelConfig,
    LinearModelConfig,
    ModelFamily,
    ModelingConfig,
    PathsConfig,
    PolicyProfile,
    RegistryConfig,
    RegulatoryConfig,
    SplitConfig,
)
from credit_loss.data.schema import OriginationLoan
from credit_loss.evaluation import evaluate_predictions
from credit_loss.modeling import ECLSystem, IdentityPolicy
from credit_loss.registry.bundle import (
    MANIFEST_FILENAME,
    PD_MODEL_FILENAME,
    BundleIntegrityError,
    PromotionBlockedError,
    export_champion_bundle,
    load_champion_bundle,
    verify_champion_bundle,
)
from credit_loss.registry.lineage import (
    compute_config_sha256,
    get_git_lineage,
    load_dataset_lineage,
    resolve_tracking_uri,
)


def _fast_config(
    tmp_path: Path,
    *,
    model_family: ModelFamily = "hist_gbdt",
    policy_profile: PolicyProfile = "capital_optimal",
) -> AppConfig:
    return AppConfig(
        seed=42,
        paths=PathsConfig(
            raw_x=tmp_path / "X.csv",
            raw_target=tmp_path / "target.csv",
            interim_dir=tmp_path / "interim",
            champion_dir=tmp_path / "models" / "champion",
            mlflow_tracking_uri="sqlite:///mlflow.db",
        ),
        split=SplitConfig(strategy="stratified", test_size=0.25, sample_size=None),
        regulatory=RegulatoryConfig(
            max_underestimation_rate=0.10,
            require_strict_total_coverage=True,
        ),
        modeling=ModelingConfig(
            cv_folds=3,
            policy_profile=policy_profile,
            model_family=model_family,
            include_issue_year=True,
            linear=LinearModelConfig(pd_c=1.0, pd_max_iter=150, ridge_alpha=10.0),
            hist_gbdt=HistGBDTModelConfig(
                max_iter=15,
                learning_rate=0.1,
                max_leaf_nodes=15,
                min_samples_leaf=5,
                l2_regularization=1.0,
                early_stopping=False,
            ),
            calibration=CalibrationConfig(
                target_underestimation_rate=0.07,
                min_coverage_ratio=1.05,
                beta_grid=(1.15, 1.35, 1.50),
                smooth_ramp_delta=0.03,
                cap_to_funded_amnt=True,
            ),
        ),
        registry=RegistryConfig(
            experiment_name="test_exp",
            registered_model_name="test_model",
            champion_alias="champion",
            artifact_root=tmp_path / "mlruns",
            require_oof_and_test_pass=True,
        ),
    )


@pytest.mark.parametrize(
    ("model_family", "policy_profile"),
    [
        ("hist_gbdt", "capital_optimal"),
        ("hist_gbdt", "accuracy_optimal"),
        ("linear_baseline", "capital_optimal"),
    ],
)
def test_export_load_and_verify_bundle_parity(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
    model_family: ModelFamily,
    policy_profile: PolicyProfile,
) -> None:
    x_df, y_df, rows = synthetic_ecl_dataset_factory(n=260, seed=42)
    x_train, x_test = x_df[:190], x_df[190:]
    y_train, y_test = y_df[:190], y_df[190:]

    config = _fast_config(tmp_path, model_family=model_family, policy_profile=policy_profile)
    system = ECLSystem(seed=config.seed, modeling=config.modeling)
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)

    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
    assert oof_report.gate.passed and test_report.gate.passed

    out_dir = tmp_path / "models" / f"champion_{model_family}_{policy_profile}"
    manifest = export_champion_bundle(
        system=system,
        config=config,
        oof_report=oof_report,
        test_report=test_report,
        output_dir=out_dir,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert manifest.gate_status == "PASS"
    assert manifest.model_family == model_family
    assert manifest.policy_profile == policy_profile
    assert manifest.config_sha256 == compute_config_sha256(config)

    verification = verify_champion_bundle(out_dir, reference_system=system, sample_frame=x_test)
    assert verification.parity_checked is True
    assert verification.max_abs_diff <= 1e-12
    assert verification.verified_files == 6

    bundle = load_champion_bundle(out_dir)
    bundle_batch = bundle.predict(x_test)
    for attr in ("pd", "ccf", "ead", "lgd", "ecl_raw", "ecl_conservative"):
        assert np.allclose(getattr(bundle_batch, attr), getattr(test_preds, attr), atol=1e-12)

    loans = [OriginationLoan.model_validate(r) for r in rows[190:200]]
    bundle_loans = bundle.predict_loans(loans)
    ref_loans = system.predict_loans(loans)
    for attr in ("pd", "ccf", "ead", "lgd", "ecl_raw", "ecl_conservative"):
        assert np.allclose(getattr(bundle_loans, attr), getattr(ref_loans, attr), atol=1e-12)


def test_bundle_loads_and_predicts_without_importing_mlflow(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=240, seed=42)
    x_train, x_test = x_df[:180], x_df[180:]
    y_train, y_test = y_df[:180], y_df[180:]

    config = _fast_config(tmp_path)
    system = ECLSystem(seed=config.seed, modeling=config.modeling)
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)

    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
    out_dir = tmp_path / "models" / "champion"
    export_champion_bundle(
        system=system,
        config=config,
        oof_report=oof_report,
        test_report=test_report,
        output_dir=out_dir,
        base_dir=tmp_path,
    )

    code = (
        "import sys; "
        "from credit_loss.registry.bundle import verify_champion_bundle; "
        f"res = verify_champion_bundle({str(out_dir)!r}); "
        "assert 'mlflow' not in sys.modules; "
        "assert res.manifest.gate_status == 'PASS'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}"


def test_export_blocks_disqualified_model(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=240, seed=42)
    x_train, x_test = x_df[:180], x_df[180:]
    y_train, y_test = y_df[:180], y_df[180:]

    config = _fast_config(tmp_path)
    system = ECLSystem(seed=config.seed, modeling=config.modeling, policy=IdentityPolicy())
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)

    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
    assert not (oof_report.gate.passed and test_report.gate.passed)

    out_dir = tmp_path / "models" / "blocked"
    with pytest.raises(PromotionBlockedError, match="DISQUALIFIED"):
        export_champion_bundle(
            system=system,
            config=config,
            oof_report=oof_report,
            test_report=test_report,
            output_dir=out_dir,
            base_dir=tmp_path,
        )
    assert not out_dir.exists()


def test_bundle_detects_corrupted_artifact_and_missing_files(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=240, seed=42)
    x_train, x_test = x_df[:180], x_df[180:]
    y_train, y_test = y_df[:180], y_df[180:]

    config = _fast_config(tmp_path)
    system = ECLSystem(seed=config.seed, modeling=config.modeling)
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)
    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)

    out_dir = tmp_path / "models" / "champion"
    export_champion_bundle(
        system=system,
        config=config,
        oof_report=oof_report,
        test_report=test_report,
        output_dir=out_dir,
        base_dir=tmp_path,
    )

    pd_file = out_dir / PD_MODEL_FILENAME
    original = pd_file.read_bytes()
    pd_file.write_bytes(original + b"corrupted")
    with pytest.raises(BundleIntegrityError, match="Checksum SHA-256 inválido"):
        load_champion_bundle(out_dir)

    pd_file.unlink()
    with pytest.raises(BundleIntegrityError, match="Falta artefacto requerido"):
        load_champion_bundle(out_dir)


def test_atomic_swap_preserves_existing_bundle_on_staging_failure(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=240, seed=42)
    x_train, x_test = x_df[:180], x_df[180:]
    y_train, y_test = y_df[:180], y_df[180:]

    config = _fast_config(tmp_path)
    system = ECLSystem(seed=config.seed, modeling=config.modeling)
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)
    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)

    out_dir = tmp_path / "models" / "champion"
    first_manifest = export_champion_bundle(
        system=system,
        config=config,
        oof_report=oof_report,
        test_report=test_report,
        output_dir=out_dir,
        base_dir=tmp_path,
    )

    from credit_loss.registry import bundle as bundle_mod

    def _boom(*args, **kwargs):
        raise BundleIntegrityError("Fallo simulado en verificación de staging.")

    monkeypatch.setattr(bundle_mod, "verify_champion_bundle", _boom)

    with pytest.raises(BundleIntegrityError, match="Fallo simulado"):
        export_champion_bundle(
            system=system,
            config=config,
            oof_report=oof_report,
            test_report=test_report,
            output_dir=out_dir,
            base_dir=tmp_path,
        )

    # El bundle previo sigue intacto y sin carpetas staging residuales.
    loaded_manifest = (out_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
    assert first_manifest.created_at_utc in loaded_manifest
    leftovers = list(out_dir.parent.glob(".champion.staging-*"))
    assert leftovers == []


def test_lineage_helpers_handle_missing_git_and_manifest(tmp_path: Path) -> None:
    git_info = get_git_lineage(tmp_path)
    assert git_info.commit == "unknown"
    assert git_info.dirty is False

    config = _fast_config(tmp_path)
    data_info = load_dataset_lineage(config, base_dir=tmp_path)
    assert data_info.raw_x_sha256 is None
    assert data_info.raw_target_sha256 is None

    resolved = resolve_tracking_uri("sqlite:///mlflow.db", base_dir=tmp_path)
    assert resolved == f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
