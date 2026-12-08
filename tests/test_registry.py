"""Pruebas de tracking MLflow SQLite local, bloqueo de DISQUALIFIED y promoción Pareto."""

from __future__ import annotations

from pathlib import Path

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
    StressTestConfig,
)
from credit_loss.evaluation import (
    build_stress_scenarios,
    evaluate_predictions,
    run_stress_test,
)
from credit_loss.modeling import ECLSystem, IdentityPolicy
from credit_loss.registry import (
    PromotionBlockedError,
    format_pareto_table,
    list_pareto_candidates,
    load_champion_bundle,
    log_stress_test_run,
    log_training_run,
    promote_run,
    select_best_candidate,
    verify_champion_bundle,
)
from credit_loss.registry.tracking import create_mlflow_client


def _make_registry_config(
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
        stress_test=StressTestConfig(
            seeds=(42,),
            strategies=("stratified",),
            include_issue_year_values=(True,),
            sample_size=1000,
            full_data_strategies=("stratified",),
        ),
        registry=RegistryConfig(
            experiment_name="credit_loss_test",
            registered_model_name="credit_loss_test_model",
            champion_alias="champion",
            artifact_root=Path("mlruns"),
            require_oof_and_test_pass=True,
        ),
    )


def _train_and_eval(
    x_df,
    y_df,
    config: AppConfig,
    *,
    use_identity: bool = False,
):
    x_train, x_test = x_df[:190], x_df[190:]
    y_train, y_test = y_df[:190], y_df[190:]
    system = ECLSystem(
        seed=config.seed,
        modeling=config.modeling,
        policy=IdentityPolicy() if use_identity else None,
    )
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)
    oof_rep = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_rep = evaluate_predictions(y_test, test_preds, config.regulatory)
    return system, oof_rep, test_rep, x_test


def test_disqualified_run_is_logged_and_blocked_from_promotion(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=260, seed=42)
    config = _make_registry_config(tmp_path)
    system, oof_rep, test_rep, x_test = _train_and_eval(x_df, y_df, config, use_identity=True)

    tracked = log_training_run(
        system=system,
        config=config,
        oof_report=oof_rep,
        test_report=test_rep,
        elapsed_seconds=1.2,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert tracked.gate_status == "DISQUALIFIED"
    assert tracked.promotable is False
    assert tracked.has_bundle_artifact is False
    assert (tmp_path / "mlflow.db").is_file()

    # Las métricas se preservan en MLflow aunque esté descartado.
    client, _ = create_mlflow_client(config, base_dir=tmp_path)
    run = client.get_run(tracked.run_id)
    assert run.data.tags["gate_status"] == "DISQUALIFIED"
    assert run.data.tags["promotable"] == "false"
    assert "test_ecl_estimated_total" in run.data.metrics
    assert "oof_underestimation_rate" in run.data.metrics

    # Promoción explícita o automática debe bloquearse sin crear bundle.
    with pytest.raises(PromotionBlockedError, match="DISQUALIFIED"):
        promote_run(config, run_id=tracked.run_id, base_dir=tmp_path)
    with pytest.raises(PromotionBlockedError, match="No existen corridas PASS"):
        promote_run(config, profile="capital_optimal", base_dir=tmp_path)
    assert not (tmp_path / "models" / "champion").exists()


def test_pareto_tracking_promotion_aliases_and_bundle_export(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=260, seed=42)

    cfg_cap = _make_registry_config(
        tmp_path, model_family="hist_gbdt", policy_profile="capital_optimal"
    )
    sys_cap, oof_cap, test_cap, x_test = _train_and_eval(x_df, y_df, cfg_cap)
    res_cap = log_training_run(
        system=sys_cap,
        config=cfg_cap,
        oof_report=oof_cap,
        test_report=test_cap,
        elapsed_seconds=0.8,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert res_cap.gate_status == "PASS"
    assert res_cap.has_bundle_artifact is True

    cfg_acc = _make_registry_config(
        tmp_path, model_family="hist_gbdt", policy_profile="accuracy_optimal"
    )
    sys_acc, oof_acc, test_acc, _ = _train_and_eval(x_df, y_df, cfg_acc)
    res_acc = log_training_run(
        system=sys_acc,
        config=cfg_acc,
        oof_report=oof_acc,
        test_report=test_acc,
        elapsed_seconds=0.9,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert res_acc.gate_status == "PASS"

    cfg_lin = _make_registry_config(
        tmp_path, model_family="linear_baseline", policy_profile="capital_optimal"
    )
    sys_lin, oof_lin, test_lin, _ = _train_and_eval(x_df, y_df, cfg_lin)
    res_lin = log_training_run(
        system=sys_lin,
        config=cfg_lin,
        oof_report=oof_lin,
        test_report=test_lin,
        elapsed_seconds=0.4,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert res_lin.gate_status == "PASS"

    # También registramos un control DISQUALIFIED para comprobar que queda fuera de selección.
    sys_bad, oof_bad, test_bad, _ = _train_and_eval(x_df, y_df, cfg_cap, use_identity=True)
    res_bad = log_training_run(
        system=sys_bad,
        config=cfg_cap,
        oof_report=oof_bad,
        test_report=test_bad,
        elapsed_seconds=0.3,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    assert res_bad.gate_status == "DISQUALIFIED"

    all_candidates = list_pareto_candidates(cfg_cap, base_dir=tmp_path)
    assert len(all_candidates) == 4
    table = format_pareto_table(all_candidates)
    assert "DISQUALIFIED" in table and "PASS" in table

    best_cap = select_best_candidate(all_candidates, profile="capital_optimal")
    best_acc = select_best_candidate(all_candidates, profile="accuracy_optimal")
    assert best_cap.gate_status == "PASS"
    assert best_acc.run_id == res_acc.run_id

    # Promovemos accuracy_optimal solo con alias de perfil y luego capital_optimal como @champion.
    promo_acc = promote_run(
        cfg_acc,
        profile="accuracy_optimal",
        set_active_champion=False,
        export_bundle=False,
        base_dir=tmp_path,
    )
    assert promo_acc.profile_alias == "champion_accuracy_optimal"
    assert promo_acc.active_champion_alias is None

    promo_cap = promote_run(
        cfg_cap,
        profile="capital_optimal",
        set_active_champion=True,
        export_bundle=True,
        base_dir=tmp_path,
    )
    assert promo_cap.profile_alias == "champion_capital_optimal"
    assert promo_cap.active_champion_alias == "champion"
    assert promo_cap.exported_bundle_dir == tmp_path / "models" / "champion"
    assert promo_cap.manifest is not None
    assert promo_cap.manifest.model_version == promo_cap.model_version
    assert promo_cap.manifest.alias == "champion"

    # Verificamos aliases reales en MLflow Model Registry.
    client, _ = create_mlflow_client(cfg_cap, base_dir=tmp_path)
    mv_champ = client.get_model_version_by_alias(cfg_cap.registry.registered_model_name, "champion")
    mv_acc = client.get_model_version_by_alias(
        cfg_cap.registry.registered_model_name, "champion_accuracy_optimal"
    )
    assert mv_champ.run_id == best_cap.run_id
    assert mv_acc.run_id == res_acc.run_id

    # El bundle exportado pasa verificación completa e inferencia independiente.
    ver = verify_champion_bundle(tmp_path / "models" / "champion")
    assert ver.manifest.mlflow_run_id == best_cap.run_id
    loaded = load_champion_bundle(tmp_path / "models" / "champion")
    assert loaded.predict(x_test).n_rows == x_test.height

    # Intentar promover el run DISQUALIFIED NO altera el @champion previo ni el bundle.
    with pytest.raises(PromotionBlockedError):
        promote_run(cfg_cap, run_id=res_bad.run_id, base_dir=tmp_path)
    mv_champ_after = client.get_model_version_by_alias(
        cfg_cap.registry.registered_model_name, "champion"
    )
    assert mv_champ_after.run_id == best_cap.run_id


def test_log_stress_test_run_standalone_and_attached(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
) -> None:
    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=260, seed=42)
    config = _make_registry_config(tmp_path)
    scenarios = build_stress_scenarios(config, mode="full")
    results = run_stress_test(x_df, y_df, scenarios=scenarios, config=config)

    stress_run_id = log_stress_test_run(results=results, config=config, base_dir=tmp_path)
    client, _ = create_mlflow_client(config, base_dir=tmp_path)
    srun = client.get_run(stress_run_id)
    assert srun.data.tags["run_kind"] == "stress_test"
    assert srun.data.metrics["stress_n_total"] == float(len(results))

    # También adjuntamos el stress-test a un run de entrenamiento PASS y verificamos en manifest.
    system, oof_rep, test_rep, x_test = _train_and_eval(x_df, y_df, config)
    train_res = log_training_run(
        system=system,
        config=config,
        oof_report=oof_rep,
        test_report=test_rep,
        elapsed_seconds=0.5,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    attached_id = log_stress_test_run(
        results=results,
        config=config,
        attach_run_id=train_res.run_id,
        base_dir=tmp_path,
    )
    assert attached_id == train_res.run_id
    promo = promote_run(config, run_id=train_res.run_id, base_dir=tmp_path)
    assert promo.manifest is not None
    assert promo.manifest.stress_test_summary is not None
    assert promo.manifest.stress_test_summary["n_total"] == len(results)


def test_cli_promote_and_verify_bundle_flow(
    tmp_path: Path,
    synthetic_ecl_dataset_factory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import yaml

    from credit_loss.cli import main as cli_main

    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=260, seed=42)
    config = _make_registry_config(tmp_path)
    cfg_data = config.model_dump(mode="json")
    cfg_data["paths"]["mlflow_tracking_uri"] = (
        f"sqlite:///{(tmp_path / 'mlflow.db').resolve().as_posix()}"
    )
    cfg_data["registry"]["artifact_root"] = str((tmp_path / "mlruns").resolve())
    cfg_data["paths"]["champion_dir"] = str((tmp_path / "models" / "champion").resolve())
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

    # Creamos un run PASS y un run DISQUALIFIED sobre esa base SQLite.
    sys_ok, oof_ok, test_ok, x_test = _train_and_eval(x_df, y_df, config)
    res_ok = log_training_run(
        system=sys_ok,
        config=config,
        oof_report=oof_ok,
        test_report=test_ok,
        elapsed_seconds=0.4,
        sample_frame=x_test,
        base_dir=tmp_path,
    )
    sys_bad, oof_bad, test_bad, _ = _train_and_eval(x_df, y_df, config, use_identity=True)
    res_bad = log_training_run(
        system=sys_bad,
        config=config,
        oof_report=oof_bad,
        test_report=test_bad,
        elapsed_seconds=0.3,
        sample_frame=x_test,
        base_dir=tmp_path,
    )

    cli_main(["--config", str(cfg_path), "promote", "--list-only"])
    out_list = capsys.readouterr().out
    assert res_ok.run_id[:10] in out_list
    assert "DISQUALIFIED" in out_list

    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--config", str(cfg_path), "promote", "--run-id", res_bad.run_id])
    assert exc_info.value.code == 2
    assert "BLOQUEADO" in capsys.readouterr().err

    cli_main(["--config", str(cfg_path), "promote", "--profile", "capital_optimal"])
    out_promo = capsys.readouterr().out
    assert "Promoción OK" in out_promo

    cli_main(["--config", str(cfg_path), "verify-bundle"])
    out_verify = capsys.readouterr().out
    assert "verify-bundle OK" in out_verify
    assert res_ok.run_id in out_verify
