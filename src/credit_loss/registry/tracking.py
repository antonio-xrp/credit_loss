"""Tracking MLflow local sobre SQLite usando MlflowClient aislado (sin estado global)."""

from __future__ import annotations

import json
import math
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from credit_loss.config import PROJECT_ROOT, AppConfig
from credit_loss.evaluation import EvaluationReport, StressScenarioResult, stress_results_to_frame
from credit_loss.evaluation.gate import GateStatus
from credit_loss.modeling import ECLSystem
from credit_loss.registry.bundle import (
    compute_overall_gate_status,
    evaluation_report_to_metrics_dict,
    export_champion_bundle,
    policy_summary_to_dict,
)
from credit_loss.registry.lineage import (
    compute_config_sha256,
    get_git_lineage,
    load_dataset_lineage,
    resolve_artifact_root_uri,
    resolve_tracking_uri,
)

BUNDLE_ARTIFACT_PATH = "bundle"
EVALUATION_REPORT_ARTIFACT = "evaluation_report.json"
CONFIG_SNAPSHOT_ARTIFACT = "config_snapshot.json"
STRESS_TEST_CSV_ARTIFACT = "stress_test_results.csv"
STRESS_TEST_SUMMARY_ARTIFACT = "stress_test_summary.json"


@dataclass(frozen=True, slots=True)
class TrackedRunResult:
    """Resumen de una corrida registrada en el tracking store local de MLflow."""

    run_id: str
    experiment_id: str
    tracking_uri: str
    gate_status: GateStatus
    oof_gate_status: GateStatus
    test_gate_status: GateStatus
    promotable: bool
    has_bundle_artifact: bool
    reasons: tuple[str, ...]


def create_mlflow_client(
    config: AppConfig,
    *,
    base_dir: Path = PROJECT_ROOT,
) -> tuple[MlflowClient, str]:
    """Construye un MlflowClient aislado apuntando al SQLite local resuelto."""
    uri = resolve_tracking_uri(config.paths.mlflow_tracking_uri, base_dir=base_dir)
    return MlflowClient(tracking_uri=uri), uri


def ensure_experiment(
    client: MlflowClient,
    config: AppConfig,
    *,
    base_dir: Path = PROJECT_ROOT,
) -> str:
    """Obtiene o crea el experimento configurado con artifact_location local explícito."""
    exp = client.get_experiment_by_name(config.registry.experiment_name)
    if exp is not None:
        if exp.lifecycle_stage == "deleted":
            client.restore_experiment(exp.experiment_id)
        return exp.experiment_id
    artifact_uri = resolve_artifact_root_uri(config.registry.artifact_root, base_dir=base_dir)
    return client.create_experiment(
        name=config.registry.experiment_name,
        artifact_location=artifact_uri,
    )


def _log_batch_chunked(
    client: MlflowClient,
    run_id: str,
    *,
    params: Sequence[Param] = (),
    metrics: Sequence[Metric] = (),
    tags: Sequence[RunTag] = (),
) -> None:
    """Registra params/metrics/tags respetando los límites de tamaño de lote de MLflow."""
    for i in range(0, len(params), 100):
        client.log_batch(run_id, params=list(params[i : i + 100]))
    for i in range(0, len(metrics), 1000):
        client.log_batch(run_id, metrics=list(metrics[i : i + 1000]))
    for i in range(0, len(tags), 100):
        client.log_batch(run_id, tags=list(tags[i : i + 100]))


def _to_param_str(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return json.dumps(list(value))
    return str(value)


def _build_training_params(
    *,
    system: ECLSystem,
    config: AppConfig,
    sample_size: int | None,
    n_train: int,
    n_test: int,
) -> list[Param]:
    eff_sample = sample_size if sample_size is not None else config.split.sample_size
    cal = config.modeling.calibration
    policy_summary = policy_summary_to_dict(system.policy)
    raw_params: dict[str, Any] = {
        "seed": system.seed,
        "split.strategy": config.split.strategy,
        "split.test_size": config.split.test_size,
        "split.sample_size": eff_sample,
        "n_train": n_train,
        "n_test": n_test,
        "modeling.cv_folds": config.modeling.cv_folds,
        "modeling.model_family": system.model_family,
        "modeling.policy_profile": system.policy_profile,
        "modeling.policy_name": system.policy.name,
        "modeling.include_issue_year": system.include_issue_year,
        "regulatory.max_underestimation_rate": config.regulatory.max_underestimation_rate,
        "regulatory.require_strict_total_coverage": config.regulatory.require_strict_total_coverage,
        "calibration.target_underestimation_rate": cal.target_underestimation_rate,
        "calibration.min_coverage_ratio": cal.min_coverage_ratio,
        "calibration.beta_grid": cal.beta_grid,
        "calibration.smooth_ramp_delta": cal.smooth_ramp_delta,
        "calibration.cap_to_funded_amnt": cal.cap_to_funded_amnt,
    }
    if system.model_family == "hist_gbdt":
        hp = config.modeling.hist_gbdt
        raw_params.update(
            {
                "hist_gbdt.max_iter": hp.max_iter,
                "hist_gbdt.learning_rate": hp.learning_rate,
                "hist_gbdt.max_leaf_nodes": hp.max_leaf_nodes,
                "hist_gbdt.min_samples_leaf": hp.min_samples_leaf,
                "hist_gbdt.l2_regularization": hp.l2_regularization,
                "hist_gbdt.early_stopping": hp.early_stopping,
            }
        )
    else:
        hp_lin = config.modeling.linear
        raw_params.update(
            {
                "linear.pd_c": hp_lin.pd_c,
                "linear.pd_max_iter": hp_lin.pd_max_iter,
                "linear.ridge_alpha": hp_lin.ridge_alpha,
                "linear.min_category_frequency": hp_lin.min_category_frequency,
            }
        )

    for key in ("beta", "tau", "base_scale", "delta", "fallback_triggered"):
        if key in policy_summary:
            raw_params[f"policy.{key}"] = policy_summary[key]

    return [Param(k, _to_param_str(v)) for k, v in sorted(raw_params.items())]


def _build_training_metrics(
    *,
    oof_report: EvaluationReport,
    test_report: EvaluationReport,
    elapsed_seconds: float,
    timestamp_ms: int,
) -> list[Metric]:
    metrics: list[Metric] = []
    for prefix, report in (("oof", oof_report), ("test", test_report)):
        for key, value in evaluation_report_to_metrics_dict(report).items():
            if value is not None and math.isfinite(value):
                metrics.append(Metric(f"{prefix}_{key}", float(value), timestamp_ms, 0))
    if math.isfinite(elapsed_seconds):
        metrics.append(Metric("elapsed_seconds", float(elapsed_seconds), timestamp_ms, 0))
    return metrics


def log_training_run(
    *,
    system: ECLSystem,
    config: AppConfig,
    oof_report: EvaluationReport,
    test_report: EvaluationReport,
    elapsed_seconds: float,
    sample_size: int | None = None,
    sample_frame: pl.DataFrame | None = None,
    run_name: str | None = None,
    log_bundle_artifact: bool = True,
    base_dir: Path = PROJECT_ROOT,
) -> TrackedRunResult:
    """Registra una corrida de entrenamiento (PASS o DISQUALIFIED) en MLflow local."""
    client, tracking_uri = create_mlflow_client(config, base_dir=base_dir)
    experiment_id = ensure_experiment(client, config, base_dir=base_dir)

    gate_status, reasons = compute_overall_gate_status(
        oof_report,
        test_report,
        require_oof_and_test_pass=config.registry.require_oof_and_test_pass,
    )
    promotable = gate_status == "PASS"

    eff_sample = sample_size if sample_size is not None else config.split.sample_size
    scope_lbl = "full" if eff_sample is None else f"n{eff_sample}"
    default_name = (
        f"{system.model_family}-{system.policy_profile}-"
        f"{system.policy.name}-{scope_lbl}-s{system.seed}"
    )
    effective_name = run_name or default_name

    git_info = get_git_lineage(base_dir)
    data_info = load_dataset_lineage(config, base_dir=base_dir)
    config_sha = compute_config_sha256(config)

    run = client.create_run(experiment_id=experiment_id, run_name=effective_name)
    run_id = run.info.run_id
    has_bundle = False

    try:
        timestamp_ms = int(time.time() * 1000)
        params = _build_training_params(
            system=system,
            config=config,
            sample_size=sample_size,
            n_train=oof_report.ecl.n_rows,
            n_test=test_report.ecl.n_rows,
        )
        metrics = _build_training_metrics(
            oof_report=oof_report,
            test_report=test_report,
            elapsed_seconds=elapsed_seconds,
            timestamp_ms=timestamp_ms,
        )
        tags_map: dict[str, str] = {
            "run_kind": "training",
            "gate_status": gate_status,
            "oof_gate_status": oof_report.gate.status,
            "test_gate_status": test_report.gate.status,
            "promotable": "true" if promotable else "false",
            "gate_reasons": "; ".join(reasons) if reasons else "none",
            "model_family": system.model_family,
            "policy_profile": system.policy_profile,
            "policy_name": system.policy.name,
            "split_strategy": config.split.strategy,
            "sample_scope": scope_lbl,
            "git_commit": git_info.commit,
            "git_dirty": "true" if git_info.dirty else "false",
            "config_sha256": config_sha,
            "raw_x_sha256": data_info.raw_x_sha256 or "unknown",
            "raw_target_sha256": data_info.raw_target_sha256 or "unknown",
            "target_formula": data_info.target_formula or "unknown",
        }
        tags = [RunTag(k, v) for k, v in sorted(tags_map.items())]
        _log_batch_chunked(client, run_id, params=params, metrics=metrics, tags=tags)

        with tempfile.TemporaryDirectory(prefix="credit_loss_run_") as tmp_str:
            tmp_dir = Path(tmp_str)
            report_payload = {
                "run_id": run_id,
                "gate_status": gate_status,
                "oof_gate_status": oof_report.gate.status,
                "test_gate_status": test_report.gate.status,
                "promotable": promotable,
                "reasons": list(reasons),
                "model_family": system.model_family,
                "policy_profile": system.policy_profile,
                "policy_summary": policy_summary_to_dict(system.policy),
                "oof_metrics": evaluation_report_to_metrics_dict(oof_report),
                "test_metrics": evaluation_report_to_metrics_dict(test_report),
            }
            report_path = tmp_dir / EVALUATION_REPORT_ARTIFACT
            report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")
            client.log_artifact(run_id, str(report_path))

            cfg_path = tmp_dir / CONFIG_SNAPSHOT_ARTIFACT
            cfg_path.write_text(
                json.dumps(config.model_dump(mode="json"), indent=2) + "\n",
                encoding="utf-8",
            )
            client.log_artifact(run_id, str(cfg_path))

            # Solo las corridas PASS reciben artefacto bundle/ promovible.
            if promotable and log_bundle_artifact:
                bundle_dir = tmp_dir / BUNDLE_ARTIFACT_PATH
                export_champion_bundle(
                    system=system,
                    config=config,
                    oof_report=oof_report,
                    test_report=test_report,
                    output_dir=bundle_dir,
                    sample_size=sample_size,
                    mlflow_run_id=run_id,
                    sample_frame=sample_frame,
                    base_dir=base_dir,
                )
                client.log_artifacts(run_id, str(bundle_dir), artifact_path=BUNDLE_ARTIFACT_PATH)
                has_bundle = True
                client.set_tag(run_id, "has_bundle_artifact", "true")
            else:
                client.set_tag(run_id, "has_bundle_artifact", "false")

        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise

    return TrackedRunResult(
        run_id=run_id,
        experiment_id=experiment_id,
        tracking_uri=tracking_uri,
        gate_status=gate_status,
        oof_gate_status=oof_report.gate.status,
        test_gate_status=test_report.gate.status,
        promotable=promotable,
        has_bundle_artifact=has_bundle,
        reasons=reasons,
    )


def summarize_stress_results(results: Sequence[StressScenarioResult]) -> dict[str, Any]:
    """Calcula un resumen numérico compacto y auditable del stress-test."""
    n_total = len(results)
    if n_total == 0:
        return {"n_total": 0, "n_pass": 0, "pass_rate": 0.0}

    n_pass = sum(1 for r in results if r.passed)
    under_rates = [r.test_report.ecl.underestimation_rate for r in results]
    covs = [r.test_report.ecl.coverage_ratio for r in results]
    strat_covs = [
        r.test_report.ecl.coverage_ratio for r in results if r.scenario.strategy == "stratified"
    ]
    temp_covs = [
        r.test_report.ecl.coverage_ratio for r in results if r.scenario.strategy == "temporal"
    ]
    temporal_overhead = (
        float(np.mean(temp_covs) - np.mean(strat_covs)) if (strat_covs and temp_covs) else None
    )
    return {
        "n_total": n_total,
        "n_pass": n_pass,
        "pass_rate": float(n_pass / n_total),
        "underestimation_max": float(max(under_rates)),
        "coverage_min": float(min(covs)),
        "coverage_max": float(max(covs)),
        "temporal_coverage_overhead": temporal_overhead,
        "all_passed": n_pass == n_total,
    }


def log_stress_test_run(
    *,
    results: Sequence[StressScenarioResult],
    config: AppConfig,
    attach_run_id: str | None = None,
    run_name: str | None = None,
    base_dir: Path = PROJECT_ROOT,
) -> str:
    """Registra métricas y CSV del stress-test en una corrida propia o adjunto a un run_id."""
    if not results:
        raise ValueError("No se puede registrar un stress-test vacío.")

    client, _ = create_mlflow_client(config, base_dir=base_dir)
    summary = summarize_stress_results(results)
    timestamp_ms = int(time.time() * 1000)

    created_new = attach_run_id is None
    if attach_run_id is not None:
        run_id = attach_run_id
        # Verifica que el run destino exista antes de adjuntar métricas.
        client.get_run(run_id)
    else:
        exp_id = ensure_experiment(client, config, base_dir=base_dir)
        first = results[0].scenario
        name = run_name or f"stress-test-{first.model_family}-{first.policy_profile}"
        run = client.create_run(experiment_id=exp_id, run_name=name)
        run_id = run.info.run_id

    try:
        metric_items: list[Metric] = [
            Metric("stress_n_total", float(summary["n_total"]), timestamp_ms, 0),
            Metric("stress_n_pass", float(summary["n_pass"]), timestamp_ms, 0),
            Metric("stress_pass_rate", float(summary["pass_rate"]), timestamp_ms, 0),
            Metric(
                "stress_underestimation_max",
                float(summary["underestimation_max"]),
                timestamp_ms,
                0,
            ),
            Metric("stress_coverage_min", float(summary["coverage_min"]), timestamp_ms, 0),
            Metric("stress_coverage_max", float(summary["coverage_max"]), timestamp_ms, 0),
        ]
        if summary["temporal_coverage_overhead"] is not None:
            metric_items.append(
                Metric(
                    "stress_temporal_coverage_overhead",
                    float(summary["temporal_coverage_overhead"]),
                    timestamp_ms,
                    0,
                )
            )

        tag_items: list[RunTag] = [
            RunTag("stress_test_status", "PASS" if summary["all_passed"] else "DISQUALIFIED"),
            RunTag("stress_test_summary_json", json.dumps(summary, sort_keys=True)),
        ]
        param_items: list[Param] = []
        if created_new:
            first = results[0].scenario
            git_info = get_git_lineage(base_dir)
            tag_items.extend(
                [
                    RunTag("run_kind", "stress_test"),
                    RunTag("gate_status", "PASS" if summary["all_passed"] else "DISQUALIFIED"),
                    RunTag("promotable", "false"),
                    RunTag("model_family", first.model_family),
                    RunTag("policy_profile", first.policy_profile),
                    RunTag("git_commit", git_info.commit),
                    RunTag("git_dirty", "true" if git_info.dirty else "false"),
                    RunTag("config_sha256", compute_config_sha256(config)),
                ]
            )
            param_items = [
                Param("stress.model_family", first.model_family),
                Param("stress.policy_profile", first.policy_profile),
                Param("stress.n_scenarios", str(len(results))),
            ]

        _log_batch_chunked(client, run_id, params=param_items, metrics=metric_items, tags=tag_items)

        with tempfile.TemporaryDirectory(prefix="credit_loss_stress_") as tmp_str:
            tmp_dir = Path(tmp_str)
            csv_path = tmp_dir / STRESS_TEST_CSV_ARTIFACT
            stress_results_to_frame(results).write_csv(csv_path)
            client.log_artifact(run_id, str(csv_path))

            json_path = tmp_dir / STRESS_TEST_SUMMARY_ARTIFACT
            json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            client.log_artifact(run_id, str(json_path))

        if created_new:
            client.set_terminated(run_id, status="FINISHED")
    except Exception:
        if created_new:
            client.set_terminated(run_id, status="FAILED")
        raise

    return run_id
