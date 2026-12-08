"""Comparación Pareto, puerta regulatoria de promoción y gestión de aliases @champion."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.exceptions import MlflowException

from credit_loss.config import PROJECT_ROOT, AppConfig, PolicyProfile
from credit_loss.registry.bundle import (
    BundleManifest,
    PromotionBlockedError,
    activate_staged_bundle,
)
from credit_loss.registry.lineage import resolve_path
from credit_loss.registry.tracking import BUNDLE_ARTIFACT_PATH, create_mlflow_client


@dataclass(frozen=True, slots=True)
class CandidateSummary:
    """Resumen auditable de una corrida de entrenamiento registrada en MLflow."""

    run_id: str
    run_name: str
    model_family: str
    policy_profile: str
    policy_name: str
    gate_status: str
    oof_gate_status: str
    test_gate_status: str
    promotable: bool
    has_bundle_artifact: bool
    seed: int | None
    split_strategy: str
    sample_scope: str
    test_ecl_real_total: float | None
    test_ecl_estimated_total: float | None
    test_coverage_ratio: float | None
    test_underestimation_rate: float | None
    test_mae_ecl: float | None
    test_mape_ecl_defaults: float | None
    test_pd_roc_auc: float | None
    reasons: str


@dataclass(frozen=True, slots=True)
class PromotionResult:
    """Resultado de una promoción exitosa en MLflow Model Registry y bundle local."""

    run_id: str
    registered_model_name: str
    model_version: str
    profile_alias: str
    active_champion_alias: str | None
    policy_profile: str
    model_family: str
    exported_bundle_dir: Path | None
    manifest: BundleManifest | None


def _run_to_candidate(run: Run) -> CandidateSummary:
    tags = run.data.tags
    params = run.data.params
    metrics = run.data.metrics
    seed_raw = params.get("seed")
    seed_val = int(seed_raw) if (seed_raw is not None and seed_raw.isdigit()) else None
    return CandidateSummary(
        run_id=run.info.run_id,
        run_name=run.info.run_name or run.info.run_id[:8],
        model_family=tags.get("model_family", params.get("modeling.model_family", "unknown")),
        policy_profile=tags.get("policy_profile", params.get("modeling.policy_profile", "unknown")),
        policy_name=tags.get("policy_name", params.get("modeling.policy_name", "unknown")),
        gate_status=tags.get("gate_status", "DISQUALIFIED"),
        oof_gate_status=tags.get("oof_gate_status", "DISQUALIFIED"),
        test_gate_status=tags.get("test_gate_status", "DISQUALIFIED"),
        promotable=tags.get("promotable") == "true",
        has_bundle_artifact=tags.get("has_bundle_artifact") == "true",
        seed=seed_val,
        split_strategy=tags.get("split_strategy", params.get("split.strategy", "unknown")),
        sample_scope=tags.get("sample_scope", "unknown"),
        test_ecl_real_total=metrics.get("test_ecl_real_total"),
        test_ecl_estimated_total=metrics.get("test_ecl_estimated_total"),
        test_coverage_ratio=metrics.get("test_coverage_ratio"),
        test_underestimation_rate=metrics.get("test_underestimation_rate"),
        test_mae_ecl=metrics.get("test_mae_ecl"),
        test_mape_ecl_defaults=metrics.get("test_mape_ecl_defaults"),
        test_pd_roc_auc=metrics.get("test_pd_roc_auc"),
        reasons=tags.get("gate_reasons", ""),
    )


def _passes_numeric_gate(
    metrics: dict[str, float],
    *,
    prefix: str,
    config: AppConfig,
) -> tuple[bool, str | None]:
    real = metrics.get(f"{prefix}_ecl_real_total")
    est = metrics.get(f"{prefix}_ecl_estimated_total")
    under = metrics.get(f"{prefix}_underestimation_rate")
    if real is None or est is None or under is None:
        return False, f"Faltan métricas regulatorias obligatorias ({prefix}_*)."

    passes_cov = est > real if config.regulatory.require_strict_total_coverage else est >= real
    if not passes_cov:
        return (
            False,
            f"[{prefix.upper()}] Cobertura insuficiente: est={est:,.2f} vs real={real:,.2f}.",
        )
    if under > config.regulatory.max_underestimation_rate:
        return (
            False,
            f"[{prefix.upper()}] Subestimación {under:.2%} > "
            f"{config.regulatory.max_underestimation_rate:.2%}.",
        )
    return True, None


def _assert_run_promotable(client: MlflowClient, run: Run, config: AppConfig) -> None:
    """Defensa en profundidad: bloquea cualquier run DISQUALIFIED, incompleto o sin bundle."""
    tags = run.data.tags
    metrics = run.data.metrics
    reasons: list[str] = []

    if tags.get("run_kind") != "training":
        reasons.append(f"run_kind='{tags.get('run_kind')}' no es una corrida de entrenamiento.")
    if tags.get("gate_status") != "PASS" or tags.get("promotable") != "true":
        tag_reason = tags.get("gate_reasons", "puerta regulatoria no superada")
        reasons.append(
            f"Corrida marcada como {tags.get('gate_status', 'DESCONOCIDO')} ({tag_reason})."
        )

    ok_test, msg_test = _passes_numeric_gate(metrics, prefix="test", config=config)
    if not ok_test and msg_test:
        reasons.append(msg_test)

    if config.registry.require_oof_and_test_pass:
        ok_oof, msg_oof = _passes_numeric_gate(metrics, prefix="oof", config=config)
        if not ok_oof and msg_oof:
            reasons.append(msg_oof)

    if reasons:
        raise PromotionBlockedError(
            f"Promoción bloqueada para run_id={run.info.run_id}: " + " ".join(reasons)
        )

    artifacts = client.list_artifacts(run.info.run_id, path=BUNDLE_ARTIFACT_PATH)
    if not artifacts:
        raise PromotionBlockedError(
            f"Promoción bloqueada para run_id={run.info.run_id}: "
            f"no contiene artefacto '{BUNDLE_ARTIFACT_PATH}/'."
        )


def list_pareto_candidates(
    config: AppConfig,
    *,
    profile: PolicyProfile | None = None,
    only_pass: bool = False,
    sample_scope: str | None = None,
    base_dir: Path = PROJECT_ROOT,
) -> list[CandidateSummary]:
    """Lista corridas de entrenamiento registradas en MLflow ordenadas por ECL total."""
    client, _ = create_mlflow_client(config, base_dir=base_dir)
    exp = client.get_experiment_by_name(config.registry.experiment_name)
    if exp is None:
        return []

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="tags.run_kind = 'training'",
        max_results=500,
    )
    candidates: list[CandidateSummary] = []
    for run in runs:
        cand = _run_to_candidate(run)
        if profile is not None and cand.policy_profile != profile:
            continue
        if sample_scope is not None and cand.sample_scope != sample_scope:
            continue
        if only_pass and not (cand.gate_status == "PASS" and cand.promotable):
            continue
        candidates.append(cand)

    candidates.sort(
        key=lambda c: (
            0 if c.gate_status == "PASS" else 1,
            c.test_ecl_estimated_total if c.test_ecl_estimated_total is not None else float("inf"),
            c.test_mae_ecl if c.test_mae_ecl is not None else float("inf"),
        )
    )
    return candidates


def select_best_candidate(
    candidates: Sequence[CandidateSummary],
    *,
    profile: PolicyProfile,
) -> CandidateSummary:
    """Selecciona el mejor candidato PASS en la frontera Pareto para el perfil pedido."""
    eligible = [
        c
        for c in candidates
        if c.gate_status == "PASS"
        and c.promotable
        and c.has_bundle_artifact
        and c.policy_profile == profile
        and c.test_ecl_estimated_total is not None
        and c.test_mae_ecl is not None
    ]
    if not eligible:
        raise PromotionBlockedError(
            f"No existen corridas PASS promovibles con bundle para el perfil '{profile}'."
        )

    if profile == "capital_optimal":
        return min(
            eligible,
            key=lambda c: (
                c.test_ecl_estimated_total or float("inf"),
                c.test_mae_ecl or float("inf"),
            ),
        )
    return min(
        eligible,
        key=lambda c: (
            c.test_mae_ecl or float("inf"),
            c.test_mape_ecl_defaults if c.test_mape_ecl_defaults is not None else float("inf"),
            c.test_ecl_estimated_total or float("inf"),
        ),
    )


def _ensure_registered_model(client: MlflowClient, name: str) -> None:
    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name)


def _extract_stress_summary(run: Run) -> dict[str, Any] | None:
    raw = run.data.tags.get("stress_test_summary_json")
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def promote_run(
    config: AppConfig,
    *,
    run_id: str | None = None,
    profile: PolicyProfile | None = None,
    sample_scope: str | None = None,
    set_active_champion: bool = True,
    export_bundle: bool = True,
    champion_dir: Path | None = None,
    base_dir: Path = PROJECT_ROOT,
) -> PromotionResult:
    """Promueve un run PASS en MLflow Model Registry y exporta models/champion/."""
    client, _ = create_mlflow_client(config, base_dir=base_dir)

    if run_id is None:
        eff_profile: PolicyProfile = profile or config.modeling.policy_profile
        candidates = list_pareto_candidates(
            config,
            profile=eff_profile,
            only_pass=True,
            sample_scope=sample_scope,
            base_dir=base_dir,
        )
        chosen = select_best_candidate(candidates, profile=eff_profile)
        target_run_id = chosen.run_id
    else:
        target_run_id = run_id

    try:
        run = client.get_run(target_run_id)
    except MlflowException as exc:
        raise PromotionBlockedError(
            f"No existe el run_id '{target_run_id}' en el tracking store de MLflow."
        ) from exc

    _assert_run_promotable(client, run, config)

    cand = _run_to_candidate(run)
    model_name = config.registry.registered_model_name
    _ensure_registered_model(client, model_name)

    source_uri = f"{run.info.artifact_uri.rstrip('/')}/{BUNDLE_ARTIFACT_PATH}"
    mv_tags = {
        "gate_status": "PASS",
        "model_family": cand.model_family,
        "policy_profile": cand.policy_profile,
        "policy_name": cand.policy_name,
        "sample_scope": cand.sample_scope,
        "split_strategy": cand.split_strategy,
    }
    if cand.seed is not None:
        mv_tags["seed"] = str(cand.seed)

    mv = client.create_model_version(
        name=model_name,
        source=source_uri,
        run_id=target_run_id,
        tags=mv_tags,
        description=(
            f"Promovido ({cand.model_family} | {cand.policy_profile} | "
            f"scope={cand.sample_scope} | gate=PASS)"
        ),
    )

    profile_alias = f"{config.registry.champion_alias}_{cand.policy_profile}"
    client.set_registered_model_alias(model_name, profile_alias, mv.version)

    active_alias: str | None = None
    if set_active_champion:
        active_alias = config.registry.champion_alias
        client.set_registered_model_alias(model_name, active_alias, mv.version)

    exported_dir: Path | None = None
    manifest: BundleManifest | None = None
    if export_bundle:
        dest_dir = (
            champion_dir
            if champion_dir is not None
            else resolve_path(config.paths.champion_dir, base_dir=base_dir)
        )
        with tempfile.TemporaryDirectory(prefix="credit_loss_promote_") as tmp_str:
            downloaded = Path(
                client.download_artifacts(target_run_id, BUNDLE_ARTIFACT_PATH, dst_path=tmp_str)
            )
            manifest = activate_staged_bundle(
                source_bundle_dir=downloaded,
                target_dir=dest_dir,
                mlflow_run_id=target_run_id,
                registered_model_name=model_name,
                model_version=str(mv.version),
                alias=active_alias or profile_alias,
                stress_test_summary=_extract_stress_summary(run),
            )
        exported_dir = dest_dir

    return PromotionResult(
        run_id=target_run_id,
        registered_model_name=model_name,
        model_version=str(mv.version),
        profile_alias=profile_alias,
        active_champion_alias=active_alias,
        policy_profile=cand.policy_profile,
        model_family=cand.model_family,
        exported_bundle_dir=exported_dir,
        manifest=manifest,
    )


def format_pareto_table(candidates: Sequence[CandidateSummary]) -> str:
    """Formatea una tabla comparativa Pareto para inspección por CLI."""
    if not candidates:
        return "No hay corridas de entrenamiento registradas en MLflow."

    lines = [
        "=== Candidatos Registrados en MLflow (Frontera Pareto) ===",
        (
            f"{'RunID':10s} {'Gate':12s} {'Scope':8s} {'Modelo':15s} {'Perfil':16s} "
            f"| {'ECL_est($)':>15s} | {'Cov(x)':>7s} | {'Under':>6s} "
            f"| {'MAE($)':>8s} | {'MAPE_d':>7s} | {'AUC':>6s}"
        ),
    ]
    for c in candidates:
        ecl_s = f"{c.test_ecl_estimated_total:,.2f}" if c.test_ecl_estimated_total else "n/a"
        cov_s = f"{c.test_coverage_ratio:7.4f}" if c.test_coverage_ratio is not None else "    n/a"
        und_s = (
            f"{c.test_underestimation_rate:6.2%}"
            if c.test_underestimation_rate is not None
            else "   n/a"
        )
        mae_s = f"{c.test_mae_ecl:8.2f}" if c.test_mae_ecl is not None else "     n/a"
        mape_s = (
            f"{c.test_mape_ecl_defaults:7.2%}"
            if c.test_mape_ecl_defaults is not None
            else "    n/a"
        )
        auc_s = f"{c.test_pd_roc_auc:6.4f}" if c.test_pd_roc_auc is not None else "   n/a"
        lines.append(
            f"{c.run_id[:10]:10s} {c.gate_status:12s} {c.sample_scope:8s} "
            f"{c.model_family:15s} {c.policy_profile:16s} "
            f"| {ecl_s:>15s} | {cov_s} | {und_s} | {mae_s} | {mape_s} | {auc_s}"
        )
    return "\n".join(lines)
