"""Interfaz de línea de comandos para credit-loss."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from credit_loss.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    AppConfig,
    ModelFamily,
    PolicyProfile,
    load_config,
)
from credit_loss.data import (
    ORIGINATION_PARQUET_NAME,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TARGETS_PARQUET_NAME,
    build_split,
    prepare_interim_datasets,
)
from credit_loss.evaluation import (
    StressMode,
    build_stress_scenarios,
    evaluate_predictions,
    format_evaluation_report,
    format_stress_test_summary,
    run_stress_test,
    stress_results_to_frame,
)
from credit_loss.modeling import ECLSystem, IdentityPolicy
from credit_loss.registry.bundle import (
    BundleIntegrityError,
    PromotionBlockedError,
    verify_champion_bundle,
)
from credit_loss.registry.lineage import resolve_path


def _resolve_interim_dir(config: AppConfig) -> Path:
    return resolve_path(config.paths.interim_dir, PROJECT_ROOT)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit-loss",
        description="Modelo local de riesgo de crédito (ECL = PD × LGD × EAD).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Ruta al archivo YAML de configuración.",
    )
    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Convierte X.csv/target.csv a Parquet tipado, targets reales y valida split.",
    )
    prepare_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    prepare_parser.add_argument(
        "--force",
        action="store_true",
        help="Regenera los Parquet aunque los hashes SHA-256 no hayan cambiado.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Entrena ECLSystem con CV OOF sobre train, evalúa OOF/test y registra en MLflow.",
    )
    train_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    train_parser.add_argument(
        "--model-family",
        choices=["hist_gbdt", "linear_baseline"],
        default=None,
        help="Sobrescribe la familia de modelo declarada en config.yaml.",
    )
    train_parser.add_argument(
        "--policy-profile",
        choices=["capital_optimal", "accuracy_optimal"],
        default=None,
        help="Sobrescribe el perfil de política conservadora declarado en config.yaml.",
    )
    train_parser.add_argument(
        "--no-calibration",
        action="store_true",
        help="Usa IdentityPolicy (ECL_raw sin calibración conservadora) para diagnóstico.",
    )
    train_parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Evalúa también linear_baseline junto con hist_gbdt para comparación directa.",
    )
    train_parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override temporal del tamaño muestral antes del split (para pruebas rápidas).",
    )
    train_parser.add_argument(
        "--no-track",
        action="store_true",
        help="Desactiva el registro en MLflow local para corridas desechables.",
    )
    train_parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Nombre personalizado de la corrida en MLflow.",
    )
    train_parser.add_argument(
        "--promote",
        action="store_true",
        help="Promueve automáticamente a @champion y exporta models/champion/ si es PASS.",
    )

    stress_parser = subparsers.add_parser(
        "stress-test",
        help="Ejecuta stress-test determinístico multi-seed y multi-split.",
    )
    stress_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    scope_group = stress_parser.add_mutually_exclusive_group()
    scope_group.add_argument(
        "--matrix-only",
        action="store_true",
        help="Ejecuta únicamente la matriz muestral multi-seed/multi-split.",
    )
    scope_group.add_argument(
        "--full-only",
        action="store_true",
        help="Ejecuta únicamente los escenarios sobre el 100% de la cartera.",
    )
    stress_parser.add_argument(
        "--policy-profile",
        choices=["capital_optimal", "accuracy_optimal"],
        default=None,
        help="Sobrescribe el perfil de política conservadora.",
    )
    stress_parser.add_argument(
        "--model-family",
        choices=["hist_gbdt", "linear_baseline"],
        default=None,
        help="Sobrescribe la familia de modelo.",
    )
    stress_parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Override del tamaño muestral de la matriz (útil para pruebas smoke).",
    )
    stress_parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Ruta opcional para exportar la tabla de resultados en CSV.",
    )
    stress_parser.add_argument(
        "--no-track",
        action="store_true",
        help="Desactiva el registro del stress-test en MLflow local.",
    )
    stress_parser.add_argument(
        "--attach-run-id",
        type=str,
        default=None,
        help="Adjunta el resumen y CSV del stress-test a un run_id de entrenamiento existente.",
    )

    promote_parser = subparsers.add_parser(
        "promote",
        help="Compara candidatos PASS en frontera Pareto, promueve @champion y exporta el bundle.",
    )
    promote_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    promote_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Identificador exacto de la corrida MLflow a promover.",
    )
    promote_parser.add_argument(
        "--profile",
        choices=["capital_optimal", "accuracy_optimal"],
        default=None,
        help="Perfil Pareto a seleccionar automáticamente cuando no se pasa --run-id.",
    )
    promote_parser.add_argument(
        "--sample-scope",
        type=str,
        default=None,
        help="Filtra candidatos por alcance muestral (p. ej. 'full' o 'n200000').",
    )
    promote_parser.add_argument(
        "--list-only",
        action="store_true",
        help="Muestra la tabla comparativa Pareto desde MLflow sin promover.",
    )
    promote_parser.add_argument(
        "--profile-alias-only",
        action="store_true",
        help="Actualiza solo @champion_<perfil> sin cambiar @champion ni models/champion/.",
    )
    promote_parser.add_argument(
        "--no-export",
        action="store_true",
        help="Actualiza el Model Registry en MLflow sin exportar models/champion/.",
    )
    promote_parser.add_argument(
        "--champion-dir",
        type=Path,
        default=None,
        help="Directorio destino opcional del bundle (por defecto paths.champion_dir).",
    )

    verify_parser = subparsers.add_parser(
        "verify-bundle",
        help="Valida integridad SHA-256, esquema y paridad del bundle models/champion/ sin MLflow.",
    )
    verify_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    verify_parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Directorio del bundle a verificar (por defecto paths.champion_dir).",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Levanta la API backend local FastAPI sobre el bundle models/champion/.",
    )
    serve_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Ruta al archivo YAML de configuración (opcional).",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host de escucha (por defecto api.host en config.yaml).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Puerto TCP de escucha (por defecto api.port en config.yaml).",
    )
    serve_parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Directorio del bundle a servir (por defecto paths.champion_dir).",
    )
    return parser


def _run_prepare(config: AppConfig, *, force: bool) -> None:
    manifest = prepare_interim_datasets(config, force=force)
    interim_dir = _resolve_interim_dir(config)
    split_cols = (
        [ROW_ID_COLUMN, TARGET_COLUMN, "issue_ym"]
        if config.split.strategy == "temporal"
        else [ROW_ID_COLUMN, TARGET_COLUMN]
    )
    targets = pl.read_parquet(interim_dir / TARGETS_PARQUET_NAME, columns=split_cols)
    split = build_split(
        targets,
        seed=config.seed,
        strategy=config.split.strategy,
        test_size=config.split.test_size,
        sample_size=config.split.sample_size,
    )
    print(
        f"prepare ok | filas={manifest.n_rows:,} | defaults={manifest.n_defaults:,} "
        f"({manifest.default_rate:.2%}) | ECL_real=${manifest.total_ecl_real:,.2f} "
        f"| LGD_w={manifest.weighted_lgd_defaults:.2%}"
    )
    print(
        f"split ({split.strategy}, seed={split.seed}) | "
        f"train={split.n_train:,} | test={split.n_test:,}"
    )
    print(f"sha256 | X={manifest.raw_x_sha256[:12]}… | target={manifest.raw_target_sha256[:12]}…")


def _load_split_frames(
    config: AppConfig,
    *,
    sample_size_override: int | None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, str]:
    interim_dir = _resolve_interim_dir(config)
    orig_path = interim_dir / ORIGINATION_PARQUET_NAME
    tgt_path = interim_dir / TARGETS_PARQUET_NAME
    if not (orig_path.is_file() and tgt_path.is_file()):
        raise FileNotFoundError(
            f"Faltan Parquet preparados en {interim_dir}. Ejecuta 'uv run credit-loss prepare'."
        )

    tgt_cols = [ROW_ID_COLUMN, TARGET_COLUMN, "funded_amnt", "ead_real", "lgd_real", "ecl_real"]
    if config.split.strategy == "temporal":
        tgt_cols.append("issue_ym")
    targets_all = pl.read_parquet(tgt_path, columns=tgt_cols)

    eff_sample = (
        sample_size_override if sample_size_override is not None else config.split.sample_size
    )
    split = build_split(
        targets_all,
        seed=config.seed,
        strategy=config.split.strategy,
        test_size=config.split.test_size,
        sample_size=eff_sample,
    )

    train_ids = split.train_ids.to_frame()
    test_ids = split.test_ids.to_frame()

    x_train = (
        pl.scan_parquet(orig_path)
        .join(train_ids.lazy(), on=ROW_ID_COLUMN, how="semi")
        .sort(ROW_ID_COLUMN)
        .collect()
    )
    y_train = targets_all.join(train_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)
    x_test = (
        pl.scan_parquet(orig_path)
        .join(test_ids.lazy(), on=ROW_ID_COLUMN, how="semi")
        .sort(ROW_ID_COLUMN)
        .collect()
    )
    y_test = targets_all.join(test_ids, on=ROW_ID_COLUMN, how="semi").sort(ROW_ID_COLUMN)
    header = (
        f"split={split.strategy} | seed={split.seed} | train={x_train.height:,} "
        f"| test={x_test.height:,} | include_issue_year={config.modeling.include_issue_year}"
    )
    return x_train, y_train, x_test, y_test, header


def _run_train(
    config: AppConfig,
    *,
    model_family: ModelFamily | None,
    policy_profile: PolicyProfile | None,
    no_calibration: bool,
    compare_baseline: bool,
    sample_size: int | None,
    no_track: bool,
    run_name: str | None,
    promote: bool,
) -> None:
    if promote and no_track:
        raise SystemExit("Error: --promote requiere tracking activo (no combinar con --no-track).")

    x_train, y_train, x_test, y_test, header = _load_split_frames(
        config, sample_size_override=sample_size
    )
    eff_profile: PolicyProfile = policy_profile or config.modeling.policy_profile
    pol_lbl = "identity" if no_calibration else eff_profile
    print(f"train | {header} | policy={pol_lbl} | track={'off' if no_track else 'mlflow'}")

    families: list[ModelFamily]
    if compare_baseline:
        families = ["linear_baseline", "hist_gbdt"]
    else:
        families = [model_family or config.modeling.model_family]

    last_tracked_id: str | None = None
    for fam in families:
        t0 = time.perf_counter()
        system = ECLSystem(
            seed=config.seed,
            modeling=config.modeling,
            model_family=fam,
            policy_profile=eff_profile,
            policy=IdentityPolicy() if no_calibration else None,
        )
        oof_preds = system.fit_with_oof(x_train, y_train)
        test_preds = system.predict(x_test)
        elapsed = time.perf_counter() - t0

        oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
        test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
        print(f"\n--- Familia: {fam} | Política: {system.policy.name} ({elapsed:.1f}s) ---")
        print(format_evaluation_report(f"{fam} | OOF", oof_report))
        print(format_evaluation_report(f"{fam} | TEST", test_report))

        if not no_track:
            from credit_loss.registry.tracking import log_training_run

            eff_name = f"{run_name}-{fam}" if (run_name and len(families) > 1) else run_name
            tracked = log_training_run(
                system=system,
                config=config,
                oof_report=oof_report,
                test_report=test_report,
                elapsed_seconds=elapsed,
                sample_size=sample_size,
                sample_frame=x_test,
                run_name=eff_name,
            )
            last_tracked_id = tracked.run_id
            print(
                f"  MLflow run_id={tracked.run_id} | gate={tracked.gate_status} "
                f"| promotable={tracked.promotable} | bundle_artifact={tracked.has_bundle_artifact}"
            )

    if promote and last_tracked_id is not None:
        from credit_loss.registry.promotion import promote_run

        try:
            res = promote_run(config, run_id=last_tracked_id)
        except PromotionBlockedError as exc:
            print(f"\nBLOQUEADO: {exc}", file=sys.stderr)
            raise SystemExit(2) from exc
        print(
            f"\nPromoción OK | model={res.registered_model_name} v{res.model_version} "
            f"| aliases=@{res.profile_alias}, @{res.active_champion_alias} "
            f"| bundle={res.exported_bundle_dir}"
        )


def _run_stress_test(
    config: AppConfig,
    *,
    mode: StressMode,
    policy_profile: PolicyProfile | None,
    model_family: ModelFamily | None,
    sample_size: int | None,
    output_csv: Path | None,
    no_track: bool,
    attach_run_id: str | None,
) -> None:
    interim_dir = _resolve_interim_dir(config)
    orig_path = interim_dir / ORIGINATION_PARQUET_NAME
    tgt_path = interim_dir / TARGETS_PARQUET_NAME
    if not (orig_path.is_file() and tgt_path.is_file()):
        raise FileNotFoundError(
            f"Faltan Parquet preparados en {interim_dir}. Ejecuta 'uv run credit-loss prepare'."
        )

    scenarios = build_stress_scenarios(
        config,
        mode=mode,
        policy_profile=policy_profile,
        model_family=model_family,
        sample_size_override=sample_size,
    )
    tgt_cols = [
        ROW_ID_COLUMN,
        TARGET_COLUMN,
        "funded_amnt",
        "ead_real",
        "lgd_real",
        "ecl_real",
        "issue_ym",
    ]
    x_all = pl.read_parquet(orig_path)
    targets_all = pl.read_parquet(tgt_path, columns=tgt_cols)

    print(
        f"stress-test | escenarios={len(scenarios)} | mode={mode} "
        f"| model={scenarios[0].model_family} | profile={scenarios[0].policy_profile}"
    )
    results = run_stress_test(x_all, targets_all, scenarios=scenarios, config=config)
    print(format_stress_test_summary(results))

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        stress_results_to_frame(results).write_csv(output_csv)
        print(f"\nCSV exportado en: {output_csv}")

    if not no_track:
        from credit_loss.registry.tracking import log_stress_test_run

        logged_id = log_stress_test_run(
            results=results,
            config=config,
            attach_run_id=attach_run_id,
        )
        mode_lbl = "adjuntado a" if attach_run_id else "registrado en"
        print(f"MLflow stress-test {mode_lbl} run_id={logged_id}")


def _run_promote(
    config: AppConfig,
    *,
    run_id: str | None,
    profile: PolicyProfile | None,
    sample_scope: str | None,
    list_only: bool,
    profile_alias_only: bool,
    no_export: bool,
    champion_dir: Path | None,
) -> None:
    from credit_loss.registry.promotion import (
        format_pareto_table,
        list_pareto_candidates,
        promote_run,
    )

    candidates = list_pareto_candidates(
        config,
        profile=profile if list_only else None,
        sample_scope=sample_scope,
    )
    print(format_pareto_table(candidates))
    if list_only:
        return

    try:
        res = promote_run(
            config,
            run_id=run_id,
            profile=profile,
            sample_scope=sample_scope,
            set_active_champion=not profile_alias_only,
            export_bundle=(not no_export) and (not profile_alias_only),
            champion_dir=champion_dir,
        )
    except PromotionBlockedError as exc:
        print(f"\nBLOQUEADO: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    aliases = (
        f"@{res.profile_alias}, @{res.active_champion_alias}"
        if res.active_champion_alias
        else f"@{res.profile_alias}"
    )
    print(
        f"\nPromoción OK | run_id={res.run_id} | model={res.registered_model_name} "
        f"v{res.model_version} | aliases={aliases}"
    )
    if res.exported_bundle_dir is not None:
        print(f"Bundle exportado y verificado en: {res.exported_bundle_dir}")


def _run_verify_bundle(config: AppConfig, *, bundle_dir: Path | None) -> None:
    target = (
        bundle_dir
        if bundle_dir is not None
        else resolve_path(config.paths.champion_dir, PROJECT_ROOT)
    )
    try:
        res = verify_champion_bundle(target)
    except BundleIntegrityError as exc:
        print(f"ERROR DE INTEGRIDAD DEL BUNDLE: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    m = res.manifest
    test_ecl = m.test_metrics.get("ecl_estimated_total")
    test_under = m.test_metrics.get("underestimation_rate")
    test_mae = m.test_metrics.get("mae_ecl")
    print(
        f"verify-bundle OK | dir={res.bundle_dir} | gate={m.gate_status} "
        f"| files={res.verified_files} (SHA-256 OK) | smoke_loans={res.n_smoke_loans} "
        f"| max_diff={res.max_abs_diff:.2e}"
    )
    print(
        f"  modelo={m.model_family} | perfil={m.policy_profile} ({m.policy_name}) "
        f"| version={m.model_version} (@{m.alias}) | run_id={m.mlflow_run_id} | seed={m.seed}"
    )
    if test_ecl is not None and test_under is not None and test_mae is not None:
        print(
            f"  TEST manifest: ECL_est=${test_ecl:,.2f} | subest={test_under:.2%} "
            f"| MAE=${test_mae:,.2f}"
        )


def _run_serve(
    config: AppConfig,
    *,
    host: str | None,
    port: int | None,
    bundle_dir: Path | None,
) -> None:
    import uvicorn

    from credit_loss.api.app import create_app
    from credit_loss.api.predictor import ChampionPredictor

    eff_host = host or config.api.host
    eff_port = port if port is not None else config.api.port
    target_dir = (
        bundle_dir
        if bundle_dir is not None
        else resolve_path(config.paths.champion_dir, PROJECT_ROOT)
    )

    try:
        predictor = ChampionPredictor.from_bundle_dir(
            target_dir,
            verify_checksums=config.api.verify_checksums_on_startup,
            max_batch_size=config.api.max_batch_size,
        )
    except BundleIntegrityError as exc:
        print(f"ERROR DE INTEGRIDAD DEL BUNDLE: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    m = predictor.bundle.manifest
    print(
        f"serve | http://{eff_host}:{eff_port} | bundle={target_dir} "
        f"| model={m.model_family} v{m.model_version} (@{m.alias}, {m.policy_profile})"
    )
    app = create_app(config, bundle_dir=target_dir, predictor=predictor)
    uvicorn.run(app, host=eff_host, port=eff_port)


def main(argv: Sequence[str] | None = None) -> None:
    """Punto de entrada del CLI credit-loss."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = load_config(getattr(args, "config", None) or DEFAULT_CONFIG_PATH)

    if args.command is None:
        print(
            f"credit-loss listo | seed={config.seed} | split={config.split.strategy} "
            f"| perfil={config.modeling.policy_profile}"
        )
        return

    if args.command == "prepare":
        _run_prepare(config, force=args.force)
        return

    if args.command == "train":
        _run_train(
            config,
            model_family=args.model_family,
            policy_profile=args.policy_profile,
            no_calibration=args.no_calibration,
            compare_baseline=args.compare_baseline,
            sample_size=args.sample_size,
            no_track=args.no_track,
            run_name=args.run_name,
            promote=args.promote,
        )
        return

    if args.command == "stress-test":
        mode: StressMode = "matrix" if args.matrix_only else ("full" if args.full_only else "all")
        _run_stress_test(
            config,
            mode=mode,
            policy_profile=args.policy_profile,
            model_family=args.model_family,
            sample_size=args.sample_size,
            output_csv=args.output_csv,
            no_track=args.no_track,
            attach_run_id=args.attach_run_id,
        )
        return

    if args.command == "promote":
        _run_promote(
            config,
            run_id=args.run_id,
            profile=args.profile,
            sample_scope=args.sample_scope,
            list_only=args.list_only,
            profile_alias_only=args.profile_alias_only,
            no_export=args.no_export,
            champion_dir=args.champion_dir,
        )
        return

    if args.command == "verify-bundle":
        _run_verify_bundle(config, bundle_dir=args.bundle_dir)
        return

    if args.command == "serve":
        _run_serve(
            config,
            host=args.host,
            port=args.port,
            bundle_dir=args.bundle_dir,
        )
        return

    parser.error(f"Comando no reconocido: {args.command}")
