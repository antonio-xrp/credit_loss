"""Interfaz de línea de comandos para credit-loss."""

from __future__ import annotations

import argparse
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


def _resolve_interim_dir(config: AppConfig) -> Path:
    return (
        config.paths.interim_dir
        if config.paths.interim_dir.is_absolute()
        else PROJECT_ROOT / config.paths.interim_dir
    )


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
        help="Entrena ECLSystem con CV OOF sobre train y evalúa OOF y test.",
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
) -> None:
    x_train, y_train, x_test, y_test, header = _load_split_frames(
        config, sample_size_override=sample_size
    )
    eff_profile: PolicyProfile = policy_profile or config.modeling.policy_profile
    pol_lbl = "identity" if no_calibration else eff_profile
    print(f"train | {header} | policy={pol_lbl}")

    families: list[ModelFamily]
    if compare_baseline:
        families = ["linear_baseline", "hist_gbdt"]
    else:
        families = [model_family or config.modeling.model_family]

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


def _run_stress_test(
    config: AppConfig,
    *,
    mode: StressMode,
    policy_profile: PolicyProfile | None,
    model_family: ModelFamily | None,
    sample_size: int | None,
    output_csv: Path | None,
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
        )
        return

    parser.error(f"Comando no reconocido: {args.command}")
