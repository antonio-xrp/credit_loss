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
from credit_loss.evaluation import evaluate_predictions, format_evaluation_report
from credit_loss.modeling import ECLSystem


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
    compare_baseline: bool,
    sample_size: int | None,
) -> None:
    x_train, y_train, x_test, y_test, header = _load_split_frames(
        config, sample_size_override=sample_size
    )
    print(f"train | {header}")

    families: list[ModelFamily]
    if compare_baseline:
        families = ["linear_baseline", "hist_gbdt"]
    else:
        families = [model_family or config.modeling.model_family]

    for fam in families:
        t0 = time.perf_counter()
        system = ECLSystem(seed=config.seed, modeling=config.modeling, model_family=fam)
        oof_preds = system.fit_with_oof(x_train, y_train)
        test_preds = system.predict(x_test)
        elapsed = time.perf_counter() - t0

        oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
        test_report = evaluate_predictions(y_test, test_preds, config.regulatory)
        print(f"\n--- Familia: {fam} ({elapsed:.1f}s) ---")
        print(format_evaluation_report(f"{fam} | OOF", oof_report))
        print(format_evaluation_report(f"{fam} | TEST", test_report))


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
            compare_baseline=args.compare_baseline,
            sample_size=args.sample_size,
        )
        return

    parser.error(f"Comando no reconocido: {args.command}")
