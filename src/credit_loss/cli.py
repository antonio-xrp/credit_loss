"""Interfaz de línea de comandos para credit-loss."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import polars as pl

from credit_loss.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, AppConfig, load_config
from credit_loss.data import (
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    TARGETS_PARQUET_NAME,
    build_split,
    prepare_interim_datasets,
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
    return parser


def _run_prepare(config: AppConfig, *, force: bool) -> None:
    manifest = prepare_interim_datasets(config, force=force)
    interim_dir = (
        config.paths.interim_dir
        if config.paths.interim_dir.is_absolute()
        else PROJECT_ROOT / config.paths.interim_dir
    )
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

    parser.error(f"Comando no reconocido: {args.command}")
