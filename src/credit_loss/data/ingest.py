"""Ingesta Polars CSV -> Parquet tipado en una sola pasada y manifiesto trazable."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from credit_loss.config import PROJECT_ROOT, AppConfig
from credit_loss.data.schema import (
    ORIGINATION_COLUMNS,
    ORIGINATION_POLARS_SCHEMA,
    PERFORMANCE_COLUMNS,
    PERFORMANCE_POLARS_SCHEMA,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    assert_no_leakage_columns,
    validate_raw_columns,
)
from credit_loss.data.targets import (
    TARGET_FORMULA_ID,
    compute_real_targets,
    validate_target_invariants,
)

ORIGINATION_PARQUET_NAME = "origination.parquet"
TARGETS_PARQUET_NAME = "targets.parquet"
MANIFEST_NAME = "dataset_manifest.json"


class DatasetManifest(BaseModel):
    """Resumen inmutable y verificable del dataset preparado en data/interim/."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    raw_x_sha256: str
    raw_target_sha256: str
    n_rows: int
    n_defaults: int
    default_rate: float
    total_funded_amnt: float
    total_ead_real_defaults: float
    total_recoveries_implied_defaults: float
    total_ecl_real: float
    weighted_lgd_defaults: float
    target_formula: str
    origination_columns: list[str]
    origination_parquet: str
    targets_parquet: str


def _resolve_path(path: Path, base_dir: Path = PROJECT_ROOT) -> Path:
    return path if path.is_absolute() else (base_dir / path)


def _display_path(path: Path, base_dir: Path) -> str:
    return str(path.relative_to(base_dir)) if path.is_relative_to(base_dir) else str(path)


def compute_file_sha256(path: Path) -> str:
    """Calcula el hash SHA-256 de un archivo usando hashlib.file_digest (C nativo)."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_cached_manifest(
    manifest_path: Path,
    origination_path: Path,
    targets_path: Path,
    *,
    raw_x_sha256: str,
    raw_target_sha256: str,
) -> DatasetManifest | None:
    if not (manifest_path.is_file() and origination_path.is_file() and targets_path.is_file()):
        return None
    existing = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if (
        existing.raw_x_sha256 == raw_x_sha256
        and existing.raw_target_sha256 == raw_target_sha256
        and existing.target_formula == TARGET_FORMULA_ID
    ):
        return existing
    return None


def _validate_raw_headers(raw_x_path: Path, raw_target_path: Path) -> None:
    try:
        x_cols = pl.scan_csv(raw_x_path, n_rows=0).collect_schema().names()
        t_cols = pl.scan_csv(raw_target_path, n_rows=0).collect_schema().names()
    except pl.exceptions.NoDataError as exc:
        raise ValueError("Uno de los archivos CSV está vacío o sin cabecera.") from exc

    validate_raw_columns(x_cols)
    if t_cols != [TARGET_COLUMN]:
        raise ValueError(f"Cabecera inválida en target.csv: esperada={['y']}, recibida={t_cols}")


def _build_manifest(
    targets_df: pl.DataFrame,
    *,
    raw_x_sha256: str,
    raw_target_sha256: str,
    origination_path: Path,
    targets_path: Path,
    base_dir: Path,
) -> DatasetManifest:
    is_default = pl.col(TARGET_COLUMN) == 1
    agg = targets_df.select(
        n_rows=pl.len(),
        n_defaults=is_default.sum(),
        total_funded_amnt=pl.col("funded_amnt").sum(),
        total_ead_defaults=pl.col("ead_real").filter(is_default).sum(),
        total_rec_defaults=pl.col("recoveries_implied").filter(is_default).sum(),
        total_ecl_real=pl.col("ecl_real").sum(),
    ).row(0, named=True)

    n_rows = int(agg["n_rows"])
    n_defaults = int(agg["n_defaults"])
    total_ead_defaults = float(agg["total_ead_defaults"] or 0.0)
    total_rec_defaults = float(agg["total_rec_defaults"] or 0.0)
    total_ecl_real = float(agg["total_ecl_real"] or 0.0)
    weighted_lgd = total_ecl_real / total_ead_defaults if total_ead_defaults > 0.0 else 0.0

    return DatasetManifest(
        raw_x_sha256=raw_x_sha256,
        raw_target_sha256=raw_target_sha256,
        n_rows=n_rows,
        n_defaults=n_defaults,
        default_rate=round(n_defaults / n_rows, 8),
        total_funded_amnt=round(float(agg["total_funded_amnt"] or 0.0), 2),
        total_ead_real_defaults=round(total_ead_defaults, 2),
        total_recoveries_implied_defaults=round(total_rec_defaults, 2),
        total_ecl_real=round(total_ecl_real, 2),
        weighted_lgd_defaults=round(weighted_lgd, 6),
        target_formula=TARGET_FORMULA_ID,
        origination_columns=list(ORIGINATION_COLUMNS),
        origination_parquet=_display_path(origination_path, base_dir),
        targets_parquet=_display_path(targets_path, base_dir),
    )


def prepare_interim_datasets(
    config: AppConfig,
    *,
    force: bool = False,
    base_dir: Path = PROJECT_ROOT,
) -> DatasetManifest:
    """Convierte X.csv y target.csv en origination.parquet, targets.parquet y manifiesto."""
    raw_x_path = _resolve_path(config.paths.raw_x, base_dir)
    raw_target_path = _resolve_path(config.paths.raw_target, base_dir)
    interim_dir = _resolve_path(config.paths.interim_dir, base_dir)

    if not raw_x_path.is_file():
        raise FileNotFoundError(f"No se encontró X.csv en: {raw_x_path}")
    if not raw_target_path.is_file():
        raise FileNotFoundError(f"No se encontró target.csv en: {raw_target_path}")

    origination_path = interim_dir / ORIGINATION_PARQUET_NAME
    targets_path = interim_dir / TARGETS_PARQUET_NAME
    manifest_path = interim_dir / MANIFEST_NAME

    raw_x_sha256 = compute_file_sha256(raw_x_path)
    raw_target_sha256 = compute_file_sha256(raw_target_path)

    if not force:
        cached = _load_cached_manifest(
            manifest_path,
            origination_path,
            targets_path,
            raw_x_sha256=raw_x_sha256,
            raw_target_sha256=raw_target_sha256,
        )
        if cached is not None:
            return cached

    _validate_raw_headers(raw_x_path, raw_target_path)

    # Lectura única de X.csv excluyendo `grade` desde el parser Rust de Polars.
    raw_x_schema = {**ORIGINATION_POLARS_SCHEMA, **PERFORMANCE_POLARS_SCHEMA}
    x_df = pl.read_csv(
        raw_x_path,
        columns=[*ORIGINATION_COLUMNS, *PERFORMANCE_COLUMNS],
        schema_overrides=raw_x_schema,
    ).with_row_index(ROW_ID_COLUMN)
    y_df = pl.read_csv(raw_target_path, schema_overrides={TARGET_COLUMN: pl.Int8()})

    if x_df.height != y_df.height:
        raise ValueError(
            f"Desalineación de filas entre X.csv ({x_df.height}) y target.csv ({y_df.height})."
        )
    if x_df.height == 0:
        raise ValueError("Los archivos CSV no contienen registros.")

    assert_no_leakage_columns(ORIGINATION_COLUMNS)
    perf_with_y = x_df.select(
        [ROW_ID_COLUMN, "funded_amnt", "issue_date_year", "issue_date_month", *PERFORMANCE_COLUMNS]
    ).hstack(y_df)
    targets_df = compute_real_targets(perf_with_y).select(
        [
            ROW_ID_COLUMN,
            TARGET_COLUMN,
            "issue_ym",
            pl.col("funded_amnt").cast(pl.Float64),
            *PERFORMANCE_COLUMNS,
            "ead_real",
            "recoveries_implied",
            "lgd_real",
            "ecl_real",
        ]
    )
    validate_target_invariants(targets_df)

    interim_dir.mkdir(parents=True, exist_ok=True)
    x_df.select([ROW_ID_COLUMN, *ORIGINATION_COLUMNS]).write_parquet(origination_path)
    targets_df.write_parquet(targets_path)

    manifest = _build_manifest(
        targets_df,
        raw_x_sha256=raw_x_sha256,
        raw_target_sha256=raw_target_sha256,
        origination_path=origination_path,
        targets_path=targets_path,
        base_dir=base_dir,
    )
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest
