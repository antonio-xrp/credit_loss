"""Capa de datos, esquema anti-leakage, targets reales y splits determinísticos."""

from credit_loss.data.ingest import (
    MANIFEST_NAME,
    ORIGINATION_PARQUET_NAME,
    TARGETS_PARQUET_NAME,
    DatasetManifest,
    compute_file_sha256,
    prepare_interim_datasets,
)
from credit_loss.data.schema import (
    ALL_RAW_X_COLUMNS,
    FORBIDDEN_COLUMNS,
    LEAKAGE_COLUMNS,
    ORIGINATION_COLUMNS,
    ORIGINATION_POLARS_SCHEMA,
    PERFORMANCE_COLUMNS,
    PERFORMANCE_POLARS_SCHEMA,
    ROW_ID_COLUMN,
    TARGET_COLUMN,
    OriginationLoan,
    assert_no_leakage_columns,
    validate_raw_columns,
)
from credit_loss.data.splits import SplitIndices, build_split
from credit_loss.data.targets import (
    TARGET_FORMULA_ID,
    compute_real_targets,
    validate_target_invariants,
)

__all__ = [
    "ALL_RAW_X_COLUMNS",
    "DatasetManifest",
    "FORBIDDEN_COLUMNS",
    "LEAKAGE_COLUMNS",
    "MANIFEST_NAME",
    "ORIGINATION_COLUMNS",
    "ORIGINATION_PARQUET_NAME",
    "ORIGINATION_POLARS_SCHEMA",
    "OriginationLoan",
    "PERFORMANCE_COLUMNS",
    "PERFORMANCE_POLARS_SCHEMA",
    "ROW_ID_COLUMN",
    "SplitIndices",
    "TARGET_COLUMN",
    "TARGET_FORMULA_ID",
    "TARGETS_PARQUET_NAME",
    "assert_no_leakage_columns",
    "build_split",
    "compute_file_sha256",
    "compute_real_targets",
    "prepare_interim_datasets",
    "validate_raw_columns",
    "validate_target_invariants",
]
