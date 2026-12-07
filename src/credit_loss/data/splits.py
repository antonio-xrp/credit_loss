"""Splits reproducibles train/test con scikit-learn gobernados por una única SEED."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from sklearn.model_selection import train_test_split

from credit_loss.config import SplitStrategy
from credit_loss.data.schema import ROW_ID_COLUMN, TARGET_COLUMN


@dataclass(frozen=True, slots=True)
class SplitIndices:
    """Índices determinísticos de train y test junto con sus metadatos."""

    train_ids: pl.Series
    test_ids: pl.Series
    seed: int
    strategy: SplitStrategy
    test_size: float
    sample_size: int | None

    @property
    def n_train(self) -> int:
        return self.train_ids.len()

    @property
    def n_test(self) -> int:
        return self.test_ids.len()


def _assert_both_classes(y_values: np.ndarray, split_name: str) -> None:
    has_zero = bool((y_values == 0).any())
    has_one = bool((y_values == 1).any())
    if not (has_zero and has_one):
        found = {cls for cls, present in ((0, has_zero), (1, has_one)) if present}
        raise ValueError(
            f"El conjunto '{split_name}' no contiene ambas clases (0 y 1): encontradas={found}"
        )


def build_split(
    targets: pl.DataFrame,
    *,
    seed: int,
    strategy: SplitStrategy,
    test_size: float,
    sample_size: int | None = None,
) -> SplitIndices:
    """Construye partición determinística train/test con train_test_split sin mutar los datos."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size debe estar en (0, 1); recibido={test_size}")
    if strategy not in ("stratified", "random", "temporal"):
        raise ValueError(f"Estrategia de split no soportada: {strategy}")

    is_temporal = strategy == "temporal"
    required = (
        [ROW_ID_COLUMN, TARGET_COLUMN, "issue_ym"]
        if is_temporal
        else [
            ROW_ID_COLUMN,
            TARGET_COLUMN,
        ]
    )
    missing = sorted(set(required) - set(targets.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas para split '{strategy}': {missing}")

    working = targets.select(required)
    if is_temporal:
        working = working.sort(["issue_ym", ROW_ID_COLUMN])
    elif not working[ROW_ID_COLUMN].is_sorted():
        working = working.sort(ROW_ID_COLUMN)

    n_rows = working.height
    if n_rows < 4:
        raise ValueError(f"Se requieren al menos 4 filas para generar split; recibidas={n_rows}")

    row_ids = working[ROW_ID_COLUMN].to_numpy()
    y_vals = working[TARGET_COLUMN].to_numpy()

    effective_sample = sample_size
    if sample_size is not None:
        if sample_size < 4:
            raise ValueError(f"sample_size debe ser >= 4; recibido={sample_size}")
        if sample_size < n_rows:
            positions = np.arange(n_rows, dtype=np.int64)
            sampled_pos, _ = train_test_split(
                positions,
                train_size=sample_size,
                random_state=seed,
                stratify=y_vals if strategy == "stratified" else None,
            )
            # En temporal preservamos el orden cronológico original de las posiciones muestreadas.
            if is_temporal:
                sampled_pos = np.sort(sampled_pos)
            row_ids = row_ids[sampled_pos]
            y_vals = y_vals[sampled_pos]
        else:
            effective_sample = None

    train_arr, test_arr, y_train, y_test = train_test_split(
        row_ids,
        y_vals,
        test_size=test_size,
        shuffle=not is_temporal,
        random_state=None if is_temporal else seed,
        stratify=y_vals if strategy == "stratified" else None,
    )

    _assert_both_classes(y_train, "train")
    _assert_both_classes(y_test, "test")

    train_sorted = np.sort(train_arr).astype(np.uint32, copy=False)
    test_sorted = np.sort(test_arr).astype(np.uint32, copy=False)

    return SplitIndices(
        train_ids=pl.Series(ROW_ID_COLUMN, train_sorted, dtype=pl.UInt32),
        test_ids=pl.Series(ROW_ID_COLUMN, test_sorted, dtype=pl.UInt32),
        seed=seed,
        strategy=strategy,
        test_size=test_size,
        sample_size=effective_sample,
    )
