"""Carga y validación estricta de la configuración central del proyecto."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

SplitStrategy = Literal["stratified", "random", "temporal"]
PolicyProfile = Literal["capital_optimal", "accuracy_optimal"]
ModelFamily = Literal["hist_gbdt", "linear_baseline"]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PathsConfig(_StrictModel):
    raw_x: Path
    raw_target: Path
    interim_dir: Path
    champion_dir: Path
    mlflow_tracking_uri: str = Field(min_length=1)


class SplitConfig(_StrictModel):
    strategy: SplitStrategy
    test_size: float = Field(gt=0.0, lt=1.0)
    sample_size: int | None = Field(default=None, gt=0)


class RegulatoryConfig(_StrictModel):
    max_underestimation_rate: float = Field(gt=0.0, le=1.0)
    require_strict_total_coverage: bool


class LinearModelConfig(_StrictModel):
    pd_c: float = Field(default=1.0, gt=0.0)
    pd_max_iter: int = Field(default=200, ge=10)
    ridge_alpha: float = Field(default=10.0, ge=0.0)
    min_category_frequency: float = Field(default=0.001, gt=0.0, lt=1.0)


class HistGBDTModelConfig(_StrictModel):
    max_iter: int = Field(default=200, ge=1)
    learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    max_leaf_nodes: int = Field(default=63, ge=2)
    min_samples_leaf: int = Field(default=50, ge=1)
    l2_regularization: float = Field(default=1.0, ge=0.0)
    early_stopping: bool = True


class ModelingConfig(_StrictModel):
    cv_folds: int = Field(ge=2)
    policy_profile: PolicyProfile
    model_family: ModelFamily = "hist_gbdt"
    include_issue_year: bool = False
    linear: LinearModelConfig = Field(default_factory=LinearModelConfig)
    hist_gbdt: HistGBDTModelConfig = Field(default_factory=HistGBDTModelConfig)


class AppConfig(_StrictModel):
    seed: int = Field(ge=0)
    paths: PathsConfig
    split: SplitConfig
    regulatory: RegulatoryConfig
    modeling: ModelingConfig


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Lee y valida el archivo YAML de configuración."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {config_path}")

    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"El archivo de configuración debe ser un mapeo YAML: {config_path}")

    return AppConfig.model_validate(raw_data)
