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


class ModelingConfig(_StrictModel):
    cv_folds: int = Field(ge=2)
    policy_profile: PolicyProfile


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
