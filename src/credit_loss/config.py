"""Carga y validación estricta de la configuración central del proyecto."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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


class CalibrationConfig(_StrictModel):
    target_underestimation_rate: float = Field(default=0.092, gt=0.0, le=1.0)
    min_coverage_ratio: float = Field(default=1.01, gt=1.0)
    beta_grid: tuple[float, ...] = (1.05, 1.15, 1.25, 1.35, 1.50)
    smooth_ramp_delta: float = Field(default=0.03, gt=0.0, lt=1.0)
    cap_to_funded_amnt: bool = True

    @field_validator("beta_grid")
    @classmethod
    def _validate_beta_grid(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value:
            raise ValueError("beta_grid debe contener al menos un multiplicador positivo.")
        if any(beta <= 0.0 for beta in value):
            raise ValueError("Todos los valores de beta_grid deben ser > 0.")
        return value


class StressTestConfig(_StrictModel):
    seeds: tuple[int, ...] = (42, 7, 123)
    strategies: tuple[SplitStrategy, ...] = ("stratified", "random", "temporal")
    include_issue_year_values: tuple[bool, ...] = (True, False)
    sample_size: int = Field(default=200_000, ge=1000)
    full_data_strategies: tuple[SplitStrategy, ...] = ("stratified", "temporal")

    @field_validator("seeds")
    @classmethod
    def _validate_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(s < 0 for s in value):
            raise ValueError("stress_test.seeds debe contener al menos una semilla >= 0.")
        return value

    @field_validator("strategies", "full_data_strategies")
    @classmethod
    def _validate_non_empty_strategies(
        cls, value: tuple[SplitStrategy, ...]
    ) -> tuple[SplitStrategy, ...]:
        if not value:
            raise ValueError("Debe especificarse al menos una estrategia de split.")
        return value

    @field_validator("include_issue_year_values")
    @classmethod
    def _validate_non_empty_toggles(cls, value: tuple[bool, ...]) -> tuple[bool, ...]:
        if not value:
            raise ValueError("include_issue_year_values no puede estar vacío.")
        return value


class ModelingConfig(_StrictModel):
    cv_folds: int = Field(ge=2)
    policy_profile: PolicyProfile
    model_family: ModelFamily = "hist_gbdt"
    include_issue_year: bool = True
    linear: LinearModelConfig = Field(default_factory=LinearModelConfig)
    hist_gbdt: HistGBDTModelConfig = Field(default_factory=HistGBDTModelConfig)
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)


_RESERVED_ALIAS_RE = re.compile(r"^[vV]\d+$")


class RegistryConfig(_StrictModel):
    experiment_name: str = Field(default="credit_loss_ecl", min_length=1)
    registered_model_name: str = Field(default="credit_loss_ecl", min_length=1)
    champion_alias: str = Field(default="champion", min_length=1)
    artifact_root: Path = Field(default=Path("mlruns"))
    require_oof_and_test_pass: bool = True

    @field_validator("champion_alias")
    @classmethod
    def _validate_champion_alias(cls, value: str) -> str:
        if _RESERVED_ALIAS_RE.match(value):
            raise ValueError(
                f"champion_alias '{value}' usa formato reservado por MLflow (v<número>)."
            )
        if not re.match(r"^[A-Za-z0-9_-]+$", value):
            raise ValueError(
                "champion_alias solo puede contener letras, dígitos, guiones y guiones bajos."
            )
        return value


class ApiConfig(_StrictModel):
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    max_batch_size: int = Field(default=10_000, ge=1, le=100_000)
    verify_checksums_on_startup: bool = True


class AppConfig(_StrictModel):
    seed: int = Field(ge=0)
    paths: PathsConfig
    split: SplitConfig
    regulatory: RegulatoryConfig
    modeling: ModelingConfig
    stress_test: StressTestConfig = Field(default_factory=StressTestConfig)
    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @model_validator(mode="after")
    def _validate_calibration_headroom(self) -> AppConfig:
        if (
            self.modeling.calibration.target_underestimation_rate
            > self.regulatory.max_underestimation_rate
        ):
            raise ValueError(
                "modeling.calibration.target_underestimation_rate no puede exceder "
                "regulatory.max_underestimation_rate."
            )
        return self


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Lee y valida el archivo YAML de configuración."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {config_path}")

    raw_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"El archivo de configuración debe ser un mapeo YAML: {config_path}")

    return AppConfig.model_validate(raw_data)
