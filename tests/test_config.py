"""Pruebas unitarias para la carga y validación de configuración."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from credit_loss import DEFAULT_CONFIG_PATH, AppConfig, load_config


def _base_config_dict() -> dict[str, Any]:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))


def test_load_default_config() -> None:
    config = load_config()

    assert isinstance(config, AppConfig)
    assert config.seed == 42
    assert config.paths.raw_x == Path("data/raw/X.csv")
    assert config.paths.raw_target == Path("data/raw/target.csv")
    assert config.split.strategy == "stratified"
    assert config.split.test_size == pytest.approx(0.2)
    assert config.split.sample_size is None
    assert config.regulatory.max_underestimation_rate == pytest.approx(0.10)
    assert config.regulatory.require_strict_total_coverage is True
    assert config.modeling.cv_folds == 5
    assert config.modeling.policy_profile == "capital_optimal"
    assert config.modeling.model_family == "hist_gbdt"
    assert config.modeling.include_issue_year is True
    assert config.modeling.linear.pd_c == pytest.approx(1.0)
    assert config.modeling.hist_gbdt.max_iter == 200
    assert config.modeling.calibration.target_underestimation_rate == pytest.approx(0.092)
    assert config.modeling.calibration.min_coverage_ratio == pytest.approx(1.01)
    assert config.modeling.calibration.smooth_ramp_delta == pytest.approx(0.03)
    assert config.modeling.calibration.cap_to_funded_amnt is True
    assert config.stress_test.seeds == (42, 7, 123)
    assert config.stress_test.strategies == ("stratified", "random", "temporal")
    assert config.stress_test.sample_size == 200_000
    assert config.registry.experiment_name == "credit_loss_ecl"
    assert config.registry.registered_model_name == "credit_loss_ecl"
    assert config.registry.champion_alias == "champion"
    assert config.registry.artifact_root == Path("mlruns")
    assert config.registry.require_oof_and_test_pass is True
    assert config.api.host == "127.0.0.1"
    assert config.api.port == 8000
    assert config.api.max_batch_size == 10_000
    assert config.api.verify_checksums_on_startup is True


def test_config_is_immutable() -> None:
    config = load_config()
    with pytest.raises(ValidationError):
        config.seed = 99  # type: ignore[misc]


def test_rejects_extra_keys(tmp_path: Path) -> None:
    data = _base_config_dict()
    data["unexpected_key"] = True
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(cfg_file)


@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("split", "test_size", 0.0),
        ("split", "test_size", 1.0),
        ("split", "sample_size", 0),
        ("split", "strategy", "invalid"),
        ("regulatory", "max_underestimation_rate", 0.0),
        ("regulatory", "max_underestimation_rate", 1.5),
        ("modeling", "cv_folds", 1),
        ("modeling", "policy_profile", "unknown"),
        ("modeling", "model_family", "xgboost"),
        ("api", "host", ""),
        ("api", "port", 0),
        ("api", "port", 70_000),
        ("api", "max_batch_size", 0),
        ("api", "max_batch_size", 200_000),
    ],
)
def test_rejects_invalid_values(tmp_path: Path, section: str, field: str, bad_value: Any) -> None:
    data = _base_config_dict()
    data[section][field] = bad_value
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_config(cfg_file)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "no_existe.yaml")


def test_empty_yaml_raises_value_error(tmp_path: Path) -> None:
    cfg_file = tmp_path / "empty.yaml"
    cfg_file.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="mapeo YAML"):
        load_config(cfg_file)


def test_rejects_calibration_headroom_above_regulatory_limit(tmp_path: Path) -> None:
    data = _base_config_dict()
    data["modeling"]["calibration"]["target_underestimation_rate"] = 0.12
    cfg_file = tmp_path / "bad_headroom.yaml"
    cfg_file.write_text(yaml.safe_dump(data), encoding="utf-8")

    with pytest.raises(ValidationError, match="target_underestimation_rate"):
        load_config(cfg_file)


def test_rejects_empty_stress_test_seeds_or_beta_grid(tmp_path: Path) -> None:
    data = _base_config_dict()
    data["modeling"]["calibration"]["beta_grid"] = []
    cfg_file = tmp_path / "bad_beta.yaml"
    cfg_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(cfg_file)

    data2 = _base_config_dict()
    data2["stress_test"]["seeds"] = []
    cfg_file2 = tmp_path / "bad_seeds.yaml"
    cfg_file2.write_text(yaml.safe_dump(data2), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(cfg_file2)


@pytest.mark.parametrize("bad_alias", ["v1", "V42", "", "bad alias", "champ@1"])
def test_rejects_invalid_or_reserved_registry_alias(tmp_path: Path, bad_alias: str) -> None:
    data = _base_config_dict()
    data["registry"]["champion_alias"] = bad_alias
    cfg_file = tmp_path / "bad_alias.yaml"
    cfg_file.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(cfg_file)
