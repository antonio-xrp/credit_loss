"""Contratos Pydantic v2 de entrada y salida para la API backend local."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from credit_loss.config import ModelFamily, PolicyProfile, SplitStrategy
from credit_loss.data.schema import OriginationLoan
from credit_loss.evaluation.gate import GateStatus
from credit_loss.registry.bundle import FinancialBounds


class _StrictApiModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class HealthResponse(_StrictApiModel):
    """Respuesta de salud del servicio y estado del bundle cargado."""

    status: Literal["ok"] = "ok"
    bundle_loaded: bool = True
    gate_status: Literal["PASS"]
    registered_model_name: str | None = None
    model_version: str | None = None
    alias: str
    policy_profile: PolicyProfile
    model_family: ModelFamily


class ModelInfoResponse(_StrictApiModel):
    """Metadatos auditables del bundle @champion expuesto por la API."""

    bundle_format_version: str
    created_at_utc: str
    gate_status: Literal["PASS"]
    oof_gate_status: GateStatus
    test_gate_status: GateStatus
    registered_model_name: str | None = None
    model_version: str | None = None
    alias: str
    mlflow_run_id: str | None = None
    git_commit: str
    git_dirty: bool
    seed: int
    split_strategy: SplitStrategy
    test_size: float
    sample_size: int | None = None
    raw_x_sha256: str | None = None
    raw_target_sha256: str | None = None
    target_formula: str | None = None
    config_sha256: str
    model_family: ModelFamily
    policy_profile: PolicyProfile
    policy_name: str
    include_issue_year: bool
    policy_summary: dict[str, Any]
    oof_metrics: dict[str, float | None]
    test_metrics: dict[str, float | None]
    stress_test_summary: dict[str, Any] | None = None
    financial_bounds: FinancialBounds
    runtime_versions: dict[str, str]
    verified_artifacts: int
    origination_columns: list[str]
    forbidden_columns: list[str]
    n_origination_features: int
    n_engineered_features: int
    max_batch_size: int


class LoanPredictionItem(_StrictApiModel):
    """Estimación desagregada y acotada financieramente para un préstamo individual."""

    funded_amnt: float
    pd: float
    ccf: float
    ead: float
    lgd: float
    ecl_raw: float
    ecl_conservative: float


class SinglePredictResponse(LoanPredictionItem):
    """Respuesta de POST /predict con metadatos de trazabilidad del modelo."""

    model_version: str | None = None
    alias: str
    policy_profile: PolicyProfile
    policy_name: str


class BatchPredictRequest(_StrictApiModel):
    """Solicitud de POST /predict/batch para evaluar una cartera de préstamos."""

    loans: list[OriginationLoan] = Field(min_length=1)


class BatchPredictResponse(_StrictApiModel):
    """Respuesta de POST /predict/batch con detalle por préstamo y totales de cartera."""

    n_loans: int
    portfolio_funded_amnt_total: float
    portfolio_ecl_raw_total: float
    portfolio_ecl_total: float
    model_version: str | None = None
    alias: str
    policy_profile: PolicyProfile
    policy_name: str
    predictions: list[LoanPredictionItem]
