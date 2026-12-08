"""Servicio de inferencia sobre models/champion/ sin dependencia de MLflow."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from credit_loss.api.schemas import (
    BatchPredictResponse,
    HealthResponse,
    LoanPredictionItem,
    ModelInfoResponse,
    SinglePredictResponse,
)
from credit_loss.data.schema import ORIGINATION_COLUMNS, OriginationLoan
from credit_loss.registry.bundle import (
    BundleIntegrityError,
    ChampionBundle,
    _assert_financial_bounds,
    load_champion_bundle,
)


class BatchSizeExceededError(ValueError):
    """Error lanzado cuando un lote supera api.max_batch_size."""


class ChampionPredictor:
    """Envoltorio de inferencia tipado sobre un ChampionBundle verificado."""

    def __init__(
        self,
        bundle: ChampionBundle,
        *,
        max_batch_size: int = 10_000,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size debe ser >= 1.")
        if tuple(bundle.feature_schema.origination_columns) != ORIGINATION_COLUMNS:
            raise BundleIntegrityError(
                "Las columnas de originación del bundle no coinciden con schema.py."
            )
        self.bundle = bundle
        self.max_batch_size = max_batch_size

    @classmethod
    def from_bundle_dir(
        cls,
        bundle_dir: Path | str,
        *,
        verify_checksums: bool = True,
        max_batch_size: int = 10_000,
    ) -> ChampionPredictor:
        """Carga y verifica el bundle desde disco sin importar MLflow."""
        bundle = load_champion_bundle(bundle_dir, verify_checksums=verify_checksums)
        return cls(bundle, max_batch_size=max_batch_size)

    def health(self) -> HealthResponse:
        """Devuelve el estado operativo mínimo del bundle activo."""
        m = self.bundle.manifest
        return HealthResponse(
            status="ok",
            bundle_loaded=True,
            gate_status=m.gate_status,
            registered_model_name=m.registered_model_name,
            model_version=m.model_version,
            alias=m.alias,
            policy_profile=m.policy_profile,
            model_family=m.model_family,
        )

    def model_info(self) -> ModelInfoResponse:
        """Devuelve metadatos auditables del manifiesto y esquema de originación."""
        m = self.bundle.manifest
        fs = self.bundle.feature_schema
        return ModelInfoResponse(
            bundle_format_version=m.bundle_format_version,
            created_at_utc=m.created_at_utc,
            gate_status=m.gate_status,
            oof_gate_status=m.oof_gate_status,
            test_gate_status=m.test_gate_status,
            registered_model_name=m.registered_model_name,
            model_version=m.model_version,
            alias=m.alias,
            mlflow_run_id=m.mlflow_run_id,
            git_commit=m.git_commit,
            git_dirty=m.git_dirty,
            seed=m.seed,
            split_strategy=m.split_strategy,
            test_size=m.test_size,
            sample_size=m.sample_size,
            raw_x_sha256=m.raw_x_sha256,
            raw_target_sha256=m.raw_target_sha256,
            target_formula=m.target_formula,
            config_sha256=m.config_sha256,
            model_family=m.model_family,
            policy_profile=m.policy_profile,
            policy_name=m.policy_name,
            include_issue_year=m.include_issue_year,
            policy_summary=m.policy_summary,
            oof_metrics=m.oof_metrics,
            test_metrics=m.test_metrics,
            stress_test_summary=m.stress_test_summary,
            financial_bounds=m.financial_bounds,
            runtime_versions=m.runtime_versions,
            verified_artifacts=len(m.artifact_sha256),
            origination_columns=list(fs.origination_columns),
            forbidden_columns=list(fs.forbidden_columns),
            n_origination_features=len(fs.origination_columns),
            n_engineered_features=len(fs.engineered_feature_names),
            max_batch_size=self.max_batch_size,
        )

    def predict_batch(self, loans: Sequence[OriginationLoan]) -> BatchPredictResponse:
        """Ejecuta inferencia vectorizada con verificación de tamaño y cotas financieras."""
        n_loans = len(loans)
        if n_loans == 0:
            raise ValueError("El lote debe contener al menos un préstamo.")
        if n_loans > self.max_batch_size:
            raise BatchSizeExceededError(
                f"El lote contiene {n_loans} préstamos y excede el máximo permitido "
                f"({self.max_batch_size})."
            )

        preds = self.bundle.predict_loans(loans)
        funded = np.asarray([loan.funded_amnt for loan in loans], dtype=np.float64)
        _assert_financial_bounds(preds, funded, self.bundle.manifest.financial_bounds)

        items = [
            LoanPredictionItem(
                funded_amnt=float(funded[i]),
                pd=float(preds.pd[i]),
                ccf=float(preds.ccf[i]),
                ead=float(preds.ead[i]),
                lgd=float(preds.lgd[i]),
                ecl_raw=float(preds.ecl_raw[i]),
                ecl_conservative=float(preds.ecl_conservative[i]),
            )
            for i in range(n_loans)
        ]

        m = self.bundle.manifest
        return BatchPredictResponse(
            n_loans=n_loans,
            portfolio_funded_amnt_total=float(np.sum(funded)),
            portfolio_ecl_raw_total=float(np.sum(preds.ecl_raw)),
            portfolio_ecl_total=float(np.sum(preds.ecl_conservative)),
            model_version=m.model_version,
            alias=m.alias,
            policy_profile=m.policy_profile,
            policy_name=m.policy_name,
            predictions=items,
        )

    def predict_one(self, loan: OriginationLoan) -> SinglePredictResponse:
        """Ejecuta inferencia para un préstamo individual con paridad exacta frente a batch."""
        batch = self.predict_batch([loan])
        item = batch.predictions[0]
        return SinglePredictResponse(
            funded_amnt=item.funded_amnt,
            pd=item.pd,
            ccf=item.ccf,
            ead=item.ead,
            lgd=item.lgd,
            ecl_raw=item.ecl_raw,
            ecl_conservative=item.ecl_conservative,
            model_version=batch.model_version,
            alias=batch.alias,
            policy_profile=batch.policy_profile,
            policy_name=batch.policy_name,
        )
