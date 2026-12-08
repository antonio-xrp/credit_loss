"""Exportación, carga y verificación del bundle autocontenido models/champion/.

Este módulo NO importa MLflow para garantizar inferencia desacoplada en runtime (Principio 7).
"""

from __future__ import annotations

import hashlib
import math
import shutil
import sys
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import polars as pl
import pydantic
import sklearn
from pydantic import BaseModel, ConfigDict, Field

from credit_loss.config import (
    PROJECT_ROOT,
    AppConfig,
    ModelFamily,
    PolicyProfile,
    SplitStrategy,
)
from credit_loss.data.schema import (
    LEAKAGE_COLUMNS,
    ORIGINATION_COLUMNS,
    ORIGINATION_POLARS_SCHEMA,
    OriginationLoan,
    assert_no_leakage_columns,
)
from credit_loss.evaluation import EvaluationReport
from credit_loss.evaluation.gate import GateStatus
from credit_loss.modeling.components import CCFModel, ConservativePolicy, LGDModel, PDModel
from credit_loss.modeling.ecl_system import ECLPredictions, ECLSystem, _build_predictions
from credit_loss.modeling.features import FeatureMode, OriginationFeaturePipeline
from credit_loss.registry.lineage import (
    compute_config_sha256,
    get_git_lineage,
    load_dataset_lineage,
)

BUNDLE_FORMAT_VERSION = "1.0"
MANIFEST_FILENAME = "manifest.json"
FEATURE_SCHEMA_FILENAME = "feature_schema.json"
FEATURE_PIPELINE_FILENAME = "feature_pipeline.joblib"
PD_MODEL_FILENAME = "pd_model.joblib"
CCF_MODEL_FILENAME = "ccf_model.joblib"
LGD_MODEL_FILENAME = "lgd_model.joblib"
POLICY_FILENAME = "policy.joblib"

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    FEATURE_SCHEMA_FILENAME,
    FEATURE_PIPELINE_FILENAME,
    PD_MODEL_FILENAME,
    CCF_MODEL_FILENAME,
    LGD_MODEL_FILENAME,
    POLICY_FILENAME,
)


class PromotionBlockedError(RuntimeError):
    """Error lanzado al intentar promover o exportar un modelo DISQUALIFIED o inválido."""


class BundleIntegrityError(RuntimeError):
    """Error lanzado al detectar corrupción, incompatibilidad o fallo de verificación del bundle."""


class _StrictBundleModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FinancialBounds(_StrictBundleModel):
    """Límites financieros aplicados determinísticamente en inferencia."""

    pd_min: float = 0.0
    pd_max: float = 1.0
    ccf_min: float = 0.0
    ccf_max: float = 1.0
    lgd_min: float = 0.0
    lgd_max: float = 1.0
    ead_bounded_by_funded_amnt: bool = True
    ecl_min: float = 0.0
    ecl_cap_to_funded_amnt: bool = True


class FeatureSchemaArtifact(_StrictBundleModel):
    """Contrato de variables de entrada y features transformadas del bundle."""

    origination_columns: list[str]
    origination_dtypes: dict[str, str]
    forbidden_columns: list[str]
    engineered_feature_names: list[str]
    categorical_indices: list[int]
    mode: FeatureMode
    include_issue_year: bool
    origination_loan_json_schema: dict[str, Any]


class BundleManifest(_StrictBundleModel):
    """Manifiesto auditable de models/champion/; exige gate_status == 'PASS'."""

    bundle_format_version: str = BUNDLE_FORMAT_VERSION
    created_at_utc: str
    gate_status: Literal["PASS"]
    oof_gate_status: GateStatus
    test_gate_status: GateStatus
    mlflow_run_id: str | None = None
    registered_model_name: str | None = None
    model_version: str | None = None
    alias: str = "champion"
    git_commit: str
    git_dirty: bool
    seed: int = Field(ge=0)
    split_strategy: SplitStrategy
    test_size: float = Field(gt=0.0, lt=1.0)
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
    artifact_sha256: dict[str, str]
    runtime_versions: dict[str, str]


@dataclass(frozen=True, slots=True)
class BundleVerificationResult:
    """Resultado estructurado de la verificación de integridad y paridad del bundle."""

    bundle_dir: Path
    manifest: BundleManifest
    verified_files: int
    n_smoke_loans: int
    parity_checked: bool
    max_abs_diff: float


class ChampionBundle:
    """Bundle de inferencia autocontenido sin dependencia de MLflow ni de data/."""

    def __init__(
        self,
        *,
        bundle_dir: Path,
        manifest: BundleManifest,
        feature_schema: FeatureSchemaArtifact,
        feature_pipeline: OriginationFeaturePipeline,
        pd_model: PDModel,
        ccf_model: CCFModel,
        lgd_model: LGDModel,
        policy: ConservativePolicy,
    ) -> None:
        self.bundle_dir = bundle_dir
        self.manifest = manifest
        self.feature_schema = feature_schema
        self.feature_pipeline = feature_pipeline
        self.pd_model = pd_model
        self.ccf_model = ccf_model
        self.lgd_model = lgd_model
        self.policy = policy

    def predict(self, x_df: pl.DataFrame) -> ECLPredictions:
        """Predice PD, CCF, EAD, LGD, ECL_raw y ECL_conservative para un lote Polars."""
        assert_no_leakage_columns(x_df.columns)
        features = self.feature_pipeline.transform(x_df)
        return _build_predictions(
            pd_vals=self.pd_model.predict_pd(features),
            ccf_vals=self.ccf_model.predict_ccf(features),
            lgd_vals=self.lgd_model.predict_lgd(features),
            funded_amnt=features.funded_amnt,
            policy=self.policy,
        )

    def predict_loans(self, loans: Sequence[OriginationLoan]) -> ECLPredictions:
        """Predice para registros OriginationLoan garantizando paridad exacta con Polars."""
        features = self.feature_pipeline.transform_loans(loans)
        return _build_predictions(
            pd_vals=self.pd_model.predict_pd(features),
            ccf_vals=self.ccf_model.predict_ccf(features),
            lgd_vals=self.lgd_model.predict_lgd(features),
            funded_amnt=features.funded_amnt,
            policy=self.policy,
        )


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _clean_float(value: float) -> float | None:
    fval = float(value)
    return fval if math.isfinite(fval) else None


def evaluation_report_to_metrics_dict(report: EvaluationReport) -> dict[str, float | None]:
    """Serializa ComponentMetrics y ECLMetrics a un diccionario JSON-seguro."""
    c = report.component
    e = report.ecl
    return {
        "n_rows": float(e.n_rows),
        "n_defaults_eval": float(c.n_defaults_eval),
        "n_positive_ecl": float(e.n_positive_ecl),
        "pd_roc_auc": _clean_float(c.pd_roc_auc),
        "pd_pr_auc": _clean_float(c.pd_pr_auc),
        "pd_brier": _clean_float(c.pd_brier),
        "pd_log_loss": _clean_float(c.pd_log_loss),
        "ccf_mae": _clean_float(c.ccf_mae),
        "ccf_rmse": _clean_float(c.ccf_rmse),
        "ead_mae": _clean_float(c.ead_mae),
        "lgd_mae": _clean_float(c.lgd_mae),
        "lgd_rmse": _clean_float(c.lgd_rmse),
        "ecl_real_total": _clean_float(e.ecl_real_total),
        "ecl_estimated_total": _clean_float(e.ecl_estimated_total),
        "coverage_ratio": _clean_float(e.coverage_ratio),
        "total_gap_dollars": _clean_float(e.total_gap_dollars),
        "underestimation_rate": _clean_float(e.underestimation_rate),
        "mae_ecl": _clean_float(e.mae_ecl),
        "wape_ecl": _clean_float(e.wape_ecl),
        "mape_ecl_defaults": _clean_float(e.mape_ecl_defaults),
        "mae_ecl_defaults": _clean_float(e.mae_ecl_defaults),
    }


def policy_summary_to_dict(policy: ConservativePolicy) -> dict[str, Any]:
    """Extrae el resumen serializable de una política conservadora ajustada."""
    summary = getattr(policy, "summary", None)
    if summary is None:
        return {"policy_name": policy.name}
    raw = asdict(summary)
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, float):
            cleaned[key] = _clean_float(val)
        else:
            cleaned[key] = val
    return cleaned


def compute_overall_gate_status(
    oof_report: EvaluationReport,
    test_report: EvaluationReport,
    *,
    require_oof_and_test_pass: bool = True,
) -> tuple[GateStatus, tuple[str, ...]]:
    """Determina el veredicto global de promoción y recopila motivos de descarte."""
    reasons: list[str] = []
    if require_oof_and_test_pass and not oof_report.gate.passed:
        reasons.extend(f"[OOF] {r}" for r in oof_report.gate.reasons)
    if not test_report.gate.passed:
        reasons.extend(f"[TEST] {r}" for r in test_report.gate.reasons)

    passed = (
        (oof_report.gate.passed and test_report.gate.passed)
        if require_oof_and_test_pass
        else test_report.gate.passed
    )
    return ("PASS" if passed else "DISQUALIFIED"), tuple(reasons)


def _build_feature_schema(pipeline: OriginationFeaturePipeline) -> FeatureSchemaArtifact:
    return FeatureSchemaArtifact(
        origination_columns=list(ORIGINATION_COLUMNS),
        origination_dtypes={col: str(dtype) for col, dtype in ORIGINATION_POLARS_SCHEMA.items()},
        forbidden_columns=sorted(LEAKAGE_COLUMNS),
        engineered_feature_names=list(pipeline._feature_names),
        categorical_indices=list(pipeline._categorical_indices),
        mode=pipeline.mode,
        include_issue_year=pipeline.include_issue_year,
        origination_loan_json_schema=OriginationLoan.model_json_schema(),
    )


def _runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "joblib": joblib.__version__,
        "numpy": np.__version__,
        "polars": pl.__version__,
        "pydantic": pydantic.__version__,
        "scikit_learn": sklearn.__version__,
    }


def build_smoke_origination_loans() -> list[OriginationLoan]:
    """Construye dos préstamos válidos (uno estándar y uno con nulos y categorías no vistas)."""
    return [
        OriginationLoan.model_validate(
            {
                "funded_amnt": 15_000.0,
                "interest_rate": 13.5,
                "monthly_payment": 509.0,
                "emp_title": "Software Engineer",
                "emp_length": "5 years",
                "home_ownership_status": "MORTGAGE",
                "annual_income": 85_000.0,
                "verification_status": "Verified",
                "loan_purpose": "debt_consolidation",
                "addr_state": "CA",
                "dept_paym_income_ratio": 16.4,
                "num_30+_delinq_in_2yrs": 0,
                "num_inq_in_6mths": 1,
                "mths_since_last_delinq": 24,
                "num_open_credit_lines": 10,
                "num_derogatory_pub_rec": 0,
                "total_credit_revolving_bal": 12_500,
                "used_credit_share": 42.5,
                "tot_num_credit_lines": 22,
                "initial_list_status": "w",
                "num_open_trades_in_6mths": 1,
                "num_installment_acc_op_in_12mths": 1,
                "num_installment_acc_op_in_24mths": 2,
                "mths_since_last_installment_acc_op": 10,
                "num_rev_trades_op_in_12mths": 2,
                "num_rev_trades_op_in_24mths": 3,
                "max_bal_owed": 5_000,
                "bal_to_cred_lim": 48,
                "num_inq": 2,
                "num_inq_in_12mths": 1,
                "mths_since_recent_bankcard_delinq": None,
                "mths_since_recent_revol_delinq": None,
                "disbursement_method": "Cash",
                "loan_term_months": 36,
                "issue_date_month": "Jun",
                "issue_date_year": 2017,
                "region_code": 9,
                "earliest_cr_line_month": "Mar",
                "earliest_cr_line_year": 2006,
            }
        ),
        OriginationLoan.model_validate(
            {
                "funded_amnt": 25_000.0,
                "interest_rate": 21.9,
                "monthly_payment": 688.0,
                "emp_title": "Unseen Quantum Title XYZ",
                "emp_length": "n/a",
                "home_ownership_status": "UNSEEN_HOME",
                "annual_income": 48_000.0,
                "verification_status": "Not Verified",
                "loan_purpose": "unseen_purpose_category",
                "addr_state": "ZZ",
                "dept_paym_income_ratio": -1.0,
                "num_30+_delinq_in_2yrs": 2,
                "num_inq_in_6mths": 3,
                "mths_since_last_delinq": None,
                "num_open_credit_lines": 6,
                "num_derogatory_pub_rec": 1,
                "total_credit_revolving_bal": 18_200,
                "used_credit_share": 108.5,
                "tot_num_credit_lines": 11,
                "initial_list_status": "f",
                "num_open_trades_in_6mths": None,
                "num_installment_acc_op_in_12mths": None,
                "num_installment_acc_op_in_24mths": None,
                "mths_since_last_installment_acc_op": None,
                "num_rev_trades_op_in_12mths": None,
                "num_rev_trades_op_in_24mths": None,
                "max_bal_owed": None,
                "bal_to_cred_lim": None,
                "num_inq": None,
                "num_inq_in_12mths": 4,
                "mths_since_recent_bankcard_delinq": None,
                "mths_since_recent_revol_delinq": None,
                "disbursement_method": "UNSEEN_METHOD",
                "loan_term_months": 60,
                "issue_date_month": "Dec",
                "issue_date_year": 2018,
                "region_code": 99,
                "earliest_cr_line_month": "Jan",
                "earliest_cr_line_year": 2012,
            }
        ),
    ]


def _assert_financial_bounds(
    preds: ECLPredictions,
    funded_amnt: np.ndarray,
    bounds: FinancialBounds,
) -> None:
    arrays = (
        preds.pd,
        preds.ccf,
        preds.ead,
        preds.lgd,
        preds.ecl_raw,
        preds.ecl_conservative,
    )
    if any(not np.all(np.isfinite(arr)) for arr in arrays):
        raise BundleIntegrityError("El bundle generó predicciones no finitas (NaN/inf).")
    if np.any((preds.pd < bounds.pd_min) | (preds.pd > bounds.pd_max)):
        raise BundleIntegrityError("Predicciones de PD fuera de [0, 1].")
    if np.any((preds.ccf < bounds.ccf_min) | (preds.ccf > bounds.ccf_max)):
        raise BundleIntegrityError("Predicciones de CCF fuera de [0, 1].")
    if np.any((preds.lgd < bounds.lgd_min) | (preds.lgd > bounds.lgd_max)):
        raise BundleIntegrityError("Predicciones de LGD fuera de [0, 1].")
    if np.any(preds.ead < 0.0) or (
        bounds.ead_bounded_by_funded_amnt and np.any(preds.ead > funded_amnt + 1e-9)
    ):
        raise BundleIntegrityError("Predicciones de EAD fuera de [0, funded_amnt].")
    if np.any(preds.ecl_conservative < bounds.ecl_min):
        raise BundleIntegrityError("Predicciones de ECL_conservative negativas.")
    if bounds.ecl_cap_to_funded_amnt and np.any(preds.ecl_conservative > funded_amnt + 1e-9):
        raise BundleIntegrityError("Predicciones de ECL_conservative superan funded_amnt.")


def _atomic_swap_directory(staging_dir: Path, target_dir: Path) -> None:
    """Reemplaza target_dir por staging_dir preservando el directorio previo ante fallos."""
    backup_dir: Path | None = None
    try:
        if target_dir.exists():
            backup_dir = target_dir.parent / f".{target_dir.name}.backup-{uuid.uuid4().hex[:8]}"
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def load_champion_bundle(
    bundle_dir: Path | str,
    *,
    verify_checksums: bool = True,
) -> ChampionBundle:
    """Carga un bundle autocontenido validando manifiesto, esquema y checksums SHA-256."""
    root = Path(bundle_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"No se encontró {MANIFEST_FILENAME} en {root}.")

    try:
        manifest = BundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BundleIntegrityError(f"Manifiesto inválido en {manifest_path}: {exc}") from exc

    for filename in REQUIRED_ARTIFACT_FILES:
        artifact_path = root / filename
        if not artifact_path.is_file():
            raise BundleIntegrityError(f"Falta artefacto requerido del bundle: {filename}")
        if verify_checksums:
            expected = manifest.artifact_sha256.get(filename)
            if not expected:
                raise BundleIntegrityError(
                    f"El manifiesto no declara checksum SHA-256 para {filename}."
                )
            actual = _sha256_file(artifact_path)
            if actual != expected:
                raise BundleIntegrityError(
                    f"Checksum SHA-256 inválido para {filename}: "
                    f"esperado={expected[:12]}…, actual={actual[:12]}…."
                )

    schema_path = root / FEATURE_SCHEMA_FILENAME
    try:
        feature_schema = FeatureSchemaArtifact.model_validate_json(
            schema_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise BundleIntegrityError(f"Esquema de features inválido en {schema_path}: {exc}") from exc

    feature_pipeline = joblib.load(root / FEATURE_PIPELINE_FILENAME)
    pd_model = joblib.load(root / PD_MODEL_FILENAME)
    ccf_model = joblib.load(root / CCF_MODEL_FILENAME)
    lgd_model = joblib.load(root / LGD_MODEL_FILENAME)
    policy = joblib.load(root / POLICY_FILENAME)

    return ChampionBundle(
        bundle_dir=root,
        manifest=manifest,
        feature_schema=feature_schema,
        feature_pipeline=feature_pipeline,
        pd_model=pd_model,
        ccf_model=ccf_model,
        lgd_model=lgd_model,
        policy=policy,
    )


def verify_champion_bundle(
    bundle_dir: Path | str,
    *,
    reference_system: ECLSystem | None = None,
    sample_frame: pl.DataFrame | None = None,
    atol: float = 1e-12,
) -> BundleVerificationResult:
    """Valida integridad SHA-256, cotas financieras y paridad batch/OriginationLoan."""
    bundle = load_champion_bundle(bundle_dir, verify_checksums=True)

    # Verifica que el esquema serializado coincide con el contrato vigente de originación.
    if tuple(bundle.feature_schema.origination_columns) != ORIGINATION_COLUMNS:
        raise BundleIntegrityError(
            "Las columnas de originación en feature_schema.json no coinciden con schema.py."
        )

    smoke_loans = build_smoke_origination_loans()
    smoke_preds = bundle.predict_loans(smoke_loans)
    smoke_funded = np.asarray([loan.funded_amnt for loan in smoke_loans], dtype=np.float64)
    _assert_financial_bounds(smoke_preds, smoke_funded, bundle.manifest.financial_bounds)

    # Verifica paridad interna lote Polars vs registros OriginationLoan individuales.
    from credit_loss.modeling.features import loans_to_origination_frame

    smoke_df = loans_to_origination_frame(smoke_loans)
    smoke_batch_preds = bundle.predict(smoke_df)
    max_diff = float(
        max(
            np.max(np.abs(smoke_preds.pd - smoke_batch_preds.pd)),
            np.max(np.abs(smoke_preds.ccf - smoke_batch_preds.ccf)),
            np.max(np.abs(smoke_preds.ead - smoke_batch_preds.ead)),
            np.max(np.abs(smoke_preds.lgd - smoke_batch_preds.lgd)),
            np.max(np.abs(smoke_preds.ecl_raw - smoke_batch_preds.ecl_raw)),
            np.max(np.abs(smoke_preds.ecl_conservative - smoke_batch_preds.ecl_conservative)),
        )
    )
    if max_diff > atol:
        raise BundleIntegrityError(
            f"Divergencia entre inferencia por lote y OriginationLoan: max_diff={max_diff:.3e}"
        )

    parity_checked = False
    if reference_system is not None:
        parity_checked = True
        ref_smoke = reference_system.predict_loans(smoke_loans)
        for attr in ("pd", "ccf", "ead", "lgd", "ecl_raw", "ecl_conservative"):
            diff = float(np.max(np.abs(getattr(smoke_preds, attr) - getattr(ref_smoke, attr))))
            max_diff = max(max_diff, diff)
            if diff > atol:
                raise BundleIntegrityError(
                    f"Paridad rota contra ECLSystem en '{attr}' (smoke loans): diff={diff:.3e}"
                )

        if sample_frame is not None and sample_frame.height > 0:
            eval_df = sample_frame.head(min(sample_frame.height, 64))
            ref_batch = reference_system.predict(eval_df)
            bun_batch = bundle.predict(eval_df)
            _assert_financial_bounds(
                bun_batch,
                eval_df["funded_amnt"].to_numpy().astype(np.float64, copy=False),
                bundle.manifest.financial_bounds,
            )
            for attr in ("pd", "ccf", "ead", "lgd", "ecl_raw", "ecl_conservative"):
                diff = float(np.max(np.abs(getattr(bun_batch, attr) - getattr(ref_batch, attr))))
                max_diff = max(max_diff, diff)
                if diff > atol:
                    raise BundleIntegrityError(
                        f"Paridad rota contra ECLSystem en '{attr}' (batch): diff={diff:.3e}"
                    )

    return BundleVerificationResult(
        bundle_dir=Path(bundle_dir),
        manifest=bundle.manifest,
        verified_files=len(REQUIRED_ARTIFACT_FILES),
        n_smoke_loans=len(smoke_loans),
        parity_checked=parity_checked,
        max_abs_diff=max_diff,
    )


def export_champion_bundle(
    *,
    system: ECLSystem,
    config: AppConfig,
    oof_report: EvaluationReport,
    test_report: EvaluationReport,
    output_dir: Path,
    sample_size: int | None = None,
    mlflow_run_id: str | None = None,
    registered_model_name: str | None = None,
    model_version: str | None = None,
    alias: str | None = None,
    stress_test_summary: dict[str, Any] | None = None,
    sample_frame: pl.DataFrame | None = None,
    base_dir: Path = PROJECT_ROOT,
) -> BundleManifest:
    """Exporta de forma atómica y verificada un ECLSystem PASS a un bundle autocontenido."""
    if (
        not system.is_fitted
        or system.feature_pipeline is None
        or system.pd_model is None
        or system.ccf_model is None
        or system.lgd_model is None
    ):
        raise RuntimeError("ECLSystem debe ajustarse con fit_with_oof() antes de exportar.")

    gate_status, reasons = compute_overall_gate_status(
        oof_report,
        test_report,
        require_oof_and_test_pass=config.registry.require_oof_and_test_pass,
    )
    if gate_status != "PASS":
        joined = "; ".join(reasons) if reasons else "Puerta regulatoria no superada."
        raise PromotionBlockedError(f"Exportación bloqueada: el modelo es DISQUALIFIED ({joined}).")

    target_dir = output_dir.resolve()
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = target_dir.parent / f".{target_dir.name}.staging-{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        feature_schema = _build_feature_schema(system.feature_pipeline)
        (staging_dir / FEATURE_SCHEMA_FILENAME).write_text(
            feature_schema.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        joblib.dump(system.feature_pipeline, staging_dir / FEATURE_PIPELINE_FILENAME, compress=3)
        joblib.dump(system.pd_model, staging_dir / PD_MODEL_FILENAME, compress=3)
        joblib.dump(system.ccf_model, staging_dir / CCF_MODEL_FILENAME, compress=3)
        joblib.dump(system.lgd_model, staging_dir / LGD_MODEL_FILENAME, compress=3)
        joblib.dump(system.policy, staging_dir / POLICY_FILENAME, compress=3)

        checksums = {name: _sha256_file(staging_dir / name) for name in REQUIRED_ARTIFACT_FILES}
        git_info = get_git_lineage(base_dir)
        data_info = load_dataset_lineage(config, base_dir=base_dir)
        eff_sample = sample_size if sample_size is not None else config.split.sample_size

        manifest = BundleManifest(
            created_at_utc=datetime.now(UTC).isoformat(),
            gate_status="PASS",
            oof_gate_status=oof_report.gate.status,
            test_gate_status=test_report.gate.status,
            mlflow_run_id=mlflow_run_id,
            registered_model_name=registered_model_name,
            model_version=model_version,
            alias=alias or config.registry.champion_alias,
            git_commit=git_info.commit,
            git_dirty=git_info.dirty,
            seed=system.seed,
            split_strategy=config.split.strategy,
            test_size=config.split.test_size,
            sample_size=eff_sample,
            raw_x_sha256=data_info.raw_x_sha256,
            raw_target_sha256=data_info.raw_target_sha256,
            target_formula=data_info.target_formula,
            config_sha256=compute_config_sha256(config),
            model_family=system.model_family,
            policy_profile=system.policy_profile,
            policy_name=system.policy.name,
            include_issue_year=system.include_issue_year,
            policy_summary=policy_summary_to_dict(system.policy),
            oof_metrics=evaluation_report_to_metrics_dict(oof_report),
            test_metrics=evaluation_report_to_metrics_dict(test_report),
            stress_test_summary=stress_test_summary,
            financial_bounds=FinancialBounds(
                ecl_cap_to_funded_amnt=config.modeling.calibration.cap_to_funded_amnt,
            ),
            artifact_sha256=checksums,
            runtime_versions=_runtime_versions(),
        )
        (staging_dir / MANIFEST_FILENAME).write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

        # Verificación obligatoria en staging antes de tocar models/champion/.
        verify_champion_bundle(
            staging_dir,
            reference_system=system,
            sample_frame=sample_frame,
        )
        _atomic_swap_directory(staging_dir, target_dir)
        return manifest
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def activate_staged_bundle(
    *,
    source_bundle_dir: Path,
    target_dir: Path,
    mlflow_run_id: str,
    registered_model_name: str,
    model_version: str,
    alias: str,
    stress_test_summary: dict[str, Any] | None = None,
) -> BundleManifest:
    """Copia un bundle ya serializado a staging, inyecta metadatos de promoción y valida swap."""
    source_root = source_bundle_dir.resolve()
    dest_root = target_dir.resolve()
    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_root.parent / f".{dest_root.name}.staging-{uuid.uuid4().hex[:8]}"

    try:
        shutil.copytree(source_root, staging_dir)
        manifest_path = staging_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise BundleIntegrityError(f"Artefacto incompleto: falta {MANIFEST_FILENAME}.")

        existing = BundleManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        updated_data = existing.model_dump(mode="python")
        updated_data["mlflow_run_id"] = mlflow_run_id
        updated_data["registered_model_name"] = registered_model_name
        updated_data["model_version"] = model_version
        updated_data["alias"] = alias
        if stress_test_summary is not None:
            updated_data["stress_test_summary"] = stress_test_summary

        updated = BundleManifest.model_validate(updated_data)
        manifest_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")

        verify_champion_bundle(staging_dir)
        _atomic_swap_directory(staging_dir, dest_root)
        return updated
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
