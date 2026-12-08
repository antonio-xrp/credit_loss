"""Paquete MLOps local: linaje, bundle autocontenido sin MLflow, tracking y promoción."""

from __future__ import annotations

from typing import Any

from credit_loss.registry.bundle import (
    BUNDLE_FORMAT_VERSION,
    CCF_MODEL_FILENAME,
    FEATURE_PIPELINE_FILENAME,
    FEATURE_SCHEMA_FILENAME,
    LGD_MODEL_FILENAME,
    MANIFEST_FILENAME,
    PD_MODEL_FILENAME,
    POLICY_FILENAME,
    REQUIRED_ARTIFACT_FILES,
    BundleIntegrityError,
    BundleManifest,
    BundleVerificationResult,
    ChampionBundle,
    FeatureSchemaArtifact,
    FinancialBounds,
    PromotionBlockedError,
    activate_staged_bundle,
    build_smoke_origination_loans,
    compute_overall_gate_status,
    evaluation_report_to_metrics_dict,
    export_champion_bundle,
    load_champion_bundle,
    policy_summary_to_dict,
    verify_champion_bundle,
)
from credit_loss.registry.lineage import (
    DatasetLineage,
    GitLineage,
    compute_config_sha256,
    get_git_lineage,
    load_dataset_lineage,
    resolve_artifact_root_uri,
    resolve_path,
    resolve_tracking_uri,
)

# Los módulos de MLflow se cargan bajo demanda (PEP 562) para que inferencia nunca importe mlflow.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CandidateSummary": ("credit_loss.registry.promotion", "CandidateSummary"),
    "PromotionResult": ("credit_loss.registry.promotion", "PromotionResult"),
    "TrackedRunResult": ("credit_loss.registry.tracking", "TrackedRunResult"),
    "format_pareto_table": ("credit_loss.registry.promotion", "format_pareto_table"),
    "list_pareto_candidates": ("credit_loss.registry.promotion", "list_pareto_candidates"),
    "log_stress_test_run": ("credit_loss.registry.tracking", "log_stress_test_run"),
    "log_training_run": ("credit_loss.registry.tracking", "log_training_run"),
    "promote_run": ("credit_loss.registry.promotion", "promote_run"),
    "select_best_candidate": ("credit_loss.registry.promotion", "select_best_candidate"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BUNDLE_FORMAT_VERSION",
    "CCF_MODEL_FILENAME",
    "FEATURE_PIPELINE_FILENAME",
    "FEATURE_SCHEMA_FILENAME",
    "LGD_MODEL_FILENAME",
    "MANIFEST_FILENAME",
    "PD_MODEL_FILENAME",
    "POLICY_FILENAME",
    "REQUIRED_ARTIFACT_FILES",
    "BundleIntegrityError",
    "BundleManifest",
    "BundleVerificationResult",
    "CandidateSummary",
    "ChampionBundle",
    "DatasetLineage",
    "FeatureSchemaArtifact",
    "FinancialBounds",
    "GitLineage",
    "PromotionBlockedError",
    "PromotionResult",
    "TrackedRunResult",
    "activate_staged_bundle",
    "build_smoke_origination_loans",
    "compute_config_sha256",
    "compute_overall_gate_status",
    "evaluation_report_to_metrics_dict",
    "export_champion_bundle",
    "format_pareto_table",
    "get_git_lineage",
    "list_pareto_candidates",
    "load_champion_bundle",
    "load_dataset_lineage",
    "log_stress_test_run",
    "log_training_run",
    "policy_summary_to_dict",
    "promote_run",
    "resolve_artifact_root_uri",
    "resolve_path",
    "resolve_tracking_uri",
    "select_best_candidate",
    "verify_champion_bundle",
]
