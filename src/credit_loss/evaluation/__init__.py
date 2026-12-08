"""Paquete de evaluación ECL y Puerta Regulatoria."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from credit_loss.config import RegulatoryConfig
from credit_loss.evaluation.gate import (
    GateStatus,
    RegulatoryGateResult,
    evaluate_regulatory_gate,
)
from credit_loss.evaluation.metrics import (
    ComponentMetrics,
    ECLMetrics,
    compute_component_metrics,
    compute_ecl_metrics,
)
from credit_loss.modeling.ecl_system import ECLPredictions


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Resumen completo de componentes, cartera ECL y puerta regulatoria."""

    component: ComponentMetrics
    ecl: ECLMetrics
    gate: RegulatoryGateResult


def evaluate_predictions(
    targets: pl.DataFrame,
    predictions: ECLPredictions,
    regulatory: RegulatoryConfig,
    *,
    use_conservative: bool = True,
) -> EvaluationReport:
    """Evalúa predicciones ECL frente a targets reales y aplica la puerta regulatoria."""
    comp = compute_component_metrics(targets, predictions)
    ecl_real = targets["ecl_real"].to_numpy().astype(np.float64, copy=False)
    ecl_est = predictions.ecl_conservative if use_conservative else predictions.ecl_raw
    ecl = compute_ecl_metrics(ecl_real, ecl_est)
    gate = evaluate_regulatory_gate(ecl, regulatory)
    return EvaluationReport(component=comp, ecl=ecl, gate=gate)


def format_evaluation_report(label: str, report: EvaluationReport) -> str:
    """Formatea de forma compacta y auditable un EvaluationReport para CLI o notebook."""
    c = report.component
    e = report.ecl
    g = report.gate
    lines = [
        f"[{label}] Puerta Regulatoria: {g.status}",
        f"  ECL_real_total      : ${e.ecl_real_total:,.2f}",
        (
            f"  ECL_estimado_total  : ${e.ecl_estimated_total:,.2f} "
            f"(cobertura={e.coverage_ratio:.4f}x, gap=${e.total_gap_dollars:+,.2f})"
        ),
        (
            f"  Subestimación indiv.: {e.underestimation_rate:.2%} "
            f"(límite <= {g.max_underestimation_rate:.2%})"
        ),
        f"  MAE(ECL_j) global   : ${e.mae_ecl:,.2f} | WAPE: {e.wape_ecl:.2%}",
        (
            f"  MAE/MAPE (ECL>=${e.mape_min_ecl:.0f}) : ${e.mae_ecl_defaults:,.2f} | "
            f"MAPE={e.mape_ecl_defaults:.2%} (n={e.n_positive_ecl:,})"
        ),
        (
            f"  Componentes         : PD AUC={c.pd_roc_auc:.4f}, PR-AUC={c.pd_pr_auc:.4f}, "
            f"Brier={c.pd_brier:.4f} | CCF MAE={c.ccf_mae:.4f} | LGD MAE={c.lgd_mae:.4f}"
        ),
    ]
    for reason in g.reasons:
        lines.append(f"  Motivo descarte     : {reason}")
    return "\n".join(lines)


from credit_loss.evaluation.stress_test import (  # noqa: E402
    StressMode,
    StressScenario,
    StressScenarioResult,
    build_stress_scenarios,
    format_stress_test_summary,
    run_stress_test,
    stress_results_to_frame,
)

__all__ = [
    "ComponentMetrics",
    "ECLMetrics",
    "EvaluationReport",
    "GateStatus",
    "RegulatoryGateResult",
    "StressMode",
    "StressScenario",
    "StressScenarioResult",
    "build_stress_scenarios",
    "compute_component_metrics",
    "compute_ecl_metrics",
    "evaluate_predictions",
    "evaluate_regulatory_gate",
    "format_evaluation_report",
    "format_stress_test_summary",
    "run_stress_test",
    "stress_results_to_frame",
]
