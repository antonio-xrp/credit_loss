"""Puerta regulatoria innegociable para evaluación y promoción de modelos ECL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from credit_loss.config import RegulatoryConfig
from credit_loss.evaluation.metrics import ECLMetrics

GateStatus = Literal["PASS", "DISQUALIFIED"]


@dataclass(frozen=True, slots=True)
class RegulatoryGateResult:
    """Resultado verificable de la puerta regulatoria sobre una evaluación ECL."""

    status: GateStatus
    passes_total_coverage: bool
    passes_underestimation_rate: bool
    ecl_real_total: float
    ecl_estimated_total: float
    underestimation_rate: float
    max_underestimation_rate: float
    reasons: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


def evaluate_regulatory_gate(
    metrics: ECLMetrics,
    regulatory: RegulatoryConfig,
) -> RegulatoryGateResult:
    """Clasifica una corrida como PASS o DISQUALIFIED según las dos restricciones duras."""
    passes_total = (
        metrics.ecl_estimated_total > metrics.ecl_real_total
        if regulatory.require_strict_total_coverage
        else metrics.ecl_estimated_total >= metrics.ecl_real_total
    )
    passes_under = metrics.underestimation_rate <= regulatory.max_underestimation_rate

    reasons: list[str] = []
    if not passes_total:
        op = ">" if regulatory.require_strict_total_coverage else ">="
        reasons.append(
            f"Cobertura total insuficiente: ECL_est (${metrics.ecl_estimated_total:,.2f}) "
            f"no cumple {op} ECL_real (${metrics.ecl_real_total:,.2f})."
        )
    if not passes_under:
        reasons.append(
            f"Tasa de subestimación excedida: {metrics.underestimation_rate:.2%} "
            f"> límite {regulatory.max_underestimation_rate:.2%}."
        )

    status: GateStatus = "PASS" if (passes_total and passes_under) else "DISQUALIFIED"
    return RegulatoryGateResult(
        status=status,
        passes_total_coverage=passes_total,
        passes_underestimation_rate=passes_under,
        ecl_real_total=metrics.ecl_real_total,
        ecl_estimated_total=metrics.ecl_estimated_total,
        underestimation_rate=metrics.underestimation_rate,
        max_underestimation_rate=regulatory.max_underestimation_rate,
        reasons=tuple(reasons),
    )
