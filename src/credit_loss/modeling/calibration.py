"""Políticas conservadoras calibradas exclusivamente sobre predicciones OOF de train."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from credit_loss.config import CalibrationConfig, ModelingConfig, PolicyProfile
from credit_loss.modeling.components import ConservativePolicy


@dataclass(frozen=True, slots=True)
class CalibrationSummary:
    """Resumen auditable de parámetros ajustados sobre OOF por una ConservativePolicy."""

    policy_name: str
    profile: PolicyProfile
    beta: float
    tau: float
    base_scale: float
    delta: float | None
    cap_to_funded_amnt: bool
    oof_underestimation_rate: float
    oof_coverage_ratio: float
    fallback_triggered: bool


def _as_float64(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _apply_financial_cap(
    ecl: np.ndarray,
    funded_amnt: np.ndarray | None,
    *,
    cap_to_funded_amnt: bool,
) -> np.ndarray:
    clipped = np.clip(ecl, 0.0, None)
    if cap_to_funded_amnt and funded_amnt is not None:
        return np.minimum(clipped, np.clip(_as_float64(funded_amnt), 0.0, None))
    return clipped


def _compute_coverage(ecl_est: np.ndarray, ecl_real: np.ndarray) -> float:
    real_total = float(np.sum(ecl_real))
    if real_total <= 0.0:
        return float("inf") if float(np.sum(ecl_est)) > 0.0 else 1.0
    return float(np.sum(ecl_est) / real_total)


def _calibrate_base_scale_for_coverage(
    eval_fn,
    *,
    ecl_real: np.ndarray,
    min_coverage: float,
) -> tuple[float, np.ndarray, bool]:
    """Encuentra el mínimo base_scale >= 1.0 que cumple min_coverage sin violar la cota."""
    est = eval_fn(1.0)
    if _compute_coverage(est, ecl_real) >= min_coverage:
        return 1.0, est, True

    hi = 1.0
    while hi < 1e4:
        hi *= 2.0
        est_hi = eval_fn(hi)
        if _compute_coverage(est_hi, ecl_real) >= min_coverage:
            lo = hi / 2.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                if _compute_coverage(eval_fn(mid), ecl_real) >= min_coverage:
                    hi = mid
                else:
                    lo = mid
            return hi, eval_fn(hi), True

    # Resguardo extremo: ni siquiera un escalado muy alto alcanza min_coverage (p. ej. tope funded).
    return hi, eval_fn(hi), False


def _validate_fit_inputs(
    pd_oof: np.ndarray,
    lgd_oof: np.ndarray,
    ead_oof: np.ndarray,
    ecl_real: np.ndarray,
    funded_amnt: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    p = np.clip(_as_float64(pd_oof), 0.0, 1.0)
    lgd = np.clip(_as_float64(lgd_oof), 0.0, 1.0)
    ead = np.clip(_as_float64(ead_oof), 0.0, None)
    real = np.clip(_as_float64(ecl_real), 0.0, None)
    funded = None if funded_amnt is None else np.clip(_as_float64(funded_amnt), 0.0, None)

    if p.size == 0:
        raise ValueError("No se puede calibrar una política conservadora sobre 0 filas.")
    if not (p.shape == lgd.shape == ead.shape == real.shape):
        raise ValueError("Las entradas OOF de calibración deben tener la misma forma.")
    if funded is not None and funded.shape != p.shape:
        raise ValueError("funded_amnt debe tener la misma forma que pd_oof.")
    return p, lgd, ead, real, funded


class EfficiencyKnapsackPolicy:
    """Política capital_optimal: prioriza la cola por PD / costo extra en dólares."""

    def __init__(self, config: CalibrationConfig) -> None:
        self._config = config
        self._beta: float | None = None
        self._tau: float | None = None
        self._base_scale: float = 1.0
        self._summary: CalibrationSummary | None = None

    @property
    def name(self) -> str:
        return "efficiency_knapsack"

    @property
    def summary(self) -> CalibrationSummary:
        if self._summary is None:
            raise RuntimeError(
                "EfficiencyKnapsackPolicy debe ajustarse con fit() antes de leer summary."
            )
        return self._summary

    def _eval(
        self,
        *,
        pd: np.ndarray,
        sev: np.ndarray,
        ecl_raw: np.ndarray,
        funded: np.ndarray | None,
        beta: float,
        tau: float,
        base_scale: float,
    ) -> np.ndarray:
        cap = self._config.cap_to_funded_amnt
        ecl_base = _apply_financial_cap(base_scale * ecl_raw, funded, cap_to_funded_amnt=cap)
        ecl_high = _apply_financial_cap(
            np.maximum(base_scale * ecl_raw, beta * sev),
            funded,
            cap_to_funded_amnt=cap,
        )
        # El puntaje de prioridad usa ecl_raw sin base_scale para que el ranking sea estable.
        raw_base = _apply_financial_cap(ecl_raw, funded, cap_to_funded_amnt=cap)
        raw_high = _apply_financial_cap(
            np.maximum(ecl_raw, beta * sev),
            funded,
            cap_to_funded_amnt=cap,
        )
        delta_cost = np.maximum(raw_high - raw_base, 1.0)
        score = pd / delta_cost
        return np.where(score >= tau, ecl_high, ecl_base)

    def fit(
        self,
        *,
        pd_oof: np.ndarray,
        lgd_oof: np.ndarray,
        ead_oof: np.ndarray,
        ecl_real: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> EfficiencyKnapsackPolicy:
        pd, lgd, ead, real, funded = _validate_fit_inputs(
            pd_oof, lgd_oof, ead_oof, ecl_real, funded_amnt
        )
        sev = lgd * ead
        ecl_raw = pd * sev
        n = pd.size
        target_under = self._config.target_underestimation_rate
        min_cov = self._config.min_coverage_ratio
        cap = self._config.cap_to_funded_amnt
        max_under = int(np.floor(target_under * n))

        best_feasible: tuple[float, float, float, float, float, float] | None = None
        fallback_candidate: tuple[float, float, float, float, float, float] | None = None

        for beta in self._config.beta_grid:
            raw_base = _apply_financial_cap(ecl_raw, funded, cap_to_funded_amnt=cap)
            raw_high = _apply_financial_cap(
                np.maximum(ecl_raw, beta * sev), funded, cap_to_funded_amnt=cap
            )
            delta_cost = np.maximum(raw_high - raw_base, 1.0)
            score = pd / delta_cost
            order = np.argsort(score)[::-1]

            under_base = (raw_base < real).astype(np.int32)
            under_high = (raw_high < real).astype(np.int32)
            total_under = int(np.sum(under_base))

            if total_under <= max_under:
                tau = float("inf")
                feasible_under = True
            else:
                cum_gain = np.cumsum(under_base[order] - under_high[order])
                needed = total_under - max_under
                idx = int(np.searchsorted(cum_gain, needed, side="left"))
                if idx < n:
                    tau = float(score[order[idx]])
                    feasible_under = True
                else:
                    tau = 0.0
                    feasible_under = False

            base_scale, est, feasible_cov = _calibrate_base_scale_for_coverage(
                lambda bs, b=beta, t=tau: self._eval(
                    pd=pd,
                    sev=sev,
                    ecl_raw=ecl_raw,
                    funded=funded,
                    beta=b,
                    tau=t,
                    base_scale=bs,
                ),
                ecl_real=real,
                min_coverage=min_cov,
            )
            under_rate = float(np.mean(est < real))
            cov_ratio = _compute_coverage(est, real)
            total_ecl = float(np.sum(est))
            is_feasible = feasible_under and feasible_cov and (under_rate <= target_under + 1e-12)
            candidate = (total_ecl, under_rate, cov_ratio, beta, tau, base_scale)

            if is_feasible:
                if best_feasible is None or candidate[0] < best_feasible[0]:
                    best_feasible = candidate
            elif (
                fallback_candidate is None
                or under_rate < fallback_candidate[1]
                or (under_rate == fallback_candidate[1] and beta > fallback_candidate[3])
            ):
                fallback_candidate = candidate

        fallback_triggered = best_feasible is None
        chosen = best_feasible if best_feasible is not None else fallback_candidate
        assert chosen is not None
        _, under_rate, cov_ratio, beta, tau, base_scale = chosen

        self._beta = beta
        self._tau = tau
        self._base_scale = base_scale
        self._summary = CalibrationSummary(
            policy_name=self.name,
            profile="capital_optimal",
            beta=beta,
            tau=tau,
            base_scale=base_scale,
            delta=None,
            cap_to_funded_amnt=cap,
            oof_underestimation_rate=under_rate,
            oof_coverage_ratio=cov_ratio,
            fallback_triggered=fallback_triggered,
        )
        return self

    def apply(
        self,
        *,
        pd: np.ndarray,
        lgd: np.ndarray,
        ead: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._beta is None or self._tau is None:
            raise RuntimeError(
                "EfficiencyKnapsackPolicy debe ajustarse con fit() antes de apply()."
            )
        p = np.clip(_as_float64(pd), 0.0, 1.0)
        l_arr = np.clip(_as_float64(lgd), 0.0, 1.0)
        e_arr = np.clip(_as_float64(ead), 0.0, None)
        if p.size == 0:
            return np.empty(0, dtype=np.float64)
        sev = l_arr * e_arr
        ecl_raw = p * sev
        return self._eval(
            pd=p,
            sev=sev,
            ecl_raw=ecl_raw,
            funded=funded_amnt,
            beta=self._beta,
            tau=self._tau,
            base_scale=self._base_scale,
        )


class SmoothTailRampPolicy:
    """Política accuracy_optimal: rampa continua monótona en PD sin escalón brusco."""

    def __init__(self, config: CalibrationConfig) -> None:
        self._config = config
        self._beta: float | None = None
        self._tau_high: float | None = None
        self._base_scale: float = 1.0
        self._summary: CalibrationSummary | None = None

    @property
    def name(self) -> str:
        return "smooth_tail_ramp"

    @property
    def summary(self) -> CalibrationSummary:
        if self._summary is None:
            raise RuntimeError(
                "SmoothTailRampPolicy debe ajustarse con fit() antes de leer summary."
            )
        return self._summary

    def _eval(
        self,
        *,
        pd: np.ndarray,
        sev: np.ndarray,
        ecl_raw: np.ndarray,
        funded: np.ndarray | None,
        beta: float,
        tau_high: float,
        base_scale: float,
    ) -> np.ndarray:
        delta = self._config.smooth_ramp_delta
        base = base_scale * ecl_raw
        high = np.maximum(base, beta * sev)
        w = np.clip((pd - (tau_high - delta)) / delta, 0.0, 1.0)
        est = (1.0 - w) * base + w * high
        return _apply_financial_cap(est, funded, cap_to_funded_amnt=self._config.cap_to_funded_amnt)

    def fit(
        self,
        *,
        pd_oof: np.ndarray,
        lgd_oof: np.ndarray,
        ead_oof: np.ndarray,
        ecl_real: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> SmoothTailRampPolicy:
        pd, lgd, ead, real, funded = _validate_fit_inputs(
            pd_oof, lgd_oof, ead_oof, ecl_real, funded_amnt
        )
        sev = lgd * ead
        ecl_raw = pd * sev
        target_under = self._config.target_underestimation_rate
        min_cov = self._config.min_coverage_ratio
        delta = self._config.smooth_ramp_delta
        upper_tau = 1.0 + delta

        best_feasible: tuple[float, float, float, float, float, float, float] | None = None
        fallback_candidate: tuple[float, float, float, float, float, float, float] | None = None

        for beta in self._config.beta_grid:
            est_all_high = self._eval(
                pd=pd,
                sev=sev,
                ecl_raw=ecl_raw,
                funded=funded,
                beta=beta,
                tau_high=0.0,
                base_scale=1.0,
            )
            est_all_base = self._eval(
                pd=pd,
                sev=sev,
                ecl_raw=ecl_raw,
                funded=funded,
                beta=beta,
                tau_high=upper_tau,
                base_scale=1.0,
            )
            if float(np.mean(est_all_base < real)) <= target_under:
                tau_high = upper_tau
                feasible_under = True
            elif float(np.mean(est_all_high < real)) > target_under:
                tau_high = 0.0
                feasible_under = False
            else:
                lo, hi = 0.0, upper_tau
                for _ in range(36):
                    mid = 0.5 * (lo + hi)
                    est_mid = self._eval(
                        pd=pd,
                        sev=sev,
                        ecl_raw=ecl_raw,
                        funded=funded,
                        beta=beta,
                        tau_high=mid,
                        base_scale=1.0,
                    )
                    if float(np.mean(est_mid < real)) <= target_under:
                        lo = mid
                    else:
                        hi = mid
                tau_high = lo
                feasible_under = True

            base_scale, est, feasible_cov = _calibrate_base_scale_for_coverage(
                lambda bs, b=beta, t=tau_high: self._eval(
                    pd=pd,
                    sev=sev,
                    ecl_raw=ecl_raw,
                    funded=funded,
                    beta=b,
                    tau_high=t,
                    base_scale=bs,
                ),
                ecl_real=real,
                min_coverage=min_cov,
            )
            mae = float(np.mean(np.abs(est - real)))
            total_ecl = float(np.sum(est))
            under_rate = float(np.mean(est < real))
            cov_ratio = _compute_coverage(est, real)
            is_feasible = feasible_under and feasible_cov and (under_rate <= target_under + 1e-12)
            candidate = (mae, total_ecl, under_rate, cov_ratio, beta, tau_high, base_scale)

            if is_feasible:
                if best_feasible is None or (candidate[0], candidate[1]) < (
                    best_feasible[0],
                    best_feasible[1],
                ):
                    best_feasible = candidate
            elif (
                fallback_candidate is None
                or under_rate < fallback_candidate[2]
                or (under_rate == fallback_candidate[2] and beta > fallback_candidate[4])
            ):
                fallback_candidate = candidate

        fallback_triggered = best_feasible is None
        chosen = best_feasible if best_feasible is not None else fallback_candidate
        assert chosen is not None
        _, _, under_rate, cov_ratio, beta, tau_high, base_scale = chosen

        self._beta = beta
        self._tau_high = tau_high
        self._base_scale = base_scale
        self._summary = CalibrationSummary(
            policy_name=self.name,
            profile="accuracy_optimal",
            beta=beta,
            tau=tau_high,
            base_scale=base_scale,
            delta=delta,
            cap_to_funded_amnt=self._config.cap_to_funded_amnt,
            oof_underestimation_rate=under_rate,
            oof_coverage_ratio=cov_ratio,
            fallback_triggered=fallback_triggered,
        )
        return self

    def apply(
        self,
        *,
        pd: np.ndarray,
        lgd: np.ndarray,
        ead: np.ndarray,
        funded_amnt: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._beta is None or self._tau_high is None:
            raise RuntimeError("SmoothTailRampPolicy debe ajustarse con fit() antes de apply().")
        p = np.clip(_as_float64(pd), 0.0, 1.0)
        l_arr = np.clip(_as_float64(lgd), 0.0, 1.0)
        e_arr = np.clip(_as_float64(ead), 0.0, None)
        if p.size == 0:
            return np.empty(0, dtype=np.float64)
        sev = l_arr * e_arr
        ecl_raw = p * sev
        return self._eval(
            pd=p,
            sev=sev,
            ecl_raw=ecl_raw,
            funded=funded_amnt,
            beta=self._beta,
            tau_high=self._tau_high,
            base_scale=self._base_scale,
        )


def build_conservative_policy(
    modeling: ModelingConfig,
    *,
    profile: PolicyProfile | None = None,
) -> ConservativePolicy:
    """Construye la política conservadora correspondiente al perfil configurado."""
    effective_profile: PolicyProfile = profile or modeling.policy_profile
    if effective_profile == "capital_optimal":
        return EfficiencyKnapsackPolicy(config=modeling.calibration)
    if effective_profile == "accuracy_optimal":
        return SmoothTailRampPolicy(config=modeling.calibration)
    raise ValueError(f"Perfil de política no soportado: {effective_profile}")
