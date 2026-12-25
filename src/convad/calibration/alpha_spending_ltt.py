"""Val-Pre-Registered Alpha-Spending Exact-Binomial FDR Control & Marginal FAR LTT-FST."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class AlphaSpendingResult:
    selected_tau: Optional[float]
    selected_idx: Optional[int]
    alpha_fdr: float
    delta_total: float
    tested_thresholds: List[float]
    delta_schedule: List[float]
    m_selected: List[int]
    k_false_discoveries: List[int]
    p_values: List[float]
    passed_mask: List[bool]


@dataclass(frozen=True)
class MarginalLttResult:
    selected_tau: Optional[float]
    alpha_far: float
    delta: float
    n_cal: int
    n_negatives: int
    k_false_ads_at_selected: Optional[int]
    empirical_far_at_selected: Optional[float]
    p_value_at_selected: Optional[float]


def select_alpha_spending_fdr_threshold(
    scores_cal: Sequence[float],
    y_ad_cal: Sequence[int],
    pre_registered_taus: Sequence[float],
    alpha_fdr: float = 0.10,
    delta_schedule: Sequence[float] = (0.025, 0.015, 0.010),
) -> AlphaSpendingResult:
    """Finite-sample FWER-valid conditional FDR threshold selector on cal_conformal.

    Thresholds MUST be pre-registered strictly on val_dev (never peeked on cal_conformal)
    and sorted ascending (loosest to tightest) or any fixed order; we test all K candidates
    against their allocated alpha-spending budget sum(delta_j) <= delta and return the
    loosest (highest-recall) threshold whose exact binomial p-value <= delta_j.
    """
    if len(pre_registered_taus) != len(delta_schedule):
        raise ValueError("pre_registered_taus and delta_schedule must have identical length.")
    if any(d <= 0.0 for d in delta_schedule):
        raise ValueError("All delta_j entries must be strictly positive.")

    scores = np.asarray(scores_cal, dtype=np.float64)
    y_ad = np.asarray(y_ad_cal, dtype=np.int64)

    m_list: List[int] = []
    k_list: List[int] = []
    p_list: List[float] = []
    passed: List[bool] = []

    for tau, delta_j in zip(pre_registered_taus, delta_schedule):
        sel = scores >= tau
        m_j = int(np.sum(sel))
        k_j = int(np.sum(sel & (y_ad == 0)))
        if m_j == 0:
            p_val = 1.0
        else:
            p_val = float(binom.cdf(k_j, m_j, alpha_fdr))
        m_list.append(m_j)
        k_list.append(k_j)
        p_list.append(p_val)
        passed.append(p_val <= delta_j)

    # Pick loosest (minimum tau) passing threshold for maximum commercial recall
    passing_indices = [i for i, ok in enumerate(passed) if ok]
    if passing_indices:
        best_idx = min(passing_indices, key=lambda i: pre_registered_taus[i])
        best_tau: Optional[float] = float(pre_registered_taus[best_idx])
    else:
        best_idx = None
        best_tau = None

    return AlphaSpendingResult(
        selected_tau=best_tau,
        selected_idx=best_idx,
        alpha_fdr=alpha_fdr,
        delta_total=float(sum(delta_schedule)),
        tested_thresholds=[float(t) for t in pre_registered_taus],
        delta_schedule=[float(d) for d in delta_schedule],
        m_selected=m_list,
        k_false_discoveries=k_list,
        p_values=p_list,
        passed_mask=passed,
    )


def select_marginal_far_ltt_threshold(
    scores_cal: Sequence[float],
    y_ad_cal: Sequence[int],
    candidate_taus: Sequence[float],
    alpha_far: float = 0.02,
    delta: float = 0.05,
    on_negatives_only: bool = True,
) -> MarginalLttResult:
    """Learn-Then-Test Fixed-Sequence Testing (tightest to loosest) for monotonic FAR risk.

    Because marginal FAR is strictly non-increasing in tau with fixed denominator n_neg (or n_cal),
    testing thresholds top-down (tau_1 > tau_2 > ... > tau_M) and halting at the first non-rejection
    preserves finite-sample FWER <= delta without Bonferroni penalty.
    """
    scores = np.asarray(scores_cal, dtype=np.float64)
    y_ad = np.asarray(y_ad_cal, dtype=np.int64)
    neg_mask = y_ad == 0
    n_neg = int(np.sum(neg_mask))
    denom = n_neg if on_negatives_only else len(scores)
    if denom == 0:
        raise ValueError("Calibration split has zero negative examples.")

    ordered = sorted((float(t) for t in candidate_taus), reverse=True)
    selected_tau: Optional[float] = None
    selected_k: Optional[int] = None
    selected_p: Optional[float] = None

    for tau in ordered:
        k_fa = int(np.sum((scores >= tau) & neg_mask))
        p_val = float(binom.cdf(k_fa, denom, alpha_far))
        if p_val <= delta:
            selected_tau = tau
            selected_k = k_fa
            selected_p = p_val
        else:
            # Fixed-Sequence Testing MUST stop on the first non-rejection
            break

    return MarginalLttResult(
        selected_tau=selected_tau,
        alpha_far=alpha_far,
        delta=delta,
        n_cal=len(scores),
        n_negatives=n_neg,
        k_false_ads_at_selected=selected_k,
        empirical_far_at_selected=(selected_k / denom) if selected_k is not None else None,
        p_value_at_selected=selected_p,
    )
