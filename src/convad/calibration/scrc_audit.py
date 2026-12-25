"""SCRC-I finite-sample feasibility audit & SCRC-T Stage-2 slate risk control (arXiv:2512.12844v2)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence
import numpy as np


@dataclass(frozen=True)
class ScrcIAuditResult:
    n_cal: int
    p_sel_hat: float
    delta: float
    dkw_p_sel_lcb: float
    hoeffding_slack_on_selected: float
    min_feasible_alpha: float
    is_vacuous_at_10pct: bool


@dataclass(frozen=True)
class ScrcTResult:
    selected_lambda2: Optional[float]
    alpha_stage2: float
    m_selected_cal: int
    allowed_loss_budget: float
    empirical_loss_at_selected: Optional[float]


def audit_scrc_i_feasibility(
    n_cal: int = 350,
    p_sel_hat: float = 0.25,
    delta: float = 0.05,
) -> ScrcIAuditResult:
    """Compute the minimum non-vacuous alpha achievable by inductive SCRC-I (Eqs. 17-22).

    SCRC-I bounds conditional risk E[L | S=1] = E[L * 1{S=1}] / P(S=1) via a union-bound ratio:
      R_cond <= (hat_R_joint + eps_num) / max(eps, hat_P(S) - eps_den)
    With split budget delta/2 on numerator and denominator (one-sided Hoeffding, log(2/delta)),
    even at 0 empirical errors (hat_R_joint = 0), min_feasible_alpha = eps_num / (p_sel_hat - eps_den).
    """
    if n_cal <= 0 or not (0.0 < p_sel_hat <= 1.0):
        raise ValueError("Invalid n_cal or p_sel_hat.")
    # One-sided Hoeffding for each split term at level delta/2 => log(1 / (delta/2)) = log(2/delta)
    eps_1sided = math.sqrt(math.log(2.0 / delta) / (2.0 * n_cal))
    p_lcb = max(1e-6, p_sel_hat - eps_1sided)
    ratio_slack = eps_1sided / p_lcb
    min_alpha = min(1.0, ratio_slack)
    return ScrcIAuditResult(
        n_cal=n_cal,
        p_sel_hat=p_sel_hat,
        delta=delta,
        dkw_p_sel_lcb=p_lcb,
        hoeffding_slack_on_selected=ratio_slack,
        min_feasible_alpha=min_alpha,
        is_vacuous_at_10pct=min_alpha > 0.10,
    )


def run_scrc_t_stage2(
    stage2_scores_selected: Sequence[float],
    stage2_losses_selected: Sequence[float],
    candidate_lambdas: Sequence[float],
    alpha_stage2: float = 0.05,
) -> ScrcTResult:
    """Transductive SCRC-T (Theorem 2, Eq. 15) for Stage-2 monotonic candidate-slate loss.

    For bounded loss l in [0, 1] that is non-increasing in threshold lambda_2 (e.g., serving an
    irrelevant candidate when best_rel >= lambda_2), SCRC-T has ZERO Hoeffding/DKW slack:
      sum_{i in S_cal} l(i; lambda_2) <= ceil((m + 1) * alpha) - 1
    (here implemented using the continuous CRC threshold (m + 1) * alpha - 1).
    """
    scores = np.asarray(stage2_scores_selected, dtype=np.float64)
    losses = np.asarray(stage2_losses_selected, dtype=np.float64)
    m = len(scores)
    if m == 0:
        return ScrcTResult(None, alpha_stage2, 0, 0.0, None)

    budget = (m + 1) * alpha_stage2 - 1.0
    if budget < 0.0:
        return ScrcTResult(None, alpha_stage2, m, budget, None)

    # Search loosest (smallest) lambda_2 satisfying finite-sample conformal risk inequality
    best_lam: Optional[float] = None
    best_emp: Optional[float] = None
    for lam in sorted(float(x) for x in candidate_lambdas):
        # Loss occurs when candidate passes threshold lam and has ground-truth loss > 0
        total_loss = float(np.sum(np.where(scores >= lam, losses, 0.0)))
        if total_loss <= budget:
            best_lam = lam
            best_emp = total_loss / m
            break

    return ScrcTResult(
        selected_lambda2=best_lam,
        alpha_stage2=alpha_stage2,
        m_selected_cal=m,
        allowed_loss_budget=budget,
        empirical_loss_at_selected=best_emp,
    )
