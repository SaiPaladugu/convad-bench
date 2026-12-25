"""Subpopulation-aware prior-shift FDR projection (35% benchmark -> 15% and 10% organic AD)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
from scipy.stats import beta as beta_dist


@dataclass(frozen=True)
class PriorShiftProjection:
    pi_target: float
    rho_adv_target: float
    eta_stage2_irrel: float
    fdr_homogeneous_point: float
    fdr_homogeneous_ucb: float
    fdr_stratified_point: float
    fdr_stratified_ucb: float
    fdr_e2e_stratified_point: float
    fdr_e2e_stratified_ucb: float


def compute_clopper_pearson_bounds(k: int, n: int, delta_one_sided: float) -> Tuple[float, float]:
    """Exact one-sided Clopper-Pearson (LCB, UCB) for Binomial(n, p) at level delta_one_sided."""
    if n <= 0:
        return 0.0, 1.0
    lcb = 0.0 if k == 0 else float(beta_dist.ppf(delta_one_sided, k, n - k + 1))
    ucb = 1.0 if k == n else float(beta_dist.ppf(1.0 - delta_one_sided, k + 1, n - k))
    return lcb, ucb


def _bayes_fdr(pi: float, fpr: float, tpr: float) -> float:
    num = (1.0 - pi) * fpr
    den = pi * tpr + num
    return (num / den) if den > 0.0 else 0.0


def project_production_fdr(
    k_fp_org: int,
    n_neg_org: int,
    k_fp_adv: int,
    n_neg_adv: int,
    k_tp: int,
    n_pos: int,
    pi_target: float = 0.10,
    rho_adv_target: float = 0.08,
    eta_stage2_irrel: float = 0.0,
    delta: float = 0.05,
) -> PriorShiftProjection:
    """Report BOTH worst-case homogeneous stress-test UCB and stratified production projection."""
    # Point estimates
    fpr_org = k_fp_org / n_neg_org if n_neg_org > 0 else 0.0
    fpr_adv = k_fp_adv / n_neg_adv if n_neg_adv > 0 else 0.0
    fpr_pool = (k_fp_org + k_fp_adv) / (n_neg_org + n_neg_adv) if (n_neg_org + n_neg_adv) > 0 else 0.0
    tpr = k_tp / n_pos if n_pos > 0 else 0.0

    # Simultaneous Clopper-Pearson union bounds (delta/2 for homogeneous, delta/3 for stratified)
    _, fpr_pool_ucb = compute_clopper_pearson_bounds(k_fp_org + k_fp_adv, n_neg_org + n_neg_adv, delta / 2.0)
    tpr_lcb_2, _ = compute_clopper_pearson_bounds(k_tp, n_pos, delta / 2.0)

    _, fpr_org_ucb = compute_clopper_pearson_bounds(k_fp_org, n_neg_org, delta / 3.0)
    _, fpr_adv_ucb = compute_clopper_pearson_bounds(k_fp_adv, n_neg_adv, delta / 3.0)
    tpr_lcb_3, _ = compute_clopper_pearson_bounds(k_tp, n_pos, delta / 3.0)

    fpr_strat_pt = (1.0 - rho_adv_target) * fpr_org + rho_adv_target * fpr_adv
    fpr_strat_ucb = (1.0 - rho_adv_target) * fpr_org_ucb + rho_adv_target * fpr_adv_ucb

    fdr_hom_pt = _bayes_fdr(pi_target, fpr_pool, tpr)
    fdr_hom_ucb = _bayes_fdr(pi_target, fpr_pool_ucb, tpr_lcb_2)
    fdr_strat_pt = _bayes_fdr(pi_target, fpr_strat_pt, tpr)
    fdr_strat_ucb = _bayes_fdr(pi_target, fpr_strat_ucb, tpr_lcb_3)

    fdr_e2e_pt = fdr_strat_pt + (1.0 - fdr_strat_pt) * eta_stage2_irrel
    fdr_e2e_ucb = fdr_strat_ucb + (1.0 - fdr_strat_ucb) * eta_stage2_irrel

    return PriorShiftProjection(
        pi_target=pi_target,
        rho_adv_target=rho_adv_target,
        eta_stage2_irrel=eta_stage2_irrel,
        fdr_homogeneous_point=fdr_hom_pt,
        fdr_homogeneous_ucb=fdr_hom_ucb,
        fdr_stratified_point=fdr_strat_pt,
        fdr_stratified_ucb=fdr_strat_ucb,
        fdr_e2e_stratified_point=fdr_e2e_pt,
        fdr_e2e_stratified_ucb=fdr_e2e_ucb,
    )
