"""Unit tests for Alpha-Spending FWER, Marginal FAR LTT-FST, SCRC-I vacuousness, and Prior Shift."""

import numpy as np

from convad.calibration import (
    audit_scrc_i_feasibility,
    project_production_fdr,
    run_scrc_t_stage2,
    select_alpha_spending_fdr_threshold,
    select_marginal_far_ltt_threshold,
)


def test_scrc_i_is_vacuous_at_n_cal_350() -> None:
    res = audit_scrc_i_feasibility(n_cal=350, p_sel_hat=0.25, delta=0.05)
    assert res.is_vacuous_at_10pct
    assert res.min_feasible_alpha > 0.35


def test_scrc_t_stage2_has_power_at_m_90() -> None:
    rng = np.random.default_rng(7)
    scores = rng.uniform(0.5, 0.99, size=90)
    # Only candidates with score < 0.72 are irrelevant (loss=1)
    losses = (scores < 0.72).astype(float)
    res = run_scrc_t_stage2(scores, losses, candidate_lambdas=np.linspace(0.5, 0.95, 46), alpha_stage2=0.05)
    assert res.selected_lambda2 is not None
    assert 0.65 <= res.selected_lambda2 <= 0.75


def test_alpha_spending_controls_fwer_under_null() -> None:
    rng = np.random.default_rng(123)
    # Null scenario: every threshold has true conditional FDR = 0.1001 > 0.10
    n_trials = 2_000
    false_rejections = 0
    taus = [0.4, 0.6, 0.8]
    for _ in range(n_trials):
        scores = rng.uniform(0.0, 1.0, size=350)
        y_ad = (rng.random(350) >= 0.1001).astype(int)
        out = select_alpha_spending_fdr_threshold(scores, y_ad, taus, alpha_fdr=0.10)
        if out.selected_tau is not None:
            false_rejections += 1
    fwer = false_rejections / n_trials
    assert fwer <= 0.05


def test_marginal_far_ltt_fst_stops_on_first_failure() -> None:
    scores = np.array([0.95] * 2 + [0.70] * 10 + [0.10] * 238)
    y_ad = np.zeros(250, dtype=int)
    res = select_marginal_far_ltt_threshold(scores, y_ad, candidate_taus=[0.5, 0.8, 0.9], alpha_far=0.03, delta=0.05)
    # At tau=0.9 and 0.8: k=2/250 => p=0.020 <= 0.05 (pass); at tau=0.5: k=12/250 (fail)
    assert res.selected_tau == 0.8
    assert res.k_false_ads_at_selected == 2


def test_stratified_prior_shift_avoids_homogeneous_overestimate() -> None:
    # FPR_org = 1%, FPR_adv = 9%, TPR = 85%, 50/50 split on benchmark NO-AD
    proj = project_production_fdr(
        k_fp_org=10,
        n_neg_org=1000,
        k_fp_adv=90,
        n_neg_adv=1000,
        k_tp=850,
        n_pos=1000,
        pi_target=0.10,
        rho_adv_target=0.08,
        eta_stage2_irrel=0.05,
    )
    assert proj.fdr_homogeneous_point > 0.30
    assert 0.12 <= proj.fdr_stratified_point <= 0.17
    assert proj.fdr_e2e_stratified_point > proj.fdr_stratified_point
    assert proj.fdr_stratified_ucb >= proj.fdr_stratified_point
