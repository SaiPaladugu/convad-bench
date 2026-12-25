"""Automated invariant tests for the symmetric quality-ramped DSIC mixed CPC/CPM auction."""

import pytest

from convad.auction import (
    AuctionConfig,
    compute_quality_ramp,
    evaluate_oracle_outcome,
    run_single_slot_auction,
)
from convad.auction.spammer_stress import run_auction_stress_suite
from convad.schema import AuctionCandidate


def test_boundary_no_zero_division() -> None:
    cfg = AuctionConfig()
    assert compute_quality_ramp(cfg.tau_rel, cfg) >= 0.15
    cand = AuctionCandidate(
        sku_id="BOUNDARY_1",
        advertiser_id="ADV_1",
        bid_type="CPM",
        bid_usd=100.0,
        rel_prob=cfg.tau_rel,
        base_ctr=0.06,
    )
    out = run_single_slot_auction([cand], p_ad=0.95, cfg=cfg)
    assert out.winner_weight >= 0.0
    if out.served:
        assert 0.0 <= out.payment_usd <= cand.bid_usd


def test_invalid_config_rejects_tau_le_ramp_zero() -> None:
    with pytest.raises(ValueError):
        AuctionConfig(tau_rel=0.55, ramp_zero=0.55)


def test_deadline_drop_prevents_serving() -> None:
    cand = AuctionCandidate(
        sku_id="FAST_1",
        advertiser_id="ADV_1",
        bid_type="CPC",
        bid_usd=2.0,
        rel_prob=0.95,
    )
    out = run_single_slot_auction([cand], p_ad=0.95, latency_ms=520.0, deadline_ms=500.0)
    assert not out.served
    assert out.dropped_by_deadline


def test_oracle_exposes_miscalibration_overcharge() -> None:
    cand = AuctionCandidate(
        sku_id="TRAP_1",
        advertiser_id="ADV_1",
        bid_type="CPC",
        bid_usd=1.50,
        rel_prob=0.92,
        base_ctr=0.06,
    )
    out = run_single_slot_auction([cand], p_ad=0.95)
    assert out.served
    # Ground truth is NO-AD (0) and Irrelevant SKU ("I")
    oracle = evaluate_oracle_outcome(
        outcome=out,
        gold_ad_eligible=0,
        esci_label="I",
        constraints_ok=True,
        base_ctr=0.06,
    )
    assert oracle.realized_revenue_usd == 0.0
    assert oracle.realized_net_welfare_usd < 0.0
    assert oracle.model_ecpm_overcharge_usd > 0.0


def test_dsic_ir_and_bilateral_5x_spammer_immunity() -> None:
    report = run_auction_stress_suite(
        n_clean=10_000,
        n_dsic_auctions=10_000,
        n_spam=5_000,
        seed=20261225,
    )
    assert report.dsic_deviations_tested == 40_000
    assert report.dsic_violations == 0
    assert report.ir_violations == 0
    assert report.clean_cpm_win_share >= 0.12
    assert report.clean_avg_rel >= 0.88
    assert report.spam_5x_cpm_low_win_rate == 0.0
    assert report.spam_5x_cpm_mid_win_rate <= 0.005
    assert report.spam_5x_cpc_low_win_rate == 0.0
    assert report.spam_5x_cpc_mid_win_rate <= 0.005
