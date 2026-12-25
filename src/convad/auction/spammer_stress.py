"""Monte Carlo verification for DSIC, IR, clean-market parity, and bilateral 5x spammer stress."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np

from convad.schema import AuctionCandidate
from .dsic_mixed import AuctionConfig, run_single_slot_auction


@dataclass(frozen=True)
class StressReport:
    n_auctions: int
    dsic_deviations_tested: int
    dsic_violations: int
    ir_violations: int
    clean_serve_rate: float
    clean_cpm_win_share: float
    clean_avg_rel: float
    clean_ecpm_usd: float
    spam_5x_cpm_low_win_rate: float
    spam_5x_cpm_mid_win_rate: float
    spam_5x_cpc_low_win_rate: float
    spam_5x_cpc_mid_win_rate: float


def _sample_clean_slate(
    rng: np.random.Generator,
    n_candidates: int = 8,
    cpm_share: float = 0.20,
) -> list[AuctionCandidate]:
    cands: list[AuctionCandidate] = []
    for idx in range(n_candidates):
        is_cpm = rng.random() < cpm_share
        rel = float(np.clip(rng.beta(7.0, 2.0), 0.35, 0.99))
        if is_cpm:
            bid = float(np.exp(rng.normal(np.log(48.0), 0.35)))
            btype = "CPM"
        else:
            bid = float(np.exp(rng.normal(np.log(0.85), 0.35)))
            btype = "CPC"
        cands.append(
            AuctionCandidate(
                sku_id=f"SKU_{idx:02d}",
                advertiser_id=f"ADV_{idx:02d}",
                bid_type=btype,
                bid_usd=bid,
                rel_prob=rel,
                base_ctr=0.06,
                constraints_ok=True,
            )
        )
    return cands


def run_auction_stress_suite(
    cfg: AuctionConfig = AuctionConfig(),
    n_clean: int = 10_000,
    n_dsic_auctions: int = 10_000,
    n_spam: int = 5_000,
    seed: int = 20261225,
) -> StressReport:
    rng = np.random.default_rng(seed)

    # 1. Clean market + IR check
    ir_violations = 0
    served_count = 0
    cpm_wins = 0
    rel_sum = 0.0
    ecpm_sum = 0.0

    for _ in range(n_clean):
        p_ad = float(rng.uniform(0.80, 0.99))
        slate = _sample_clean_slate(rng)
        out = run_single_slot_auction(slate, p_ad=p_ad, cfg=cfg)
        if out.served:
            served_count += 1
            if out.payment_usd < -1e-12 or out.payment_usd > out.winner_bid_usd + 1e-12:
                ir_violations += 1
            if out.winner_bid_type == "CPM":
                cpm_wins += 1
            rel_sum += out.winner_rel_prob
            ecpm_sum += out.model_ecpm_usd

    # 2. DSIC check (4 deviations per auction => 40,000 tests when n_dsic_auctions=10,000)
    dsic_tested = 0
    dsic_violations = 0
    multipliers = (0.5, 0.85, 1.15, 2.0)
    for _ in range(n_dsic_auctions):
        p_ad = float(rng.uniform(0.80, 0.99))
        slate = _sample_clean_slate(rng)
        target_idx = int(rng.integers(0, len(slate)))
        target = slate[target_idx]
        true_val = target.bid_usd

        truth_out = run_single_slot_auction(slate, p_ad=p_ad, cfg=cfg)
        if truth_out.served and truth_out.winner_sku_id == target.sku_id:
            truth_util = (true_val - truth_out.payment_usd) * truth_out.winner_weight
        else:
            truth_util = 0.0

        for mult in multipliers:
            dsic_tested += 1
            mod_slate = list(slate)
            mod_slate[target_idx] = target.model_copy(update={"bid_usd": true_val * mult})
            dev_out = run_single_slot_auction(mod_slate, p_ad=p_ad, cfg=cfg)
            if dev_out.served and dev_out.winner_sku_id == target.sku_id:
                if dev_out.payment_usd < -1e-12 or dev_out.payment_usd > dev_out.winner_bid_usd + 1e-12:
                    ir_violations += 1
                dev_util = (true_val - dev_out.payment_usd) * dev_out.winner_weight
            else:
                dev_util = 0.0
            if dev_util > truth_util + 1e-10:
                dsic_violations += 1

    # 3. Bilateral 5x CPC & CPM Spammer Stress Test
    def _spam_takeover(bid_type: str, bid_usd: float, rel_lo: float, rel_hi: float) -> float:
        wins = 0
        for _ in range(n_spam):
            p_ad = float(rng.uniform(0.80, 0.99))
            slate = _sample_clean_slate(rng)
            spammer = AuctionCandidate(
                sku_id="SPAM_00",
                advertiser_id="ADV_SPAM",
                bid_type=bid_type,
                bid_usd=bid_usd,
                rel_prob=float(rng.uniform(rel_lo, rel_hi)),
                base_ctr=0.06,
                constraints_ok=True,
            )
            out = run_single_slot_auction(slate + [spammer], p_ad=p_ad, cfg=cfg)
            if out.served and out.winner_sku_id == "SPAM_00":
                wins += 1
        return wins / n_spam

    cpm_low = _spam_takeover("CPM", 5.0 * 48.0, 0.55, 0.65)
    cpm_mid = _spam_takeover("CPM", 5.0 * 48.0, 0.65, 0.72)
    cpc_low = _spam_takeover("CPC", 5.0 * 0.85, 0.55, 0.65)
    cpc_mid = _spam_takeover("CPC", 5.0 * 0.85, 0.65, 0.72)

    return StressReport(
        n_auctions=n_clean,
        dsic_deviations_tested=dsic_tested,
        dsic_violations=dsic_violations,
        ir_violations=ir_violations,
        clean_serve_rate=served_count / n_clean,
        clean_cpm_win_share=(cpm_wins / served_count) if served_count else 0.0,
        clean_avg_rel=(rel_sum / served_count) if served_count else 0.0,
        clean_ecpm_usd=(ecpm_sum / served_count) if served_count else 0.0,
        spam_5x_cpm_low_win_rate=cpm_low,
        spam_5x_cpm_mid_win_rate=cpm_mid,
        spam_5x_cpc_low_win_rate=cpc_low,
        spam_5x_cpc_mid_win_rate=cpc_mid,
    )
