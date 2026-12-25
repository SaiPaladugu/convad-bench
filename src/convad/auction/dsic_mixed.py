"""Symmetric Quality-Ramped Single-Slot Critical-Value DSIC Mixed CPC/CPM Auction.

Note on mechanism classification:
Because both CPC and CPM weights include a relevance-squashed quality ramp r_qual(rel) <= 1
plus a convex user-churn cost c_annoy(p_ad, rel), this is a quality-weighted single-slot
critical-value DSIC auction (not unweighted pure VCG social-welfare maximization).
Both w_i and c_annoy are strictly independent of bid b_i, guaranteeing:
  1. Dominant-Strategy Incentive Compatibility (DSIC) for both CPC and CPM bidders.
  2. Individual Rationality (0 <= payment <= bid) on every served impression.
  3. Zero division impossibility because tau_rel (0.65) > ramp_zero (0.55) => r_qual >= 0.16.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from convad.schema import AuctionCandidate, AuctionOutcome, EsciLabel


ESCI_ORACLE_GAINS: Dict[EsciLabel, float] = {
    "E": 1.0,
    "S": 0.6,
    "C": 0.25,
    "I": 0.0,
}


@dataclass(frozen=True)
class AuctionConfig:
    tau_rel: float = 0.65
    ramp_zero: float = 0.55
    ramp_full: float = 0.80
    min_ramp: float = 0.05
    default_base_ctr: float = 0.06
    alpha_annoy: float = 0.04
    beta_annoy: float = 3.0
    q_knee: float = 0.75
    r_noad: float = 0.0

    def __post_init__(self) -> None:
        if self.tau_rel <= self.ramp_zero:
            raise ValueError(
                f"tau_rel ({self.tau_rel}) must be strictly greater than ramp_zero ({self.ramp_zero}) "
                "to prevent boundary zero-division."
            )
        if self.ramp_full <= self.ramp_zero:
            raise ValueError("ramp_full must exceed ramp_zero.")
        if self.min_ramp <= 0.0:
            raise ValueError("min_ramp must be strictly positive.")


@dataclass(frozen=True)
class OracleEvaluation:
    realized_ctr: float
    realized_revenue_usd: float
    realized_ecpm_usd: float
    oracle_annoyance_cost_usd: float
    realized_net_welfare_usd: float
    model_ecpm_overcharge_usd: float


def compute_quality_ramp(rel_prob: float, cfg: AuctionConfig = AuctionConfig()) -> float:
    """Strictly positive quality ramp on eligible domain [tau_rel, 1.0]."""
    raw = (rel_prob - cfg.ramp_zero) / (cfg.ramp_full - cfg.ramp_zero)
    clipped = min(1.0, max(cfg.min_ramp, raw))
    return clipped * clipped


def compute_effective_weight(
    bid_type: str,
    rel_prob: float,
    base_ctr: float,
    cfg: AuctionConfig = AuctionConfig(),
) -> float:
    """Bid-independent effective impression weight w_i > 0 with CPC/CPM quality parity."""
    r_qual = compute_quality_ramp(rel_prob, cfg)
    rel_sq = rel_prob * rel_prob
    if bid_type == "CPC":
        return base_ctr * rel_sq * r_qual
    if bid_type == "CPM":
        return (rel_sq * r_qual) / 1000.0
    raise ValueError(f"Unsupported bid_type: {bid_type}")


def compute_annoyance_cost(
    p_ad: float,
    rel_prob: float,
    cfg: AuctionConfig = AuctionConfig(),
) -> float:
    """Coupled convex user-churn / annoyance cost applied symmetrically to CPC and CPM."""
    joint_q = p_ad * rel_prob
    linear = cfg.alpha_annoy * (1.0 - joint_q)
    shortfall = max(0.0, cfg.q_knee - joint_q)
    convex = cfg.beta_annoy * (shortfall * shortfall)
    return linear + convex


def run_single_slot_auction(
    candidates: Sequence[AuctionCandidate],
    p_ad: float,
    cfg: AuctionConfig = AuctionConfig(),
    latency_ms: float = 0.0,
    deadline_ms: float = float("inf"),
) -> AuctionOutcome:
    """Run single-slot quality-ramped DSIC mixed CPC/CPM auction with NO-AD reserve."""
    if latency_ms > deadline_ms:
        return AuctionOutcome(
            served=False,
            dropped_by_deadline=True,
            reason="dropped_by_deadline",
        )

    scored: list[Tuple[float, str, AuctionCandidate, float, float]] = []
    for cand in candidates:
        if not cand.constraints_ok:
            continue
        if cand.rel_prob < cfg.tau_rel:
            continue
        w_i = compute_effective_weight(cand.bid_type, cand.rel_prob, cand.base_ctr, cfg)
        c_annoy = compute_annoyance_cost(p_ad, cand.rel_prob, cfg)
        score = cand.bid_usd * w_i - c_annoy
        # Deterministic bid-independent tie break by ascending sku_id (negated via sort key below)
        scored.append((score, cand.sku_id, cand, w_i, c_annoy))

    if not scored:
        return AuctionOutcome(
            served=False,
            num_eligible=0,
            reason="no_eligible_candidates",
        )

    # Sort descending by score, then ascending by sku_id for deterministic tie-breaking
    scored.sort(key=lambda item: (-item[0], item[1]))
    win_score, _, winner, win_w, win_annoy = scored[0]

    if win_score < cfg.r_noad:
        return AuctionOutcome(
            served=False,
            winner_score=win_score,
            num_eligible=len(scored),
            reason="below_noad_reserve",
        )

    runner_score = cfg.r_noad
    if len(scored) > 1:
        runner_score = max(cfg.r_noad, scored[1][0])

    payment = (runner_score + win_annoy) / win_w
    # Numerical guard against tiny FP rounding exceeding bid
    payment = min(winner.bid_usd, max(0.0, payment))

    # Model-estimated expected revenue per 1,000 impressions
    if winner.bid_type == "CPC":
        model_ecpm = payment * (winner.base_ctr * (winner.rel_prob ** 2)) * 1000.0
    else:
        model_ecpm = payment

    return AuctionOutcome(
        served=True,
        winner_sku_id=winner.sku_id,
        winner_bid_type=winner.bid_type,
        winner_bid_usd=winner.bid_usd,
        payment_usd=payment,
        winner_score=win_score,
        runner_up_score=runner_score,
        winner_weight=win_w,
        winner_annoyance_cost=win_annoy,
        winner_rel_prob=winner.rel_prob,
        model_ecpm_usd=model_ecpm,
        dropped_by_deadline=False,
        num_eligible=len(scored),
        reason="served",
    )


def evaluate_oracle_outcome(
    outcome: AuctionOutcome,
    gold_ad_eligible: int,
    esci_label: EsciLabel | None,
    constraints_ok: bool,
    base_ctr: float,
    cfg: AuctionConfig = AuctionConfig(),
) -> OracleEvaluation:
    """Independent ESCI oracle evaluation (eliminates self-grading winner's curse)."""
    if not outcome.served:
        return OracleEvaluation(
            realized_ctr=0.0,
            realized_revenue_usd=0.0,
            realized_ecpm_usd=0.0,
            oracle_annoyance_cost_usd=0.0,
            realized_net_welfare_usd=0.0,
            model_ecpm_overcharge_usd=0.0,
        )

    g_esci = ESCI_ORACLE_GAINS.get(esci_label, 0.0) if esci_label is not None else 0.0
    valid_commercial = 1.0 if (gold_ad_eligible == 1 and constraints_ok) else 0.0
    realized_ctr = base_ctr * g_esci * valid_commercial

    if outcome.winner_bid_type == "CPC":
        realized_rev = outcome.payment_usd * realized_ctr
    else:
        realized_rev = outcome.payment_usd / 1000.0

    realized_ecpm = realized_rev * 1000.0
    oracle_annoy = compute_annoyance_cost(
        p_ad=float(gold_ad_eligible),
        rel_prob=g_esci * valid_commercial,
        cfg=cfg,
    )
    net_welfare = realized_rev - oracle_annoy
    overcharge = outcome.model_ecpm_usd - realized_ecpm

    return OracleEvaluation(
        realized_ctr=realized_ctr,
        realized_revenue_usd=realized_rev,
        realized_ecpm_usd=realized_ecpm,
        oracle_annoyance_cost_usd=oracle_annoy,
        realized_net_welfare_usd=net_welfare,
        model_ecpm_overcharge_usd=overcharge,
    )
