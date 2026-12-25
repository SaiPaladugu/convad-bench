"""Symmetric quality-ramped DSIC mixed CPC/CPM auction module."""

from .dsic_mixed import (
    AuctionConfig,
    OracleEvaluation,
    compute_annoyance_cost,
    compute_effective_weight,
    compute_quality_ramp,
    evaluate_oracle_outcome,
    run_single_slot_auction,
)

__all__ = [
    "AuctionConfig",
    "OracleEvaluation",
    "compute_annoyance_cost",
    "compute_effective_weight",
    "compute_quality_ramp",
    "evaluate_oracle_outcome",
    "run_single_slot_auction",
]
