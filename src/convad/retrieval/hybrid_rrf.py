"""Reciprocal Rank Fusion (RRF) and deterministic hard-constraint filtering."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from convad.schema import HardConstraints


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float]]],
    k_rrf: int = 60,
    top_k: int = 20,
) -> List[Tuple[str, float]]:
    fused: Dict[str, float] = {}
    for rlist in ranked_lists:
        for rank, (sku_id, _) in enumerate(rlist, start=1):
            fused[sku_id] = fused.get(sku_id, 0.0) + 1.0 / (k_rrf + rank)
    ordered = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
    return ordered[:top_k]


def check_sku_constraints(sku_row: dict, constraints: HardConstraints) -> bool:
    if constraints.max_price_usd is not None:
        if float(sku_row["price_usd"]) > float(constraints.max_price_usd):
            return False
    if constraints.exclude_brands:
        brand_low = str(sku_row.get("brand", "")).strip().lower()
        title_low = str(sku_row.get("title", "")).strip().lower()
        for ex in constraints.exclude_brands:
            ex_l = ex.strip().lower()
            if ex_l and (ex_l in brand_low or ex_l in title_low):
                return False
    if constraints.block_policy_tags:
        if sku_row.get("policy_tag", "ok") in constraints.block_policy_tags:
            return False
    return True


def filter_candidates_by_constraints(
    ranked_skus: Sequence[Tuple[str, float]],
    sku_lookup: Dict[str, dict],
    constraints: HardConstraints,
) -> List[Tuple[str, float, bool]]:
    """Annotate each ranked SKU with deterministic constraints_ok flag."""
    out: List[Tuple[str, float, bool]] = []
    for sku_id, score in ranked_skus:
        row = sku_lookup.get(sku_id)
        if row is None:
            continue
        ok = check_sku_constraints(row, constraints)
        out.append((sku_id, score, ok))
    return out
