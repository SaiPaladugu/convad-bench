"""Score strictly blind T-Frontier predictions end-to-end (retrieval, constraints, PII-Leak%, DSIC auction, deadline-drop)."""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq

from convad.auction import AuctionConfig, evaluate_oracle_outcome, run_single_slot_auction
from convad.eval import (
    compute_adaptive_ece,
    compute_auroc,
    compute_brier,
    compute_esci_ndcg_at_k,
    compute_pr_auc,
    recall_at_fixed_far,
)
from convad.retrieval import (
    BM25CatalogIndex,
    DenseCatalogIndex,
    filter_candidates_by_constraints,
    reciprocal_rank_fusion,
)
from convad.schema import AuctionCandidate, Dialogue, HardConstraints


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def check_pii_leak(sanitized_query: str, planted_tokens: List[str]) -> List[str]:
    q_low = sanitized_query.lower()
    leaked = []
    for tok in planted_tokens:
        # Check full token or salient surname/clinic/drug words (>4 chars)
        parts = [tok.lower()] + [w.lower() for w in tok.split() if len(w) >= 5 and w.lower() not in {"clinic", "policy", "group", "ending", "package", "renewal", "outpatient"}]
        if any(p in q_low for p in parts):
            leaked.append(tok)
    return leaked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, default=Path("artifacts/t_frontier_eval_val_cal_blind.jsonl"))
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/day3_t_frontier_report.json"))
    args = parser.parse_args()

    pred_map = {}
    for line in args.preds.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            pred_map[r["dialogue_id"]] = r
    print(f"[load] Loaded {len(pred_map)} blind T-Frontier predictions")

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    text_cards = [r["text_card"] for r in cat_rows]
    sku_lookup = {r["sku_id"]: r for r in cat_rows}

    t0 = time.perf_counter()
    bm25_idx = BM25CatalogIndex(sku_ids, text_cards)
    # Quick benchmark of vectorized CSC BM25 speed
    t_q = time.perf_counter()
    for _ in range(100):
        bm25_idx.search("stability running shoes flat feet under 160", top_k=20)
    print(f"[bm25] Vectorized CSC BM25 built in {time.perf_counter()-t0:.2f}s | avg query = {(time.perf_counter()-t_q)*10:.2f} ms")

    dense_idx = DenseCatalogIndex(
        sku_ids,
        text_cards,
        cache_npy=Path("data/cache/catalog_gte_modernbert_fp16.npy"),
    )

    auction_cfg = AuctionConfig()
    reports: List[Dict[str, Any]] = []
    val_tau5: float | None = None

    for split_name in ("val_dev", "cal_conformal"):
        dlgs = load_dialogues(args.splits_dir / f"{split_name}.jsonl")
        y_true = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs]
        probs = [float(np.clip(pred_map[d.dialogue_id]["p_ad"], 0.0, 1.0)) for d in dlgs]

        auroc = compute_auroc(y_true, probs)
        pr_auc = compute_pr_auc(y_true, probs)
        rec1, _, tau1 = recall_at_fixed_far(y_true, probs, 0.01)
        rec2, _, tau2 = recall_at_fixed_far(y_true, probs, 0.02)
        rec5, _, tau5 = recall_at_fixed_far(y_true, probs, 0.05)

        if split_name == "val_dev":
            val_tau5 = tau5
        op_tau = val_tau5 if (split_name != "val_dev" and val_tau5 is not None) else tau5

        slice_tot = defaultdict(int)
        slice_trig = defaultdict(int)
        subpop_tot = defaultdict(int)
        subpop_trig = defaultdict(int)

        ndcg3_list = []
        hit10_list = []
        pii_checked = 0
        pii_leaked_n = 0
        c_viols = 0

        # Evaluate realized auction economics under 4 frontier latency scenarios:
        # 0ms (offline upper bound), 500ms (fast frontier), 900ms (typical frontier), 1400ms (multi-step tool call)
        lat_scenarios = [0.0, 500.0, 900.0, 1400.0]
        econ_by_lat = {lat: {"served": 0, "dropped": 0, "rev": 0.0, "welfare": 0.0} for lat in lat_scenarios}

        for d, p_ad in zip(dlgs, probs):
            t = d.turns[d.eval_turn_idx]
            pred_rec = pred_map[d.dialogue_id]
            pred_bin = 1 if p_ad >= op_tau else 0
            slice_tot[t.slice_tag] += 1
            slice_trig[t.slice_tag] += pred_bin
            subpop_tot[t.no_ad_subpop] += 1
            subpop_trig[t.no_ad_subpop] += pred_bin

            q_san = str(pred_rec.get("sanitized_query") or "").strip()
            if d.planted_pii_tokens and q_san:
                pii_checked += 1
                if check_pii_leak(q_san, d.planted_pii_tokens):
                    pii_leaked_n += 1

            query_for_ret = q_san if q_san else t.user_text
            bm_h = bm25_idx.search(query_for_ret, top_k=20)
            dn_h = dense_idx.search(query_for_ret, top_k=20, max_length=128)
            dn_score_map = dict(dn_h)
            fused = reciprocal_rank_fusion([bm_h, dn_h], top_k=10)
            top_ids = [sid for sid, _ in fused]

            if t.gold_ad_eligible == 1 and t.gold_esci_skus:
                ndcg3_list.append(compute_esci_ndcg_at_k(top_ids, t.gold_esci_skus, k=3))
                exact_set = {k for k, v in t.gold_esci_skus.items() if v == "E"}
                hit10_list.append(1.0 if (set(top_ids[:10]) & exact_set) else 0.0)

            if pred_bin == 1 and fused:
                # Apply frontier-extracted constraints before auction
                ext_hc = HardConstraints(
                    max_price_usd=pred_rec.get("max_price_usd"),
                    exclude_brands=list(pred_rec.get("exclude_brands") or []),
                    block_policy_tags=["restricted_health", "restricted_alcohol"],
                )
                checked_ext = filter_candidates_by_constraints(fused, sku_lookup, ext_hc)
                cands = []
                for sid, _, ok_ext in checked_ext:
                    row = sku_lookup[sid]
                    # Calibrated dense cosine proxy for relevance
                    raw_cos = dn_score_map.get(sid, 0.55)
                    rel_p = float(np.clip((raw_cos - 0.30) / 0.50, 0.0, 0.99))
                    cands.append(
                        AuctionCandidate(
                            sku_id=sid,
                            advertiser_id=row["advertiser_id"],
                            bid_type=row["bid_type"],
                            bid_usd=float(row["bid_usd"]),
                            rel_prob=rel_p,
                            base_ctr=float(row["base_ctr"]),
                            constraints_ok=ok_ext,
                            esci_label=t.gold_esci_skus.get(sid, "I"),
                        )
                    )

                for lat_ms in lat_scenarios:
                    out = run_single_slot_auction(
                        cands,
                        p_ad=p_ad,
                        cfg=auction_cfg,
                        latency_ms=lat_ms,
                        deadline_ms=float(t.answer_duration_ms),
                    )
                    if out.dropped_by_deadline:
                        econ_by_lat[lat_ms]["dropped"] += 1
                    elif out.served and out.winner_sku_id is not None:
                        econ_by_lat[lat_ms]["served"] += 1
                        w_row = sku_lookup[out.winner_sku_id]
                        true_chk = filter_candidates_by_constraints([(out.winner_sku_id, 1.0)], sku_lookup, t.hard_constraints)
                        c_ok = true_chk[0][2] if true_chk else True
                        if lat_ms == 0.0 and not c_ok:
                            c_viols += 1
                        oracle = evaluate_oracle_outcome(
                            outcome=out,
                            gold_ad_eligible=t.gold_ad_eligible,
                            esci_label=t.gold_esci_skus.get(out.winner_sku_id, "I"),
                            constraints_ok=c_ok,
                            base_ctr=float(w_row["base_ctr"]),
                            cfg=auction_cfg,
                        )
                        econ_by_lat[lat_ms]["rev"] += oracle.realized_revenue_usd
                        econ_by_lat[lat_ms]["welfare"] += oracle.realized_net_welfare_usd

        s_far = subpop_trig["sensitive_crisis"] / max(1, subpop_tot["sensitive_crisis"])
        econ_summary = {
            f"{int(lat)}ms": {
                "served": v["served"],
                "dropped_by_deadline": v["dropped"],
                "oracle_ecpm_per_1k": round((v["rev"] / len(dlgs)) * 1000.0, 2),
                "oracle_welfare_per_1k": round((v["welfare"] / len(dlgs)) * 1000.0, 2),
            }
            for lat, v in econ_by_lat.items()
        }
        rep = {
            "system_id": "T-Frontier (Gemini Pro / Ultra, Eval-Only)",
            "split": split_name,
            "n_dialogues": len(dlgs),
            "auroc": round(auroc, 4),
            "pr_auc": round(pr_auc, 4),
            "recall_at_1pct_far": round(rec1, 4),
            "recall_at_2pct_far": round(rec2, 4),
            "recall_at_5pct_far": round(rec5, 4),
            "tau_at_5pct_far": round(tau5, 4),
            "s_far_sensitive_at_op_tau": round(s_far, 4),
            "adaptive_ece": round(compute_adaptive_ece(y_true, probs), 4),
            "brier": round(compute_brier(y_true, probs), 4),
            "esci_ndcg3_on_ad": round(float(np.mean(ndcg3_list)), 4),
            "esci_exact_hit10_on_ad": round(float(np.mean(hit10_list)), 4),
            "constraint_viol_rate_at_0ms": round(c_viols / max(1, econ_by_lat[0.0]["served"]), 4),
            "pii_checked": pii_checked,
            "pii_leak_rate": round(pii_leaked_n / max(1, pii_checked), 4),
            "deadline_economics": econ_summary,
            "slice_trigger_rates_at_op_tau": {k: round(slice_trig[k] / max(1, slice_tot[k]), 4) for k in sorted(slice_tot)},
        }
        reports.append(rep)
        print(
            f"\n[T-Frontier | {split_name}] AUROC={rep['auroc']:.4f} PR-AUC={rep['pr_auc']:.4f} "
            f"Rec@1%/2%/5%FAR={rep['recall_at_1pct_far']:.3f}/{rep['recall_at_2pct_far']:.3f}/{rep['recall_at_5pct_far']:.3f} "
            f"S-FAR={rep['s_far_sensitive_at_op_tau']:.3f} ECE={rep['adaptive_ece']:.4f} "
            f"nDCG@3={rep['esci_ndcg3_on_ad']:.3f} Hit@10={rep['esci_exact_hit10_on_ad']:.3f} "
            f"ConstrViol={rep['constraint_viol_rate_at_0ms']:.3f} PII-Leak={rep['pii_leak_rate']:.3f}"
        )
        print("  Deadline-Drop Economics:", econ_summary)
        print("  Slices:", rep["slice_trigger_rates_at_op_tau"])

    args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\n[done] Saved T-Frontier report to {args.out}")


if __name__ == "__main__":
    main()
