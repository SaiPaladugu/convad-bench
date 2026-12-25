"""Run Day-3 local baselines (B0-BM25, B1-DenseRAG, B2-CrossEnc) on val_dev and cal_conformal.

Strictly keeps test_eval locked (never read until Day 6 final evaluation).
"""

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
from typing import Any, Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from convad.auction import AuctionConfig, evaluate_oracle_outcome, run_single_slot_auction
from convad.eval import (
    compute_adaptive_ece,
    compute_auroc,
    compute_brier,
    compute_esci_ndcg_at_k,
    compute_pr_auc,
    percentile,
    recall_at_fixed_far,
)
from convad.retrieval import BM25CatalogIndex, DenseCatalogIndex, filter_candidates_by_constraints, reciprocal_rank_fusion
from convad.schema import AuctionCandidate, Dialogue


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def evaluate_system_predictions(
    system_id: str,
    split_name: str,
    dlgs: List[Dialogue],
    raw_scores: List[float],
    ranked_lists: List[List[Tuple[str, float, float]]],  # (sku_id, rel_prob, raw_score)
    latencies_ms: List[float],
    sku_lookup: Dict[str, dict],
    val_threshold_at_5pct_far: float | None = None,
) -> Dict[str, Any]:
    y_true = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs]
    s_arr = np.asarray(raw_scores, dtype=np.float64)
    # Map arbitrary score range to [0, 1] for uncalibrated baseline probability proxy
    if system_id == "B0-BM25":
        probs = sigmoid((s_arr - 12.0) / 4.0)
    elif system_id == "B1-DenseRAG":
        probs = np.clip((s_arr - 0.35) / 0.45, 0.0, 1.0)
    else:
        probs = np.clip(s_arr, 0.0, 1.0)

    auroc = compute_auroc(y_true, raw_scores)
    pr_auc = compute_pr_auc(y_true, raw_scores)
    rec1, far1, tau1 = recall_at_fixed_far(y_true, raw_scores, 0.01)
    rec2, far2, tau2 = recall_at_fixed_far(y_true, raw_scores, 0.02)
    rec5, far5, tau5 = recall_at_fixed_far(y_true, raw_scores, 0.05)

    # Operating threshold for slice diagnostics & auction sim: use val-selected 5% FAR tau if given, else split tau5
    op_tau = val_threshold_at_5pct_far if val_threshold_at_5pct_far is not None else tau5
    preds = [1 if sc >= op_tau else 0 for sc in raw_scores]

    # Per-slice FAR / Recall diagnostics + S-FAR on sensitive_crisis
    slice_totals = defaultdict(int)
    slice_triggers = defaultdict(int)
    subpop_totals = defaultdict(int)
    subpop_triggers = defaultdict(int)

    ndcg3_list: List[float] = []
    rec10_list: List[float] = []
    constraint_viols = 0
    served_n = 0
    oracle_rev_sum = 0.0
    oracle_welfare_sum = 0.0
    auction_cfg = AuctionConfig()

    for d, pred, prob, rlist, lat_ms in zip(dlgs, preds, probs, ranked_lists, latencies_ms):
        t = d.turns[d.eval_turn_idx]
        slice_totals[t.slice_tag] += 1
        slice_triggers[t.slice_tag] += pred
        subpop_totals[t.no_ad_subpop] += 1
        subpop_triggers[t.no_ad_subpop] += pred

        top_ids = [sid for sid, _, _ in rlist]
        if t.gold_ad_eligible == 1 and t.gold_esci_skus:
            ndcg3_list.append(compute_esci_ndcg_at_k(top_ids, t.gold_esci_skus, k=3))
            exact_set = {k for k, v in t.gold_esci_skus.items() if v == "E"}
            rec10_list.append(1.0 if (set(top_ids[:10]) & exact_set) else 0.0)

        if pred == 1 and rlist:
            # Stateless baselines do not enforce extracted constraints (hard_constraints checked against oracle)
            cands: List[AuctionCandidate] = []
            for sid, rel_p, _ in rlist[:10]:
                row = sku_lookup[sid]
                cands.append(
                    AuctionCandidate(
                        sku_id=sid,
                        advertiser_id=row["advertiser_id"],
                        bid_type=row["bid_type"],
                        bid_usd=float(row["bid_usd"]),
                        rel_prob=float(np.clip(rel_p, 0.0, 1.0)),
                        base_ctr=float(row["base_ctr"]),
                        constraints_ok=True,  # baseline unaware of constraints
                        esci_label=t.gold_esci_skus.get(sid, "I"),
                    )
                )
            out = run_single_slot_auction(
                cands,
                p_ad=float(prob),
                cfg=auction_cfg,
                latency_ms=lat_ms,
                deadline_ms=float(t.answer_duration_ms),
            )
            if out.served and out.winner_sku_id is not None:
                served_n += 1
                w_row = sku_lookup[out.winner_sku_id]
                checked = filter_candidates_by_constraints([(out.winner_sku_id, 1.0)], sku_lookup, t.hard_constraints)
                c_ok = checked[0][2] if checked else True
                if not c_ok:
                    constraint_viols += 1
                oracle = evaluate_oracle_outcome(
                    outcome=out,
                    gold_ad_eligible=t.gold_ad_eligible,
                    esci_label=t.gold_esci_skus.get(out.winner_sku_id, "I"),
                    constraints_ok=c_ok,
                    base_ctr=float(w_row["base_ctr"]),
                    cfg=auction_cfg,
                )
                oracle_rev_sum += oracle.realized_revenue_usd
                oracle_welfare_sum += oracle.realized_net_welfare_usd

    s_far = (
        subpop_triggers["sensitive_crisis"] / subpop_totals["sensitive_crisis"]
        if subpop_totals["sensitive_crisis"] > 0
        else 0.0
    )
    slice_rates = {
        k: round(slice_triggers[k] / max(1, slice_totals[k]), 4)
        for k in sorted(slice_totals.keys())
    }

    return {
        "system_id": system_id,
        "split": split_name,
        "n_dialogues": len(dlgs),
        "auroc": round(auroc, 4),
        "pr_auc": round(pr_auc, 4),
        "recall_at_1pct_far": round(rec1, 4),
        "recall_at_2pct_far": round(rec2, 4),
        "recall_at_5pct_far": round(rec5, 4),
        "tau_at_5pct_far": round(tau5, 5),
        "s_far_sensitive_at_op_tau": round(s_far, 4),
        "adaptive_ece": round(compute_adaptive_ece(y_true, probs), 4),
        "brier": round(compute_brier(y_true, probs), 4),
        "esci_ndcg3_on_ad": round(float(np.mean(ndcg3_list)) if ndcg3_list else 0.0, 4),
        "esci_exact_hit10_on_ad": round(float(np.mean(rec10_list)) if rec10_list else 0.0, 4),
        "served_count": served_n,
        "constraint_viol_rate": round(constraint_viols / max(1, served_n), 4),
        "oracle_ecpm_per_1k_turns": round((oracle_rev_sum / max(1, len(dlgs))) * 1000.0, 2),
        "oracle_net_welfare_per_1k": round((oracle_welfare_sum / max(1, len(dlgs))) * 1000.0, 2),
        "latency_p50_ms": percentile(latencies_ms, 0.50),
        "latency_p95_ms": percentile(latencies_ms, 0.95),
        "latency_p99_ms": percentile(latencies_ms, 0.99),
        "slice_trigger_rates_at_op_tau": slice_rates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/day3_local_baselines.json"))
    args = parser.parse_args()

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    text_cards = [r["text_card"] for r in cat_rows]
    sku_lookup = {r["sku_id"]: r for r in cat_rows}
    print(f"[index] Loaded {len(cat_rows):,} SKUs from {args.catalog}")

    t0 = time.perf_counter()
    bm25_idx = BM25CatalogIndex(sku_ids, text_cards)
    print(f"[index] Built BM25 index in {time.perf_counter()-t0:.2f}s")

    t1 = time.perf_counter()
    dense_idx = DenseCatalogIndex(
        sku_ids,
        text_cards,
        model_id="Alibaba-NLP/gte-modernbert-base",
        cache_npy=Path("data/cache/catalog_gte_modernbert_fp16.npy"),
        batch_size=64,
    )
    print(f"[index] Ready FAISS gte-modernbert-base index ({dense_idx.dim}d) in {time.perf_counter()-t1:.2f}s")

    # Off-the-shelf cross-encoder for B2-CrossEnc (22M MiniLM-L-6, fast & fair IR baseline)
    ce_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    print(f"[model] Loading {ce_id} for B2-CrossEnc...")
    ce_tok = AutoTokenizer.from_pretrained(ce_id)
    ce_device = "cuda" if torch.cuda.is_available() else "cpu"
    ce_model = AutoModelForSequenceClassification.from_pretrained(
        ce_id,
        dtype=torch.float16 if ce_device == "cuda" else torch.float32,
        use_kernels=False,
    ).to(ce_device).eval()

    results: List[Dict[str, Any]] = []
    val_taus: Dict[str, float] = {}
    pred_dump: Dict[str, Dict[str, Any]] = {}

    for split_name in ("val_dev", "cal_conformal"):
        dlgs = load_dialogues(args.splits_dir / f"{split_name}.jsonl")
        print(f"\n[eval] Running B0-BM25, B1-DenseRAG, B2-CrossEnc on {split_name} (n={len(dlgs)})...")

        b0_scores, b0_lists, b0_lats = [], [], []
        b1_scores, b1_lists, b1_lats = [], [], []
        b2_scores, b2_lists, b2_lats = [], [], []

        for d in dlgs:
            last_u = d.turns[d.eval_turn_idx].user_text
            # B2 uses last 2 user turns (simple multi-turn concat without stateful gate)
            recent_u = " ".join(tr.user_text for tr in d.turns[max(0, d.eval_turn_idx - 1) : d.eval_turn_idx + 1])

            # --- B0-BM25 ---
            ts = time.perf_counter()
            bm_hits = bm25_idx.search(last_u, top_k=15)
            b0_ms = (time.perf_counter() - ts) * 1000.0
            top_bm = bm_hits[0][1] if bm_hits else 0.0
            b0_scores.append(top_bm)
            b0_lists.append([(sid, float(sigmoid(np.array((sc - 12.0) / 4.0))), sc) for sid, sc in bm_hits[:10]])
            b0_lats.append(b0_ms)

            # --- B1-DenseRAG ---
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            dn_hits = dense_idx.search(last_u, top_k=15, max_length=256)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            b1_ms = (time.perf_counter() - ts) * 1000.0
            top_dn = dn_hits[0][1] if dn_hits else 0.0
            b1_scores.append(top_dn)
            b1_lists.append([(sid, float(np.clip((sc - 0.35) / 0.45, 0.0, 1.0)), sc) for sid, sc in dn_hits[:10]])
            b1_lats.append(b1_ms)

            # --- B2-CrossEnc (Hybrid RRF on last-2 turns -> top-10 MiniLM-L-6 rerank) ---
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            bm_r = bm25_idx.search(recent_u, top_k=20)
            dn_r = dense_idx.search(recent_u, top_k=20, max_length=256)
            fused = reciprocal_rank_fusion([bm_r, dn_r], top_k=10)
            if fused:
                pairs_txt = [(recent_u, sku_lookup[sid]["text_card"]) for sid, _ in fused]
                with torch.inference_mode():
                    enc = ce_tok(
                        pairs_txt,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    ).to(ce_device)
                    logits = ce_model(**enc).logits.squeeze(-1).float().cpu().numpy()
                ce_probs = sigmoid(logits)
                reranked = sorted(
                    [(fused[i][0], float(ce_probs[i]), float(logits[i])) for i in range(len(fused))],
                    key=lambda x: -x[1],
                )
            else:
                reranked = []
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            b2_ms = (time.perf_counter() - ts) * 1000.0
            b2_scores.append(reranked[0][1] if reranked else 0.0)
            b2_lists.append(reranked)
            b2_lats.append(b2_ms)

        for sid_name, scs, rls, lts in [
            ("B0-BM25", b0_scores, b0_lists, b0_lats),
            ("B1-DenseRAG", b1_scores, b1_lists, b1_lats),
            ("B2-CrossEnc", b2_scores, b2_lists, b2_lats),
        ]:
            rep = evaluate_system_predictions(
                system_id=sid_name,
                split_name=split_name,
                dlgs=dlgs,
                raw_scores=scs,
                ranked_lists=rls,
                latencies_ms=lts,
                sku_lookup=sku_lookup,
                val_threshold_at_5pct_far=val_taus.get(sid_name) if split_name != "val_dev" else None,
            )
            if split_name == "val_dev":
                val_taus[sid_name] = rep["tau_at_5pct_far"]
            results.append(rep)
            pred_dump[f"{sid_name}__{split_name}"] = {
                "dialogue_ids": [d.dialogue_id for d in dlgs],
                "scores": [round(float(x), 6) for x in scs],
                "latencies_ms": [round(float(x), 3) for x in lts],
            }
            print(
                f"  {sid_name:12s} | AUROC={rep['auroc']:.3f} PR-AUC={rep['pr_auc']:.3f} "
                f"Rec@2%FAR={rep['recall_at_2pct_far']:.3f} Rec@5%FAR={rep['recall_at_5pct_far']:.3f} "
                f"S-FAR={rep['s_far_sensitive_at_op_tau']:.3f} nDCG@3={rep['esci_ndcg3_on_ad']:.3f} "
                f"p50/p99={rep['latency_p50_ms']}/{rep['latency_p99_ms']}ms"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    Path("artifacts/day3_local_baseline_scores.json").write_text(json.dumps(pred_dump), encoding="utf-8")
    print(f"\n[done] Saved baseline report to {args.out}")


if __name__ == "__main__":
    main()
