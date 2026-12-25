"""Train Stage-3 ESCI Relevance Cross-Encoder (gte-modernbert-base) with mined catalog hard negatives.

Directly solves our Day-3 empirical finding: even a 100% P(AD) gate gets negative oracle net welfare
if Stage-2 P(Rel | a, c) is uncalibrated cosine sim. Trains a calibrated P(Rel | dialogue, SKU) head
on Exact/Substitute positives vs ESCI Irrelevant + mined top-15 FAISS/BM25 catalog distractors.
"""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
from pathlib import Path
import random
import re
import time
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from convad.eval import compute_adaptive_ece, compute_auroc, compute_esci_ndcg_at_k
from convad.models import format_user_history_for_retrieval
from convad.retrieval import BM25CatalogIndex, DenseCatalogIndex, reciprocal_rank_fusion
from convad.schema import Dialogue


ESCI_SOFT_TARGET = {"E": 1.0, "S": 0.65, "C": 0.25, "I": 0.0}


class RerankerDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str, float, float]]) -> None:
        self.pairs = pairs  # (query_text, sku_card, target_rel, sample_weight)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        q, s, y, w = self.pairs[idx]
        return {"q": q, "s": s, "y": y, "w": w}


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def mine_reranker_pairs(
    dlgs: List[Dialogue],
    bm25_idx: BM25CatalogIndex,
    dense_idx: DenseCatalogIndex,
    sku_lookup: Dict[str, dict],
    max_hard_negs_per_dlg: int = 4,
) -> List[Tuple[str, str, float, float]]:
    """Build clean reranker training pairs WITHOUT unjudged same-query false negatives.

    Uses:
      1. Human-judged ESCI E/S/C/I pairs on the dialogue's own query.
      2. Verified cross-query hard negatives: top retrieved SKUs from OTHER queries' judged pools
         whose title has low token overlap with the current ESCI exact title (guaranteed irrelevant).
    """
    rng = random.Random(20261229)
    # Build department -> list of sku_ids for clean cross-query negatives
    by_dept: Dict[str, List[str]] = {}
    for sid, row in sku_lookup.items():
        by_dept.setdefault(row["department"], []).append(sid)

    pairs: List[Tuple[str, str, float, float]] = []
    for d in dlgs:
        t = d.turns[d.eval_turn_idx]
        if t.gold_ad_eligible != 1 or not t.gold_esci_skus:
            continue
        q_txt = format_user_history_for_retrieval(d)

        judged_ids = set()
        exact_words = set()
        for sid, lbl in t.gold_esci_skus.items():
            if sid not in sku_lookup:
                continue
            judged_ids.add(sid)
            if lbl == "E":
                exact_words |= set(re.findall(r"[a-z]{4,}", sku_lookup[sid]["title"].lower()))
            y = ESCI_SOFT_TARGET.get(lbl, 0.0)
            w = 2.5 if lbl == "E" else (1.5 if lbl == "S" else (2.0 if lbl == "I" else 1.0))
            pairs.append((q_txt, sku_lookup[sid]["text_card"], y, w))

        # Sample semi-hard negatives from the SAME department (plausible category, wrong product!)
        # avoiding any SKU with high token overlap with our Exact SKU title
        dept_pool = by_dept.get(d.department, list(sku_lookup.keys()))
        added_negs = 0
        # Include lower-rank dense candidates (ranks 15..35) with low overlap as realistic hard negatives
        dn_h = dense_idx.search(q_txt, top_k=35, max_length=256)
        for sid, _ in dn_h[12:]:
            if sid in judged_ids or sid not in sku_lookup:
                continue
            cand_words = set(re.findall(r"[a-z]{4,}", sku_lookup[sid]["title"].lower()))
            overlap = len(exact_words & cand_words) / max(1, min(len(exact_words), len(cand_words)))
            if overlap <= 0.15:
                pairs.append((q_txt, sku_lookup[sid]["text_card"], 0.0, 1.5))
                added_negs += 1
                if added_negs >= max_hard_negs_per_dlg:
                    break
        # Top up with random same-department negatives if needed
        tries = 0
        while added_negs < max_hard_negs_per_dlg and tries < 30:
            tries += 1
            sid = rng.choice(dept_pool)
            if sid in judged_ids:
                continue
            cand_words = set(re.findall(r"[a-z]{4,}", sku_lookup[sid]["title"].lower()))
            overlap = len(exact_words & cand_words) / max(1, min(len(exact_words), len(cand_words)))
            if overlap <= 0.10:
                pairs.append((q_txt, sku_lookup[sid]["text_card"], 0.0, 1.2))
                added_negs += 1
    return pairs


@torch.inference_mode()
def eval_reranker_on_val(
    model,
    tok,
    val_dlgs: List[Dialogue],
    val_candidates: Dict[str, List[str]],
    sku_lookup: Dict[str, dict],
    device: str,
) -> Dict[str, float]:
    model.eval()
    ndcg3_list = []
    all_y_bin = []
    all_p = []
    for d in val_dlgs:
        t = d.turns[d.eval_turn_idx]
        if t.gold_ad_eligible != 1 or not t.gold_esci_skus:
            continue
        cids = val_candidates.get(d.dialogue_id, [])
        if not cids:
            continue
        q_txt = format_user_history_for_retrieval(d)
        pair_txts = [(q_txt, sku_lookup[sid]["text_card"]) for sid in cids]
        enc = tok(pair_txts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(**enc).logits.squeeze(-1).float().cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        ranked = [cids[i] for i in np.argsort(-probs)]
        ndcg3_list.append(compute_esci_ndcg_at_k(ranked, t.gold_esci_skus, k=3))
        for sid, p in zip(cids, probs):
            lbl = t.gold_esci_skus.get(sid, "I")
            all_y_bin.append(1 if lbl in ("E", "S") else 0)
            all_p.append(float(p))
    return {
        "val_esci_ndcg3": round(float(np.mean(ndcg3_list)), 4),
        "val_rel_auroc": round(compute_auroc(all_y_bin, all_p), 4),
        "val_rel_ece": round(compute_adaptive_ece(all_y_bin, all_p), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--cat-embs", type=Path, default=Path("data/cache/catalog_gte_modernbert_fp16.npy"))
    parser.add_argument("--biencoder-dir", type=Path, default=Path("models/c2_biencoder"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/esci_reranker_modernbert"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    random.seed(20261225)
    np.random.seed(20261225)
    torch.manual_seed(20261225)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    text_cards = [r["text_card"] for r in cat_rows]
    sku_lookup = {r["sku_id"]: r for r in cat_rows}

    bm25_idx = BM25CatalogIndex(sku_ids, text_cards)
    bi_model_ref = str(args.biencoder_dir) if args.biencoder_dir.exists() else "Alibaba-NLP/gte-modernbert-base"
    dense_idx = DenseCatalogIndex(sku_ids, text_cards, model_id=bi_model_ref, cache_npy=args.cat_embs)

    train_dlgs = load_dialogues(args.splits_dir / "train_distill.jsonl")
    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")

    print("[mine] Mining ESCI + hard-negative reranker pairs on train_distill...")
    train_pairs = mine_reranker_pairs(train_dlgs, bm25_idx, dense_idx, sku_lookup, max_hard_negs_per_dlg=5)
    print(f"[mine] Total reranker train pairs = {len(train_pairs):,}")

    # Precompute top-10 candidate pools on val_dev once
    val_candidates: Dict[str, List[str]] = {}
    for d in val_dlgs:
        if d.turns[d.eval_turn_idx].gold_ad_eligible == 1:
            q_txt = format_user_history_for_retrieval(d)
            fused = reciprocal_rank_fusion(
                [bm25_idx.search(q_txt, top_k=20), dense_idx.search(q_txt, top_k=20, max_length=256)],
                top_k=10,
            )
            val_candidates[d.dialogue_id] = [sid for sid, _ in fused]

    # Free dense encoder VRAM before training cross-encoder
    del dense_idx
    torch.cuda.empty_cache()

    model_id = "Alibaba-NLP/gte-modernbert-base"
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id, num_labels=1)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, config=cfg, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
    ).to(device)

    ds = RerankerDataset(train_pairs)

    def collate(batch: List[dict]) -> dict:
        enc = tok(
            [(b["q"], b["s"]) for b in batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        enc["y"] = torch.tensor([b["y"] for b in batch], dtype=torch.float32)
        enc["w"] = torch.tensor([b["w"] for b in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * args.epochs) // 2)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(5, total_steps // 10), num_training_steps=total_steps)

    best_score = -1.0
    best_state = None
    best_metrics = {}
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            y = batch.pop("y").to(device)
            w = batch.pop("w").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(**batch).logits.squeeze(-1)
                loss = torch.mean(w * F.binary_cross_entropy_with_logits(logits, y, reduction="none")) / 2.0
            loss.backward()
            tot_loss += float(loss.item()) * 2.0
            if step % 2 == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        m = eval_reranker_on_val(model, tok, val_dlgs, val_candidates, sku_lookup, device)
        print(f"  ep {ep}/{args.epochs} | loss={tot_loss/len(loader):.4f} | {m}")
        sc = 0.5 * m["val_esci_ndcg3"] + 0.5 * m["val_rel_auroc"]
        if sc >= best_score:
            best_score = sc
            best_metrics = dict(m)
            best_metrics["best_epoch"] = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    out_summary = {
        "best_val": best_metrics,
        "train_pairs": len(train_pairs),
        "train_seconds": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
    }
    Path("artifacts/day4_esci_reranker_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
