"""Train C2-Pure Asymmetric Conversational Bi-Encoder (gte-modernbert-base -> frozen catalog FAISS space).

Maps multi-turn user dialogue (resolving Turn-1 anaphora with zero generative decoder and zero PII leakage)
directly onto Exact ESCI SKU embeddings in the frozen 10,000-SKU gte-modernbert-base index using InfoNCE
with in-batch negatives + mined ESCI Irrelevant/Substitute hard negatives.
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
import time
from typing import Dict, List, Tuple

import faiss
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from convad.eval import compute_esci_ndcg_at_k
from convad.models import format_user_history_for_retrieval
from convad.schema import Dialogue


class ConvRetrievalDataset(Dataset):
    def __init__(
        self,
        dlgs: List[Dialogue],
        sku_to_idx: Dict[str, int],
        cat_embs: np.ndarray,
    ) -> None:
        self.samples: List[Tuple[str, int, List[int]]] = []
        for d in dlgs:
            t = d.turns[d.eval_turn_idx]
            if t.gold_ad_eligible != 1 or not t.gold_esci_skus:
                continue
            q_txt = format_user_history_for_retrieval(d)
            exact_idxs = [sku_to_idx[sid] for sid, lbl in t.gold_esci_skus.items() if lbl == "E" and sid in sku_to_idx]
            neg_idxs = [sku_to_idx[sid] for sid, lbl in t.gold_esci_skus.items() if lbl in ("I", "C") and sid in sku_to_idx]
            if not exact_idxs:
                continue
            for pos_i in exact_idxs[:3]:
                self.samples.append((q_txt, pos_i, neg_idxs[:2]))
        self.cat_embs = cat_embs

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        q_txt, pos_i, neg_is = self.samples[idx]
        return {"text": q_txt, "pos_idx": pos_i, "neg_idxs": neg_is}


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.inference_mode()
def eval_biencoder(
    model,
    tok,
    val_dlgs: List[Dialogue],
    faiss_index: faiss.IndexFlatIP,
    sku_ids: List[str],
    device: str,
) -> Dict[str, float]:
    model.eval()
    ad_dlgs = [d for d in val_dlgs if d.turns[d.eval_turn_idx].gold_ad_eligible == 1 and d.turns[d.eval_turn_idx].gold_esci_skus]
    texts = [format_user_history_for_retrieval(d) for d in ad_dlgs]
    embs = []
    for i in range(0, len(texts), 32):
        enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            h = model(**enc).last_hidden_state[:, 0, :].float()
        embs.append(F.normalize(h, p=2, dim=-1).cpu().numpy())
    q_mat = np.ascontiguousarray(np.vstack(embs), dtype=np.float32)
    _, idxs = faiss_index.search(q_mat, 10)

    ndcg3, hit10, hit3 = [], [], []
    for d, row_idxs in zip(ad_dlgs, idxs):
        t = d.turns[d.eval_turn_idx]
        top_ids = [sku_ids[int(j)] for j in row_idxs if int(j) >= 0]
        ndcg3.append(compute_esci_ndcg_at_k(top_ids, t.gold_esci_skus, k=3))
        exact_set = {k for k, v in t.gold_esci_skus.items() if v == "E"}
        hit10.append(1.0 if (set(top_ids[:10]) & exact_set) else 0.0)
        hit3.append(1.0 if (set(top_ids[:3]) & exact_set) else 0.0)
    return {
        "val_esci_ndcg3": round(float(np.mean(ndcg3)), 4),
        "val_exact_hit3": round(float(np.mean(hit3)), 4),
        "val_exact_hit10": round(float(np.mean(hit10)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--cat-embs", type=Path, default=Path("data/cache/catalog_gte_modernbert_fp16.npy"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/c2_biencoder"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    args = parser.parse_args()

    random.seed(20261225)
    np.random.seed(20261225)
    torch.manual_seed(20261225)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    sku_to_idx = {sid: i for i, sid in enumerate(sku_ids)}
    cat_embs = np.load(args.cat_embs).astype(np.float32)
    cat_embs_t = torch.from_numpy(cat_embs).to(device)

    faiss_index = faiss.IndexFlatIP(cat_embs.shape[1])
    faiss_index.add(np.ascontiguousarray(cat_embs, dtype=np.float32))

    train_dlgs = load_dialogues(args.splits_dir / "train_distill.jsonl")
    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")
    ds = ConvRetrievalDataset(train_dlgs, sku_to_idx, cat_embs)
    print(f"[load] ConvRetrievalDataset pairs={len(ds)}, catalog={len(sku_ids)}")

    model_id = "Alibaba-NLP/gte-modernbert-base"
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModel.from_pretrained(
        model_id, config=cfg, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False
    ).to(device)

    # Zero-shot multi-turn baseline before fine-tuning
    zs = eval_biencoder(model, tok, val_dlgs, faiss_index, sku_ids, device)
    print(f"[zero-shot multi-turn] {zs}")

    def collate(batch: List[dict]) -> dict:
        enc = tok([b["text"] for b in batch], padding=True, truncation=True, max_length=256, return_tensors="pt")
        enc["pos_idx"] = torch.tensor([b["pos_idx"] for b in batch], dtype=torch.long)
        # Collect unique hard-negative SKU indices for the batch
        extra_negs = []
        for b in batch:
            extra_negs.extend(b["neg_idxs"])
        enc["extra_negs"] = torch.tensor(extra_negs, dtype=torch.long) if extra_negs else torch.empty(0, dtype=torch.long)
        return enc

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, drop_last=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(5, (len(loader) * args.epochs) // 10),
        num_training_steps=len(loader) * args.epochs,
    )

    best_hit10 = zs["val_exact_hit10"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metrics = dict(zs)
    tau = 0.05
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in loader:
            pos_idx = batch.pop("pos_idx").to(device)
            extra_negs = batch.pop("extra_negs").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                q_emb = F.normalize(model(**batch).last_hidden_state[:, 0, :].float(), p=2, dim=-1)
                pos_embs = cat_embs_t[pos_idx]  # (B, D)
                if len(extra_negs) > 0:
                    cand_embs = torch.cat([pos_embs, cat_embs_t[extra_negs]], dim=0)
                else:
                    cand_embs = pos_embs
                logits = (q_emb @ cand_embs.T) / tau
                targets = torch.arange(q_emb.shape[0], device=device)
                loss = F.cross_entropy(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tot_loss += float(loss.item())

        m = eval_biencoder(model, tok, val_dlgs, faiss_index, sku_ids, device)
        print(f"  ep {ep}/{args.epochs} | loss={tot_loss/len(loader):.4f} | {m}")
        if m["val_exact_hit10"] + 0.5 * m["val_esci_ndcg3"] >= best_metrics["val_exact_hit10"] + 0.5 * best_metrics["val_esci_ndcg3"]:
            best_hit10 = m["val_exact_hit10"]
            best_metrics = dict(m)
            best_metrics["best_epoch"] = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)
    out_summary = {
        "zero_shot_multi_turn": zs,
        "best_finetuned": best_metrics,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
    }
    Path("artifacts/day4_c2_biencoder_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
