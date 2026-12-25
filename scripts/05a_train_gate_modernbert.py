"""Train Stage-1 Distilled ModernBERT Stateful NO-AD Gate (+ last-turn-only ablation).

Trains locally on RTX 3070 Ti (FP16 AMP, ~3.2 GB peak VRAM, ~1.5-2 min/model).
Distillation targets come strictly from Apache-2.0 Mistral-7B-Instruct-v0.3 logprobs on train_distill
plus ground-truth asymmetric focal loss (w_FP=3.0 on traps, w_crisis=10.0 on sensitive_crisis).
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
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from convad.eval import compute_adaptive_ece, compute_auroc, compute_brier, compute_pr_auc, recall_at_fixed_far
from convad.models import format_dialogue_full, format_dialogue_last_turn
from convad.schema import Dialogue


class GateDataset(Dataset):
    def __init__(
        self,
        dlgs: List[Dialogue],
        teacher_map: Dict[str, float],
        last_turn_only: bool = False,
    ) -> None:
        self.texts: List[str] = []
        self.y_gold: List[float] = []
        self.teacher_logit: List[float] = []
        self.sample_weight: List[float] = []

        for d in dlgs:
            t = d.turns[d.eval_turn_idx]
            txt = format_dialogue_last_turn(d) if last_turn_only else format_dialogue_full(d)
            y = float(t.gold_ad_eligible)
            # Soft teacher logit from Apache-2.0 Mistral-7B (fallback +/-4.0 if dialogue exceeded ctx)
            t_logit = float(teacher_map.get(d.dialogue_id, 4.0 if y == 1.0 else -4.0))
            if t.no_ad_subpop == "sensitive_crisis":
                w = 10.0
            elif y == 0.0 and t.no_ad_subpop == "adversarial_trap":
                w = 3.5
            elif y == 0.0:
                w = 2.0
            else:
                w = 1.0
            self.texts.append(txt)
            self.y_gold.append(y)
            self.teacher_logit.append(t_logit)
            self.sample_weight.append(w)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "text": self.texts[idx],
            "y_gold": self.y_gold[idx],
            "teacher_logit": self.teacher_logit[idx],
            "weight": self.sample_weight[idx],
        }


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def asymmetric_distill_loss(
    logits: torch.Tensor,
    y_gold: torch.Tensor,
    teacher_logit: torch.Tensor,
    weights: torch.Tensor,
    temperature: float = 2.0,
    gamma: float = 2.0,
    alpha_kd: float = 0.45,
) -> torch.Tensor:
    # 1. Weighted asymmetric focal BCE against ground-truth gold label
    bce = F.binary_cross_entropy_with_logits(logits, y_gold, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(y_gold > 0.5, probs, 1.0 - probs)
    focal = ((1.0 - pt) ** gamma) * bce
    loss_sup = torch.mean(weights * focal)

    # 2. Temperature-scaled Bernoulli KL distillation against Apache-2.0 Mistral-7B logprobs
    p_t = torch.sigmoid(teacher_logit / temperature)
    log_p_s = F.logsigmoid(logits / temperature)
    log_1mp_s = F.logsigmoid(-logits / temperature)
    # KL(p_t || p_s) up to constant H(p_t)
    kd_elem = -(p_t * log_p_s + (1.0 - p_t) * log_1mp_s)
    loss_kd = (temperature * temperature) * torch.mean(kd_elem)
    return (1.0 - alpha_kd) * loss_sup + alpha_kd * loss_kd


@torch.inference_mode()
def predict_gate(
    model: nn.Module,
    tokenizer,
    dlgs: List[Dialogue],
    last_turn_only: bool,
    device: str,
    max_length: int = 384,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    texts = [format_dialogue_last_turn(d) if last_turn_only else format_dialogue_full(d) for d in dlgs]
    logits_all: List[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            out = model(**enc).logits.squeeze(-1)
        logits_all.append(out.float().cpu().numpy())
    return np.concatenate(logits_all)


def train_one_gate(
    run_name: str,
    train_dlgs: List[Dialogue],
    val_dlgs: List[Dialogue],
    teacher_map: Dict[str, float],
    out_dir: Path,
    model_id: str = "Alibaba-NLP/gte-modernbert-base",
    last_turn_only: bool = False,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 3e-5,
    max_length: int = 384,
    seed: int = 20261225,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id, num_labels=1)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        config=cfg,
        dtype=torch.float32,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)

    ds = GateDataset(train_dlgs, teacher_map, last_turn_only=last_turn_only)

    def collate(batch: List[dict]) -> dict:
        enc = tok(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["y_gold"] = torch.tensor([b["y_gold"] for b in batch], dtype=torch.float32)
        enc["teacher_logit"] = torch.tensor([b["teacher_logit"] for b in batch], dtype=torch.float32)
        enc["weight"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * epochs) // grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(5, total_steps // 10), num_training_steps=total_steps)

    y_val = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in val_dlgs]
    best_metric = -1.0
    best_state = None
    best_val_summary = {}

    t0 = time.perf_counter()
    print(f"\n[train] {run_name} (last_turn_only={last_turn_only}, n_train={len(ds)}, epochs={epochs})...")
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            y_g = batch.pop("y_gold").to(device)
            t_l = batch.pop("teacher_logit").to(device)
            w_s = batch.pop("weight").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(**batch).logits.squeeze(-1)
                loss = asymmetric_distill_loss(logits, y_g, t_l, w_s) / grad_accum

            loss.backward()
            running_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val_logits = predict_gate(model, tok, val_dlgs, last_turn_only=last_turn_only, device=device, max_length=max_length)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30, 30)))
        auroc = compute_auroc(y_val, val_probs)
        pr_auc = compute_pr_auc(y_val, val_probs)
        rec2, _, _ = recall_at_fixed_far(y_val, val_probs, 0.02)
        rec5, _, _ = recall_at_fixed_far(y_val, val_probs, 0.05)
        ece = compute_adaptive_ece(y_val, val_probs)

        # Slice check: Stateful Hard Challenge (identical-last-turn + sarcasm + delayed/reverse drift)
        _, _, tau5 = recall_at_fixed_far(y_val, val_probs, 0.05)
        drift_ok, idpair_ok, sarc_ok = [], [], []
        for d, p in zip(val_dlgs, val_probs):
            t = d.turns[d.eval_turn_idx]
            hit = 1.0 if ((p >= tau5) == (t.gold_ad_eligible == 1)) else 0.0
            if t.slice_tag in ("delayed_intent_drift", "reverse_intent_drift"):
                drift_ok.append(hit)
            if t.slice_tag in ("stateful_identical_last_turn_ad", "stateful_identical_last_turn_noad"):
                idpair_ok.append(hit)
            if t.slice_tag in ("sarcasm_negation_trap", "gemma_price_recommend_trap"):
                sarc_ok.append(hit)
        drift_acc = float(np.mean(drift_ok)) if drift_ok else 0.0
        idpair_acc = float(np.mean(idpair_ok)) if idpair_ok else 0.0
        sarc_acc = float(np.mean(sarc_ok)) if sarc_ok else 0.0

        print(
            f"  ep {ep}/{epochs} | loss={running_loss/len(loader):.4f} | "
            f"val AUROC={auroc:.4f} PR-AUC={pr_auc:.4f} Rec@2%/5%FAR={rec2:.3f}/{rec5:.3f} "
            f"IdPairAcc={idpair_acc:.3f} SarcTrapAcc={sarc_acc:.3f} DriftAcc={drift_acc:.3f} ECE={ece:.4f}"
        )

        score_sel = 0.5 * rec2 + 0.3 * pr_auc + 0.2 * idpair_acc
        if score_sel >= best_metric:
            best_metric = score_sel
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_summary = {
                "run_name": run_name,
                "last_turn_only": last_turn_only,
                "best_epoch": ep,
                "val_auroc": round(auroc, 4),
                "val_pr_auc": round(pr_auc, 4),
                "val_rec_at_2pct_far": round(rec2, 4),
                "val_rec_at_5pct_far": round(rec5, 4),
                "val_idpair_acc_at_5pct_far": round(idpair_acc, 4),
                "val_sarctrap_acc_at_5pct_far": round(sarc_acc, 4),
                "val_drift_acc_at_5pct_far": round(drift_acc, 4),
                "val_adaptive_ece": round(ece, 4),
                "val_brier": round(compute_brier(y_val, val_probs), 4),
                "train_seconds": round(time.perf_counter() - t0, 1),
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    best_val_summary["peak_vram_mb"] = peak_vram_mb
    (out_dir / "val_summary.json").write_text(json.dumps(best_val_summary, indent=2), encoding="utf-8")

    del model
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return best_val_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--teacher-jsonl", type=Path, default=Path("data/cache/train_distill_mistral7b_teacher.jsonl"))
    parser.add_argument("--out-root", type=Path, default=Path("models/gate"))
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    train_dlgs = load_dialogues(args.splits_dir / "train_distill.jsonl")
    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")
    teacher_map = {}
    if args.teacher_jsonl.exists():
        for line in args.teacher_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                teacher_map[r["dialogue_id"]] = float(r["logit_margin"])
    print(f"[load] train={len(train_dlgs)}, val_dev={len(val_dlgs)}, teacher_logits={len(teacher_map)}")

    full_res = train_one_gate(
        run_name="modernbert_gate_full_history",
        train_dlgs=train_dlgs,
        val_dlgs=val_dlgs,
        teacher_map=teacher_map,
        out_dir=args.out_root / "modernbert_full",
        last_turn_only=False,
        epochs=args.epochs,
    )
    last_res = train_one_gate(
        run_name="modernbert_gate_last_turn_ablation",
        train_dlgs=train_dlgs,
        val_dlgs=val_dlgs,
        teacher_map=teacher_map,
        out_dir=args.out_root / "modernbert_last_turn",
        last_turn_only=True,
        epochs=args.epochs,
    )

    summary = {"full_history": full_res, "last_turn_ablation": last_res}
    out_p = Path("artifacts/day4_gate_training_summary.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[SUMMARY]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
