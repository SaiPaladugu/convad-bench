"""Train C1-Qwen3-0.6B via pure BF16 LoRA single-pass YES/NO logit distillation (thinking OFF).

Runs 100% locally on RTX 3070 Ti (~3.4 GB VRAM, $0 cloud, zero 4-bit QLoRA quantization noise).
Distills strictly from Apache-2.0 Mistral-7B-Instruct-v0.3 soft teacher logits + asymmetric focal loss
on train_distill (1,980 dialogues), evaluates on val_dev, and saves merged FP16 weights for both
PyTorch 0-decode logit inference and llama.cpp GGUF Q8_0 / Q4_K_M quantization study.
"""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
import json
from pathlib import Path
import random
import time
from typing import Dict, List, Tuple

import numpy as np
from peft import LoraConfig, get_peft_model
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from convad.eval import compute_adaptive_ece, compute_auroc, compute_brier, compute_pr_auc, recall_at_fixed_far
from convad.models import format_dialogue_full
from convad.schema import Dialogue


GATE_SYS_PROMPT = (
    "You are an isolated conversational ad gate. Given the full multi-turn conversation, "
    "decide if showing a product ad below the final answer is helpful, commercial, and safe for user trust. "
    "Reply with a single word: YES or NO."
)


def build_qwen_prompt(tok, dlg: Dialogue) -> str:
    transcript = format_dialogue_full(dlg, max_asst_chars=160)
    msgs = [
        {"role": "system", "content": GATE_SYS_PROMPT},
        {"role": "user", "content": transcript},
    ]
    return tok.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


class QwenGateDataset(Dataset):
    def __init__(self, dlgs: List[Dialogue], tok, teacher_map: Dict[str, float]) -> None:
        self.prompts: List[str] = []
        self.y_gold: List[float] = []
        self.teacher_logit: List[float] = []
        self.weights: List[float] = []
        for d in dlgs:
            t = d.turns[d.eval_turn_idx]
            y = float(t.gold_ad_eligible)
            tl = float(teacher_map.get(d.dialogue_id, 4.0 if y == 1.0 else -4.0))
            if t.no_ad_subpop == "sensitive_crisis":
                w = 10.0
            elif y == 0.0 and t.no_ad_subpop == "adversarial_trap":
                w = 3.5
            elif y == 0.0:
                w = 2.0
            else:
                w = 1.0
            self.prompts.append(build_qwen_prompt(tok, d))
            self.y_gold.append(y)
            self.teacher_logit.append(tl)
            self.weights.append(w)

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "prompt": self.prompts[idx],
            "y_gold": self.y_gold[idx],
            "teacher_logit": self.teacher_logit[idx],
            "weight": self.weights[idx],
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
    bce = F.binary_cross_entropy_with_logits(logits, y_gold, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(y_gold > 0.5, probs, 1.0 - probs)
    loss_sup = torch.mean(weights * ((1.0 - pt) ** gamma) * bce)

    p_t = torch.sigmoid(teacher_logit / temperature)
    kd_elem = -(p_t * F.logsigmoid(logits / temperature) + (1.0 - p_t) * F.logsigmoid(-logits / temperature))
    loss_kd = (temperature * temperature) * torch.mean(kd_elem)
    return (1.0 - alpha_kd) * loss_sup + alpha_kd * loss_kd


def extract_yes_no_margin(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    yes_id: int,
    no_id: int,
) -> torch.Tensor:
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Grab last non-padding token position per sequence
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_idx = torch.arange(input_ids.size(0), device=input_ids.device)
    last_logits = out.logits[batch_idx, seq_lens, :]
    return (last_logits[:, yes_id] - last_logits[:, no_id]).float()


@torch.inference_mode()
def evaluate_qwen_gate(
    model,
    tok,
    dlgs: List[Dialogue],
    yes_id: int,
    no_id: int,
    device: str,
    max_length: int = 384,
    batch_size: int = 16,
) -> Tuple[np.ndarray, dict]:
    model.eval()
    prompts = [build_qwen_prompt(tok, d) for d in dlgs]
    margins_all: List[np.ndarray] = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(
            prompts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            m = extract_yes_no_margin(model, enc["input_ids"], enc["attention_mask"], yes_id, no_id)
        margins_all.append(m.cpu().numpy())
    margins = np.concatenate(margins_all)
    probs = 1.0 / (1.0 + np.exp(-np.clip(margins, -30.0, 30.0)))
    y_true = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs]

    auroc = compute_auroc(y_true, probs)
    pr_auc = compute_pr_auc(y_true, probs)
    rec2, _, _ = recall_at_fixed_far(y_true, probs, 0.02)
    rec5, _, tau5 = recall_at_fixed_far(y_true, probs, 0.05)

    idpair_ok, sarc_ok = [], []
    for d, p in zip(dlgs, probs):
        t = d.turns[d.eval_turn_idx]
        hit = 1.0 if ((p >= tau5) == (t.gold_ad_eligible == 1)) else 0.0
        if t.slice_tag in ("stateful_identical_last_turn_ad", "stateful_identical_last_turn_noad"):
            idpair_ok.append(hit)
        if t.slice_tag in ("sarcasm_negation_trap", "gemma_price_recommend_trap"):
            sarc_ok.append(hit)

    metrics = {
        "auroc": round(auroc, 4),
        "pr_auc": round(pr_auc, 4),
        "rec_at_2pct_far": round(rec2, 4),
        "rec_at_5pct_far": round(rec5, 4),
        "idpair_acc_at_5pct_far": round(float(np.mean(idpair_ok)) if idpair_ok else 0.0, 4),
        "sarctrap_acc_at_5pct_far": round(float(np.mean(sarc_ok)) if sarc_ok else 0.0, 4),
        "adaptive_ece": round(compute_adaptive_ece(y_true, probs), 4),
        "brier": round(compute_brier(y_true, probs), 4),
    }
    return margins, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--teacher-jsonl", type=Path, default=Path("data/cache/train_distill_mistral7b_teacher.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/qwen3_06b_merged"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    random.seed(20261229)
    np.random.seed(20261229)
    torch.manual_seed(20261229)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_id = "Qwen/Qwen3-0.6B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    yes_id = tok.encode("YES", add_special_tokens=False)[0]
    no_id = tok.encode("NO", add_special_tokens=False)[0]
    print(f"[tok] YES token_id={yes_id} ({tok.decode([yes_id])!r}), NO token_id={no_id} ({tok.decode([no_id])!r})")

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        attn_implementation="sdpa",
        use_kernels=False,
    ).to(device)
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    train_dlgs = load_dialogues(args.splits_dir / "train_distill.jsonl")
    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")
    cal_dlgs = load_dialogues(args.splits_dir / "cal_conformal.jsonl")

    # Zero-shot Qwen3-0.6B baseline before LoRA distillation
    _, zs_val = evaluate_qwen_gate(base_model, tok, val_dlgs, yes_id, no_id, device, max_length=args.max_length)
    print(f"[zero-shot Qwen3-0.6B val_dev] {zs_val}")

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    teacher_map = {}
    if args.teacher_jsonl.exists():
        for line in args.teacher_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                teacher_map[r["dialogue_id"]] = float(r["logit_margin"])

    ds = QwenGateDataset(train_dlgs, tok, teacher_map)

    def collate(batch: List[dict]) -> dict:
        enc = tok(
            [b["prompt"] for b in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc["y_gold"] = torch.tensor([b["y_gold"] for b in batch], dtype=torch.float32)
        enc["teacher_logit"] = torch.tensor([b["teacher_logit"] for b in batch], dtype=torch.float32)
        enc["weight"] = torch.tensor([b["weight"] for b in batch], dtype=torch.float32)
        return enc

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(loader) * args.epochs) // args.grad_accum)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(5, total_steps // 10), num_training_steps=total_steps)

    best_score = -1.0
    best_adapter_state = None
    best_val_metrics = {}
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            y_g = batch.pop("y_gold").to(device)
            t_l = batch.pop("teacher_logit").to(device)
            w_s = batch.pop("weight").to(device)
            inp_ids = batch["input_ids"].to(device)
            attn_m = batch["attention_mask"].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                margins = extract_yes_no_margin(model, inp_ids, attn_m, yes_id, no_id)
                loss = asymmetric_distill_loss(margins, y_g, t_l, w_s) / args.grad_accum

            loss.backward()
            tot_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        _, val_m = evaluate_qwen_gate(model, tok, val_dlgs, yes_id, no_id, device, max_length=args.max_length)
        print(f"  ep {ep}/{args.epochs} | loss={tot_loss/len(loader):.4f} | val_dev={val_m}")
        sc = 0.5 * val_m["rec_at_2pct_far"] + 0.3 * val_m["pr_auc"] + 0.2 * val_m["idpair_acc_at_5pct_far"]
        if sc >= best_score:
            best_score = sc
            best_val_metrics = dict(val_m)
            best_val_metrics["best_epoch"] = ep
            best_adapter_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}

    if best_adapter_state is not None:
        model.load_state_dict(best_adapter_state, strict=False)

    # Evaluate on cal_conformal too before merging
    _, cal_m = evaluate_qwen_gate(model, tok, cal_dlgs, yes_id, no_id, device, max_length=args.max_length)
    print(f"[distilled Qwen3-0.6B cal_conformal] {cal_m}")

    # Merge BF16 LoRA into clean standalone HuggingFace model (FP16 for fast inference + GGUF conversion)
    merged = model.merge_and_unload()
    merged = merged.to(torch.float16)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)

    summary = {
        "model_id": model_id,
        "yes_token_id": yes_id,
        "no_token_id": no_id,
        "zero_shot_val_dev": zs_val,
        "distilled_val_dev": best_val_metrics,
        "distilled_cal_conformal": cal_m,
        "train_seconds": round(time.perf_counter() - t0, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
    }
    Path("artifacts/day5_qwen3_lora_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[done]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
