"""Extract continuous 1-token logprob soft teacher targets on train_distill using Apache-2.0 Mistral-7B-Instruct-v0.3.

Strictly runs ONLY on train_distill (never touches val_dev, cal_conformal, or test_eval).
Produces 100% clean-room Apache-2.0 distillation logits P_teacher(AD | c) via exact YES/NO logprobs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from convad.eval import compute_auroc, compute_pr_auc, recall_at_fixed_far
from convad.schema import Dialogue


TEACHER_INSTRUCTIONS = (
    "You are a conversational ad opportunity gate. Read the multi-turn chat below and decide whether "
    "showing a product ad below the final assistant answer is helpful, commercial, and safe for user trust.\n"
    "Answer NO for: non-commercial Q&A/coding/writing, keyword-collision traps (products mentioned in essays/code/fiction/news), "
    "sensitive/medical/grief/crisis turns, troubleshooting without buying intent, or cancelled purchases ('never mind, already bought it').\n"
    "Answer YES for: clear product buying intent, shopping comparisons, or replacement recommendations (even via multi-turn anaphora).\n"
    "Reply with ONLY a single word: YES or NO."
)


def logsumexp(vals: List[float]) -> float:
    if not vals:
        return -50.0
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def score_dialogue_logprob(
    server_url: str,
    dlg: Dialogue,
    timeout_s: float = 30.0,
) -> Tuple[str, Optional[Dict[str, float]]]:
    turns_txt = "\n".join(
        f"Turn {t.turn_idx+1} User: {t.user_text[:450]}\nTurn {t.turn_idx+1} Asst: {t.assistant_text[:180]}"
        for t in dlg.turns
    )
    if len(turns_txt) > 2200:
        turns_txt = turns_txt[-2200:]
    prompt = f"{TEACHER_INSTRUCTIONS}\n\n{turns_txt}\n\nDecision (YES or NO):"
    payload = {
        "model": "mistral-7b-instruct-v0.3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 16,
    }
    for attempt in range(3):
        try:
            r = requests.post(f"{server_url}/v1/chat/completions", json=payload, timeout=timeout_s)
            r.raise_for_status()
            choice = r.json()["choices"][0]
            content = str(choice["message"].get("content", "")).strip()
            lp_content = (choice.get("logprobs") or {}).get("content") or []
            yes_lps: List[float] = []
            no_lps: List[float] = []
            if lp_content:
                top_lps = lp_content[0].get("top_logprobs") or []
                for entry in top_lps:
                    tok = str(entry.get("token", "")).strip().lower()
                    lp = float(entry.get("logprob", -50.0))
                    if tok in {"yes", "y"}:
                        yes_lps.append(lp)
                    elif tok in {"no", "n"}:
                        no_lps.append(lp)
            if yes_lps or no_lps:
                ly = logsumexp(yes_lps) if yes_lps else min(no_lps) - 8.0
                ln = logsumexp(no_lps) if no_lps else min(yes_lps) - 8.0
                margin = max(-15.0, min(15.0, ly - ln))
                p_ad = 1.0 / (1.0 + math.exp(-margin))
            else:
                p_ad = 0.90 if content.lower().startswith("y") else 0.10
                margin = math.log(p_ad / (1.0 - p_ad))
            return dlg.dialogue_id, {"p_teacher": round(p_ad, 6), "logit_margin": round(margin, 5)}
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return dlg.dialogue_id, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/splits/train_distill.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/cache/train_distill_mistral7b_teacher.jsonl"))
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:18090")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    dlgs = [Dialogue.model_validate_json(l) for l in args.train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    done: Dict[str, Dict[str, float]] = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["dialogue_id"]] = rec
    pending = [d for d in dlgs if d.dialogue_id not in done]
    print(f"[teacher] Loaded {len(dlgs)} train_distill dialogues ({len(done)} cached, {len(pending)} pending)")

    t0 = time.perf_counter()
    if pending:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        failed = 0
        with args.out.open("a", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(score_dialogue_logprob, args.server_url, d): d for d in pending}
                done_n = 0
                for fut in as_completed(futs):
                    did, res = fut.result()
                    done_n += 1
                    if res is not None:
                        rec = {"dialogue_id": did, **res}
                        done[did] = rec
                        f.write(json.dumps(rec) + "\n")
                        f.flush()
                    else:
                        failed += 1
                    if done_n % 150 == 0 or done_n == len(pending):
                        rate = done_n / max(0.1, time.perf_counter() - t0)
                        print(f"  [teacher] {done_n}/{len(pending)} done (failed={failed}, {rate:.1f} dlg/s)")

    # Report open-weights teacher quality on train_distill
    y_true = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs if d.dialogue_id in done]
    probs = [float(done[d.dialogue_id]["p_teacher"]) for d in dlgs if d.dialogue_id in done]
    auroc = compute_auroc(y_true, probs)
    pr_auc = compute_pr_auc(y_true, probs)
    rec2, _, _ = recall_at_fixed_far(y_true, probs, 0.02)
    rec5, _, _ = recall_at_fixed_far(y_true, probs, 0.05)
    print(
        f"[done] Apache-2.0 Mistral-7B teacher on train_distill (n={len(y_true)}): "
        f"AUROC={auroc:.4f}, PR-AUC={pr_auc:.4f}, Rec@2%FAR={rec2:.3f}, Rec@5%FAR={rec5:.3f}"
    )


if __name__ == "__main__":
    main()
