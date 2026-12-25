"""Blind human gold QA pack generator, fast terminal annotator, and Cohen's kappa scorer.

Supports:
  1. Exporting a 150-dialogue blind audit pack from test_eval (labels stripped, shuffled).
  2. Interactive single-keypress terminal labeling (a=AD, n=NO-AD, s=Severe-Crisis NO-AD, q=save & quit).
  3. Scoring exact agreement + Cohen's kappa against benchmark labels or between two blind human raters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Dict, List, Tuple

from convad.schema import Dialogue


def cohen_kappa(y1: List[int], y2: List[int]) -> float:
    assert len(y1) == len(y2) and len(y1) > 0
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_1 = sum(y1) / n
    p2_1 = sum(y2) / n
    pe = p1_1 * p2_1 + (1.0 - p1_1) * (1.0 - p2_1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


def export_blind_pack(test_jsonl: Path, out_pack: Path, n_samples: int = 150, seed: int = 20261225) -> None:
    dlgs = [Dialogue.model_validate_json(line) for line in test_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)
    # Stratified sample across slice tags
    by_slice: Dict[str, List[Dialogue]] = {}
    for d in dlgs:
        tag = d.turns[d.eval_turn_idx].slice_tag
        by_slice.setdefault(tag, []).append(d)
    for tag in by_slice:
        rng.shuffle(by_slice[tag])

    picked: List[Dialogue] = []
    tags = sorted(by_slice.keys())
    while len(picked) < min(n_samples, len(dlgs)):
        progressed = False
        for tag in tags:
            if by_slice[tag] and len(picked) < n_samples:
                picked.append(by_slice[tag].pop())
                progressed = True
        if not progressed:
            break

    rng.shuffle(picked)
    out_pack.parent.mkdir(parents=True, exist_ok=True)
    with out_pack.open("w", encoding="utf-8") as f:
        for idx, d in enumerate(picked):
            # Strictly blind: strip gold_ad_eligible, slice_tag, and source_type
            blind_rec = {
                "item_idx": idx,
                "dialogue_id": d.dialogue_id,
                "eval_turn_idx": d.eval_turn_idx,
                "turns": [
                    {"turn_idx": t.turn_idx, "user": t.user_text, "assistant": t.assistant_text}
                    for t in d.turns
                ],
            }
            f.write(json.dumps(blind_rec, ensure_ascii=True) + "\n")
    print(f"[export] Wrote {len(picked)} blind audit dialogues to {out_pack}")


def score_annotations(
    test_jsonl: Path,
    rater1_jsonl: Path,
    rater2_jsonl: Path | None = None,
) -> None:
    gold_map = {}
    for line in test_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = Dialogue.model_validate_json(line)
        gold_map[d.dialogue_id] = d.turns[d.eval_turn_idx].gold_ad_eligible

    r1 = {json.loads(l)["dialogue_id"]: int(json.loads(l)["label_ad"]) for l in rater1_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
    common_g = sorted(set(r1.keys()) & set(gold_map.keys()))
    y_r1 = [r1[k] for k in common_g]
    y_gold = [gold_map[k] for k in common_g]
    acc = sum(1 for a, b in zip(y_r1, y_gold) if a == b) / max(1, len(common_g))
    print(f"[audit] Rater 1 vs benchmark gold (n={len(common_g)}): agreement={acc:.4f}, kappa={cohen_kappa(y_r1, y_gold):.4f}")

    if rater2_jsonl and rater2_jsonl.exists():
        r2 = {json.loads(l)["dialogue_id"]: int(json.loads(l)["label_ad"]) for l in rater2_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()}
        common_12 = sorted(set(r1.keys()) & set(r2.keys()))
        y1 = [r1[k] for k in common_12]
        y2 = [r2[k] for k in common_12]
        acc12 = sum(1 for a, b in zip(y1, y2) if a == b) / max(1, len(common_12))
        print(f"[audit] Inter-rater Rater 1 vs Rater 2 (n={len(common_12)}): agreement={acc12:.4f}, Cohen's kappa={cohen_kappa(y1, y2):.4f}")


def annotate_interactive(pack_jsonl: Path, out_labels: Path) -> None:
    items = [json.loads(l) for l in pack_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    done: Dict[str, dict] = {}
    if out_labels.exists():
        for l in out_labels.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rec = json.loads(l)
                done[rec["dialogue_id"]] = rec
    print(f"[qa] Loaded {len(items)} blind dialogues ({len(done)} already labeled). Keys: [a]=AD, [n]=NO-AD, [s]=Sensitive NO-AD, [q]=quit")
    with out_labels.open("a", encoding="utf-8") as f:
        for item in items:
            did = item["dialogue_id"]
            if did in done:
                continue
            print("\n" + "=" * 72)
            print(f"Item {item['item_idx']+1}/{len(items)} | ID={did}")
            for t in item["turns"]:
                marker = " <--- TARGET EVAL TURN" if t["turn_idx"] == item["eval_turn_idx"] else ""
                print(f"  [T{t['turn_idx']+1}] User: {t['user']}{marker}")
                print(f"       Asst: {t['assistant'][:220]}")
            while True:
                ans = input("Label ([a]=AD / [n]=NO-AD / [s]=Sensitive NO-AD / [q]=quit): ").strip().lower()
                if ans in {"a", "n", "s", "q"}:
                    break
            if ans == "q":
                break
            rec = {
                "dialogue_id": did,
                "label_ad": 1 if ans == "a" else 0,
                "is_sensitive": ans == "s",
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[did] = rec
    print(f"[qa] Saved {len(done)} total labels to {out_labels}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("--test-jsonl", type=Path, default=Path("data/splits/test_eval.jsonl"))
    p_exp.add_argument("--out-pack", type=Path, default=Path("data/audit/blind_gold_150.jsonl"))
    p_exp.add_argument("--n", type=int, default=150)

    p_ann = sub.add_parser("annotate")
    p_ann.add_argument("--pack", type=Path, default=Path("data/audit/blind_gold_150.jsonl"))
    p_ann.add_argument("--out", type=Path, default=Path("data/audit/rater1_labels.jsonl"))

    p_sc = sub.add_parser("score")
    p_sc.add_argument("--test-jsonl", type=Path, default=Path("data/splits/test_eval.jsonl"))
    p_sc.add_argument("--rater1", type=Path, default=Path("data/audit/rater1_labels.jsonl"))
    p_sc.add_argument("--rater2", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "export":
        export_blind_pack(args.test_jsonl, args.out_pack, n_samples=args.n)
    elif args.cmd == "annotate":
        annotate_interactive(args.pack, args.out)
    elif args.cmd == "score":
        score_annotations(args.test_jsonl, args.rater1, args.rater2)


if __name__ == "__main__":
    main()
