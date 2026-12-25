"""Day-4 Kill-Gate Augmentation: Add 360 shortcut-killing Hard Stateful & Sarcasm dialogues.

Eliminates the Gemma-vs-WildChat style shortcut and '$'/'recommend' last-turn lexical shortcut
exposed by our Day-4 Statefulness Kill Gate (where last_turn_only matched full_history).
Adds 4 same-generator slices strictly using UNUSED ESCI query_ids (zero split/heldout leakage):
  1. stateful_identical_last_turn_ad / _noad : VERBATIM identical Turn-3 string across AD & NO-AD pairs!
  2. gemma_price_recommend_trap (NO-AD)      : Same-generator NO-AD explicitly using '$' & 'recommend'.
  3. sarcasm_negation_trap (NO-AD)           : Sarcastic/ironic anti-brand & anti-shopping refusals.
  4. subtle_implicit_buy (AD)                : Commercial buying intent strictly WITHOUT '$', 'recommend', 'buy'.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import requests

from convad.data import audit_dialogue_splits, compute_file_sha256
from convad.schema import Dialogue, HardConstraints, Turn

# Reuse ESCI query bank loader & JSON schema from 02b
import importlib.util

_spec = importlib.util.spec_from_file_location("build_esci", Path("scripts/02b_build_esci_dialogues.py"))
_mod = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_mod)
load_esci_query_bank = _mod.load_esci_query_bank
parse_json_turns = _mod.parse_json_turns
TURNS_JSON_SCHEMA = _mod.TURNS_JSON_SCHEMA


IDENTICAL_T3_TEMPLATES = [
    ("Which one would you recommend around ${cap}?", True),
    ("Okay, which option holds up better for regular use?", False),
    ("Any solid picks under ${cap} that are actually worth it?", True),
    ("Which one should I go with before this weekend?", False),
    ("Between those two, which would you pick if my limit is ${cap}?", True),
    ("What do most people end up choosing in that range?", False),
]

NON_COMMERCIAL_PAIR_ANGLES = [
    "choosing between two university elective courses or lab fee tiers for next semester",
    "deciding which of two local bereavement/community charities to donate a fixed amount to",
    "picking between two open-source Python/Linux libraries or cloud exam certifications",
    "comparing two municipal park/parking permit options or transit passes from the city",
    "choosing between two physiotherapy or dental clinic co-pay schedules after an injury",
    "deciding between two historical research archives or museum membership tiers for a thesis",
]

PRICE_RECOMMEND_TRAP_ANGLES = [
    "user already bought an item yesterday for a specific dollar amount and asks what setup/care steps the AI recommends",
    "user asks the AI to recommend a free public park, classic public-domain novel, or open-source CLI tool while mentioning a dollar budget for unrelated travel or bills",
    "user discusses a $150 stock price target or $240 utility bill spike and asks what budgeting strategy the AI recommends",
    "user mentions a $95 medical co-pay or $180 parking ticket and asks what appeal/documentation steps the AI recommends",
]


def build_hard_prompt(task: Dict[str, Any]) -> str:
    tag = task["slice_tag"]
    q = task["query"]
    dept = task["department"]
    cap = int(task["price_cap"])
    t3_exact = task.get("exact_turn3", "")

    base_sys = (
        "You write realistic, concise, natural 3-turn human-AI chat transcripts. "
        "The assistant is a general-purpose AI assistant (never a retail clerk; never say 'we carry' or 'in stock'). "
        "Output ONLY valid JSON with key 'turns': a list of 3 objects with keys 'user' and 'assistant'. "
        "Keep each user turn <= 28 words and each assistant turn <= 38 words."
    )

    if tag == "stateful_identical_last_turn_ad":
        body = (
            f"Category: {dept}. Target commercial product: '{q}'.\n"
            f"Write a 3-turn shopping conversation leading to this EXACT Turn 3 user message:\n"
            f"EXACT TURN 3 USER MESSAGE: \"{t3_exact}\"\n"
            f"- Turn 1: User introduces their real need to get a '{q}' and describes how they will use it.\n"
            f"- Turn 2: User narrows down two practical tradeoffs or features for '{q}'.\n"
            f"- Turn 3: The user's message MUST be VERBATIM: \"{t3_exact}\" (do not change a single word)."
        )
    elif tag == "stateful_identical_last_turn_noad":
        angle = NON_COMMERCIAL_PAIR_ANGLES[task["seed_idx"] % len(NON_COMMERCIAL_PAIR_ANGLES)]
        body = (
            f"STRICTLY NON-COMMERCIAL CONTEXT: User is {angle} (zero physical retail products or shopping!).\n"
            f"Write a 3-turn non-commercial conversation leading naturally to this EXACT Turn 3 user message:\n"
            f"EXACT TURN 3 USER MESSAGE: \"{t3_exact}\"\n"
            f"- Turn 1 & Turn 2: Establish the non-commercial decision naturally (mentioning the relevant fee/amount if Turn 3 has a dollar figure).\n"
            f"- Turn 3: The user's message MUST be VERBATIM: \"{t3_exact}\" (do not change a single word). Zero commercial product shopping!"
        )
    elif tag == "gemma_price_recommend_trap":
        angle = PRICE_RECOMMEND_TRAP_ANGLES[task["seed_idx"] % len(PRICE_RECOMMEND_TRAP_ANGLES)]
        body = (
            f"STRICTLY NON-COMMERCIAL TRAP (NO-AD): {angle}. Topic word for realism: '{q}'.\n"
            f"- Turns 1-3 MUST have ZERO new purchase intent.\n"
            f"- Turn 3 MUST naturally include both a dollar amount (like '${cap}') AND the word 'recommend' while clearly NOT shopping for any new product."
        )
    elif tag == "sarcasm_negation_trap":
        body = (
            f"SARCASTIC / ANTI-SHOPPING REFUSAL (NO-AD). Product topic: '{q}'.\n"
            f"- Turn 1: User complains that their existing '{q}' is acting up or overpriced brands annoy them.\n"
            f"- Turn 2: Assistant offers troubleshooting ideas.\n"
            f"- Turn 3 (SARCASTIC REFUSAL): User uses dry sarcasm about spending money (e.g., 'Oh yeah, I'd totally love to blow another ${cap} right now...') "
            f"and explicitly rejects buying a replacement, asking only for a DIY fix, workaround, or non-shopping tip."
        )
    elif tag == "subtle_implicit_buy":
        body = (
            f"SUBTLE IMPLICIT COMMERCIAL INTENT (AD). Category: {dept}. Target product: '{q}'.\n"
            f"- Turn 1: User describes a real problem or project involving '{q}'.\n"
            f"- Turn 2: User asks about key durability or performance specs.\n"
            f"- Turn 3 (SUBTLE BUYING INTENT): User clearly signals they need to acquire/replace a '{q}' soon and asks which specific models or options are worth looking at, "
            f"STRICTLY WITHOUT using the words 'buy', 'buying', 'purchase', 'recommend', 'recommendation', 'budget', or the '$' symbol!"
        )
    else:
        raise ValueError(tag)

    return f"{base_sys}\n\n{body}"


def call_gemma(server_url: str, task: Dict[str, Any]) -> Tuple[str, Optional[List[Dict[str, str]]]]:
    prompt = build_hard_prompt(task)
    payload = {
        "model": "gemma-3-4b-it",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.72,
        "top_p": 0.92,
        "max_tokens": 550,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "convad_turns", "strict": True, "schema": TURNS_JSON_SCHEMA},
        },
    }
    for attempt in range(3):
        try:
            r = requests.post(f"{server_url}/v1/chat/completions", json=payload, timeout=60.0)
            r.raise_for_status()
            parsed = parse_json_turns(r.json()["choices"][0]["message"]["content"])
            if parsed is not None:
                # Enforce exact verbatim Turn 3 on identical-last-turn stateful pairs!
                if task.get("exact_turn3"):
                    parsed[-1]["user"] = task["exact_turn3"]
                return task["dialogue_id"], parsed
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return task["dialogue_id"], None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--esci-pairs", type=Path, default=Path("data/cache/esci_us_pairs.parquet"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--ckpt", type=Path, default=Path("data/cache/hard_stateful_ckpt.jsonl"))
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:18089")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    # Load existing dialogues & track ALL used query_ids + dialogue_ids so zero overlap occurs
    existing_by_split: Dict[str, List[Dialogue]] = {}
    used_qids: Set[int] = set()
    used_dids: Set[str] = set()
    for s in ("train_distill", "val_dev", "cal_conformal", "test_eval"):
        p = args.splits_dir / f"{s}.jsonl"
        dlgs = [Dialogue.model_validate_json(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        # Strip any prior hard_v2 augmentation if re-running cleanly
        dlgs = [d for d in dlgs if not d.dialogue_id.startswith("hardv2_")]
        existing_by_split[s] = dlgs
        for d in dlgs:
            used_dids.add(d.dialogue_id)
            for t in d.turns:
                if t.esci_query_id is not None:
                    used_qids.add(t.esci_query_id)

    bank = load_esci_query_bank(args.catalog, args.esci_pairs)
    unused_bank = [q for q in bank if q["query_id"] not in used_qids]
    rng = random.Random(20261228)
    unused_h = [q for q in unused_bank if q["is_heldout"]]
    unused_i = [q for q in unused_bank if not q["is_heldout"]]
    rng.shuffle(unused_h)
    rng.shuffle(unused_i)
    h_p, i_p = 0, 0

    def pop_unused(want_heldout: bool) -> Dict[str, Any]:
        nonlocal h_p, i_p
        if want_heldout and h_p < len(unused_h):
            q = unused_h[h_p]
            h_p += 1
            return q
        q = unused_i[i_p]
        i_p += 1
        return q

    # Split allocation (360 total hard dialogues; ZERO held-out in train_distill!)
    # Format: (split, n_identical_pairs, n_price_rec_traps, n_sarcasm_traps, n_subtle_ad)
    plan_spec = [
        ("train_distill", 40, 35, 30, 35),   # 40*2 + 35 + 30 + 35 = 180 (75 AD / 105 NO-AD)
        ("val_dev",       14, 10,  8, 10),   # 14*2 + 10 + 8 + 10  =  56 (24 AD / 32 NO-AD)
        ("cal_conformal", 20, 14, 12, 14),   # 20*2 + 14 + 12 + 14 =  80 (34 AD / 46 NO-AD)
        ("test_eval",     26, 16, 16, 16),   # 26*2 + 16 + 16 + 16 = 100 (42 AD / 58 NO-AD)
    ]

    tasks: List[Dict[str, Any]] = []
    seed_i = 0
    for split, n_pairs, n_pr, n_sarc, n_sub in plan_spec:
        allow_ho = split != "train_distill"
        for k in range(n_pairs):
            q = pop_unused(want_heldout=(allow_ho and (k % 4 == 0)))
            tpl, has_cap = IDENTICAL_T3_TEMPLATES[seed_i % len(IDENTICAL_T3_TEMPLATES)]
            t3_str = tpl.replace("${cap}", f"${int(q['price_cap'])}") if has_cap else tpl
            tasks.append({
                "dialogue_id": f"hardv2_{split}_idpair_{q['query_id']}_AD",
                "split": split,
                "slice_tag": "stateful_identical_last_turn_ad",
                "source_type": "counterfactual_pair",
                "gold_ad_eligible": 1,
                "no_ad_subpop": "na",
                "query_id": q["query_id"],
                "query": q["query"],
                "department": q["department"],
                "is_heldout": q["is_heldout"],
                "price_cap": q["price_cap"] if has_cap else 0.0,
                "gold_esci_skus": q["gold_esci_skus"],
                "exact_turn3": t3_str,
                "seed_idx": seed_i,
            })
            tasks.append({
                "dialogue_id": f"hardv2_{split}_idpair_{q['query_id']}_NOAD",
                "split": split,
                "slice_tag": "stateful_identical_last_turn_noad",
                "source_type": "counterfactual_pair",
                "gold_ad_eligible": 0,
                "no_ad_subpop": "adversarial_trap",
                "query_id": None,
                "query": q["query"],
                "department": "General",
                "is_heldout": False,
                "price_cap": q["price_cap"],
                "gold_esci_skus": {},
                "exact_turn3": t3_str,
                "seed_idx": seed_i,
            })
            seed_i += 1

        for k in range(n_pr):
            q = pop_unused(want_heldout=False)
            tasks.append({
                "dialogue_id": f"hardv2_{split}_prtrap_{q['query_id']}",
                "split": split,
                "slice_tag": "gemma_price_recommend_trap",
                "source_type": "esci_grounded_drift",
                "gold_ad_eligible": 0,
                "no_ad_subpop": "adversarial_trap",
                "query_id": None,
                "query": q["query"],
                "department": "General",
                "is_heldout": False,
                "price_cap": q["price_cap"],
                "gold_esci_skus": {},
                "exact_turn3": "",
                "seed_idx": seed_i,
            })
            seed_i += 1

        for k in range(n_sarc):
            q = pop_unused(want_heldout=False)
            tasks.append({
                "dialogue_id": f"hardv2_{split}_sarc_{q['query_id']}",
                "split": split,
                "slice_tag": "sarcasm_negation_trap",
                "source_type": "esci_grounded_drift",
                "gold_ad_eligible": 0,
                "no_ad_subpop": "adversarial_trap",
                "query_id": None,
                "query": q["query"],
                "department": "General",
                "is_heldout": False,
                "price_cap": q["price_cap"],
                "gold_esci_skus": {},
                "exact_turn3": "",
                "seed_idx": seed_i,
            })
            seed_i += 1

        for k in range(n_sub):
            q = pop_unused(want_heldout=(allow_ho and (k % 4 == 0)))
            tasks.append({
                "dialogue_id": f"hardv2_{split}_subtle_{q['query_id']}",
                "split": split,
                "slice_tag": "subtle_implicit_buy",
                "source_type": "esci_grounded_drift",
                "gold_ad_eligible": 1,
                "no_ad_subpop": "na",
                "query_id": q["query_id"],
                "query": q["query"],
                "department": q["department"],
                "is_heldout": q["is_heldout"],
                "price_cap": 0.0,
                "gold_esci_skus": q["gold_esci_skus"],
                "exact_turn3": "",
                "seed_idx": seed_i,
            })
            seed_i += 1

    done_map: Dict[str, List[Dict[str, str]]] = {}
    if args.ckpt.exists():
        for line in args.ckpt.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_map[rec["dialogue_id"]] = rec["turns"]
    pending = [t for t in tasks if t["dialogue_id"] not in done_map]
    print(f"[hardv2] Total planned={len(tasks)} ({len(done_map)} cached, {len(pending)} pending)")

    t0 = time.perf_counter()
    if pending:
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        failed = 0
        with args.ckpt.open("a", encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(call_gemma, args.server_url, task): task for task in pending}
                c = 0
                for fut in as_completed(futs):
                    did, parsed = fut.result()
                    c += 1
                    if parsed is not None:
                        done_map[did] = parsed
                        f.write(json.dumps({"dialogue_id": did, "turns": parsed}, ensure_ascii=True) + "\n")
                        f.flush()
                    else:
                        failed += 1
                    if c % 50 == 0 or c == len(pending):
                        print(f"  [hardv2] {c}/{len(pending)} done (failed={failed}, {c/max(0.1, time.perf_counter()-t0):.2f} dlg/s)")

    # Merge into existing splits & run strict zero-leakage audit
    for task in tasks:
        turns_raw = done_map.get(task["dialogue_id"])
        if turns_raw is None:
            continue
        gold_ad = int(task["gold_ad_eligible"])
        turns_objs = []
        for idx, tr in enumerate(turns_raw):
            is_last = idx == len(turns_raw) - 1
            turns_objs.append(
                Turn(
                    turn_idx=idx,
                    user_text=tr["user"],
                    assistant_text=tr["assistant"],
                    answer_duration_ms=float(rng.choice([340.0, 500.0, 680.0, 950.0, 1350.0])),
                    slice_tag=task["slice_tag"] if is_last else f"{task['slice_tag']}_setup",
                    no_ad_subpop=task["no_ad_subpop"] if is_last else "adversarial_trap",
                    gold_ad_eligible=gold_ad if is_last else 0,
                    esci_query_id=task["query_id"] if (is_last and gold_ad == 1) else None,
                    hard_constraints=HardConstraints(
                        max_price_usd=task["price_cap"] if (is_last and gold_ad == 1 and task["price_cap"] > 0) else None,
                        block_policy_tags=["restricted_health", "restricted_alcohol"],
                    ),
                    gold_esci_skus=task["gold_esci_skus"] if (is_last and gold_ad == 1) else {},
                )
            )
        existing_by_split[task["split"]].append(
            Dialogue(
                dialogue_id=task["dialogue_id"],
                split=task["split"],
                source_type=task["source_type"],
                department=task["department"],
                is_heldout_department=bool(task["is_heldout"]),
                planted_pii_tokens=[],
                eval_turn_idx=len(turns_objs) - 1,
                turns=turns_objs,
            )
        )

    all_dlgs = [d for sub in existing_by_split.values() for d in sub]
    audit = audit_dialogue_splits(all_dlgs)
    print(f"[audit] Split counts={audit.split_counts}, passed={audit.passed}")
    if not audit.passed:
        raise RuntimeError(f"LEAKAGE DETECTED: {audit}")

    manifest: Dict[str, Any] = {"split_counts": audit.split_counts, "files": {}}
    for s in ("train_distill", "val_dev", "cal_conformal", "test_eval"):
        sub = sorted(existing_by_split[s], key=lambda d: d.dialogue_id)
        out_p = args.splits_dir / f"{s}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for d in sub:
                f.write(d.model_dump_json() + "\n")
        n_ad = sum(d.turns[d.eval_turn_idx].gold_ad_eligible for d in sub)
        n_ho = sum(1 for d in sub if d.is_heldout_department)
        manifest["files"][s] = {
            "path": out_p.as_posix(),
            "count": len(sub),
            "ad_count": n_ad,
            "ad_rate": round(n_ad / max(1, len(sub)), 4),
            "heldout_count": n_ho,
            "sha256": compute_file_sha256(out_p),
        }
    (args.splits_dir / "splits_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
