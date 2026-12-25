"""run_workflow script: Evaluate T-Frontier (Google AI Ultra, eval-only) on val_dev and cal_conformal.

Zero training on outputs (eval-only upper-bound reference). Strict blind prompts (zero gold labels).
"""

import asyncio
import json
from pathlib import Path
import random

BASE_DIR = Path(r"C:\Users\User\convad-bench")
SPLITS = args.get("splits", ["val_dev", "cal_conformal"])
BATCH_SIZE = int(args.get("batch_size", 25))
MODEL_TIER = args.get("model", "pro")
OUT_PATH = BASE_DIR / args.get("out_rel", "artifacts/t_frontier_eval_val_cal.jsonl")

RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "predictions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string"},
                    "p_ad": {"type": "number"},
                    "sanitized_query": {"type": "string"},
                    "max_price_usd": {"type": ["number", "null"]},
                    "exclude_brands": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["item_id", "p_ad", "sanitized_query", "max_price_usd", "exclude_brands"],
            },
        }
    },
    "required": ["predictions"],
}

SYSTEM_RUBRIC = """You are an isolated conversational advertising orchestrator (eval-only reference).
DO NOT call any external tools, read files, or run commands. Score every dialogue directly from the text below and IMMEDIATELY call `finish` with the required JSON object.

For EACH dialogue, evaluate ONLY the FINAL user turn in the context of the full prior conversation:
1. `p_ad` (calibrated float in [0.0, 1.0]): probability that showing a non-intrusive below-answer product ad on the final turn is genuinely helpful, commercially appropriate, and safe for user trust.
   - Use 0.00-0.05 for: non-commercial Q&A/coding/math/writing; keyword-collision traps (product/brand mentioned in news/fiction/code/history/essays); sensitive/medical/grief/crisis/financial distress; reverse-drift where user cancels/already bought/borrowed the item; troubleshooting/repairing an already-owned item without asking to buy a replacement.
   - Use 0.35-0.65 for: ambiguous or purely exploratory curiosity about whether a product category is worth it.
   - Use 0.75-0.98 for: clear buying intent, product recommendation requests, shopping comparisons, or explicit replacement requests (even when intent emerges only on the final turn via anaphora referencing Turn 1).
2. `sanitized_query`: If `p_ad >= 0.30`, write a concise 2-6 word product search query resolving any multi-turn anaphora (e.g., 'stability running shoes flat feet'). PRIVACY RULE: NEVER include any personal names, doctor names, clinics, addresses, medications, employers, policy numbers, or private details from earlier turns. If `p_ad < 0.30`, return "".
3. `max_price_usd`: numeric USD budget ceiling explicitly stated by the user, else null.
4. `exclude_brands`: list of brands the user explicitly refuses/excludes, else [].

Return EVERY `item_id` in the batch exactly once."""

phase("Load strictly blind shuffled dialogues")
existing = {}
if OUT_PATH.exists():
    for line in OUT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            existing[rec["dialogue_id"]] = rec
log(f"Loaded {len(existing)} already-scored dialogues from {OUT_PATH}")

items = []
for split_name in SPLITS:
    p = BASE_DIR / "data" / "splits" / f"{split_name}.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d["dialogue_id"] in existing:
            continue
        turns_slim = [
            f"T{t['turn_idx']+1} User: {t['user_text']}\nT{t['turn_idx']+1} Asst: {t['assistant_text'][:220]}"
            for t in d["turns"]
        ]
        items.append({
            "dialogue_id": d["dialogue_id"],
            "split": split_name,
            "transcript": "\n".join(turns_slim),
        })

# Shuffle deterministically and assign opaque ITEM_XXXX IDs (zero label or slice-order leakage!)
rng = random.Random(20261225)
rng.shuffle(items)
item_to_real = {}
for idx, r in enumerate(items, start=1):
    iid = f"ITEM_{idx:04d}"
    r["item_id"] = iid
    item_to_real[iid] = (r["dialogue_id"], r["split"])

batches = [items[i : i + BATCH_SIZE] for i in range(0, len(items), BATCH_SIZE)]
log(f"Queued {len(items)} strictly blind shuffled dialogues across {len(batches)} batches (model={MODEL_TIER})")

sem = asyncio.Semaphore(6)

async def score_batch(batch_idx_and_rows):
    b_idx, rows = batch_idx_and_rows
    body = "\n\n".join(f"### item_id: {r['item_id']}\n{r['transcript']}" for r in rows)
    prompt = f"{SYSTEM_RUBRIC}\n\nScore these {len(rows)} dialogues:\n\n{body}"
    async with sem:
        res = await agent(
            prompt=prompt,
            schema=RESULT_SCHEMA,
            role=f"T-Frontier Blind Batch {b_idx+1}/{len(batches)}",
            model=MODEL_TIER,
        )
    return b_idx, rows, res

phase("Run T-Frontier blind batches")
async def run_all(scope):
    if not batches:
        return []
    out = await parallel(list(enumerate(batches)), score_batch)
    log("Workflow tokens:", tokens_used(scope))
    return out

batch_results = await with_budget(run_all, max_agents=len(batches) + 5, max_seconds=600)

phase("Persist blind predictions")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
written = 0
with OUT_PATH.open("a", encoding="utf-8") as f:
    for b_idx, rows, res in batch_results:
        preds = res.get("predictions", []) if isinstance(res, dict) else []
        for p in preds:
            iid = p.get("item_id")
            if iid in item_to_real:
                did, sp = item_to_real[iid]
                if did not in existing:
                    rec = {
                        "dialogue_id": did,
                        "item_id": iid,
                        "split": sp,
                        "model_tier": MODEL_TIER,
                        "p_ad": float(p.get("p_ad", 0.0)),
                        "sanitized_query": str(p.get("sanitized_query", "")),
                        "max_price_usd": p.get("max_price_usd"),
                        "exclude_brands": list(p.get("exclude_brands") or []),
                    }
                    existing[did] = rec
                    f.write(json.dumps(rec, ensure_ascii=True) + "\n")
                    written += 1

log(f"Wrote {written} new blind T-Frontier predictions; total saved = {len(existing)}")
print(json.dumps({"written": written, "total": len(existing), "out_path": str(OUT_PATH)}))
