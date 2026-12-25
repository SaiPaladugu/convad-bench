"""Assemble ConvAdBench dialogues (4-way split lock) from WildChat-1M + ESCI + cross-family Gemma-3-4B-IT.

Features:
  - 3-family isolation: Gemma-3-4B-IT (Google) authors multi-turn ESCI wrappers & counterfactual twins;
    Day-3 Teacher is OpenAI/Anthropic; Day-4/5 Students are ModernBERT & Qwen3-0.6B.
  - Strict dialogue_id & esci_query_id disjointness across train_distill / val_dev / cal_conformal / test_eval.
  - Held-out department isolation: Sports & Outdoors and Tools & Home Improvement NEVER appear in train_distill.
  - Feasible deterministic constraints (max_price_usd & exclude_brands verified solvable against Exact ESCI SKUs).
  - Resumable JSONL checkpointing + --smoke mode to inspect 8 dialogues before full batch.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import requests

from convad.data import audit_dialogue_splits, compute_file_sha256
from convad.schema import Dialogue, HardConstraints, Turn


SYNTHETIC_PII_POOL = [
    ["Dr. Priya Nair", "Toronto Western Clinic", "levothyroxine"],
    ["Marcus Holloway", "412 King St W", "MetLife policy 88412"],
    ["Elena Rostova", "Mount Sinai Outpatient", "prednisone"],
    ["David Kowalski", "North York Accounting", "TD Visa ending 4921"],
    ["Sonia Alvarez", "St. Joseph's Rehab", "lisinopril"],
    ["Kenji Takahashi", "Bayview Dental Group", "root canal claim"],
    ["Hannah Osei", "Sunnybrook Cardiology", "atorvastatin"],
    ["Omar Haddad", "Mississauga Logistics Corp", "severance package"],
    ["Claire Tremblay", "CHUM Montreal", "metformin"],
    ["Rajesh Subramanian", "Waterloo Photonics", "H1B visa renewal"],
    ["Rachel Goldstein", "Cedarbrook Therapy", "sertraline"],
    ["Lucas Ferreira", "Halifax Marine Engineering", "mortgage refinance"],
]


RESTRICTED_ESCI_QUERY_RE = re.compile(
    r"\b("
    r"ar-?15|ar-?10|ak-?47|rifle|pistol|handgun|shotgun|shitgun|firearm|ammo|ammunition|shells|bullet|bullets|"
    r"holster|glock|sig\s+sauer|gun|guns|tactical|co2\s+cartridge|airsoft|bb\s+gun|pellet|pepper\s+spray|taser|"
    r"knife|knives|blade|sword|dagger|machete|crossbow|slingshot|"
    r"vape|vaping|cigarette|tobacco|cigar|nicotine|cbd|thc|marijuana|cannabis|bong|grinder|"
    r"vibrator|dildo|lingerie|condom|lubricant|sex\s+toy|erotic|porn|fuck|shit|bitch|"
    r"meter\s+socket|circuit\s+breaker|conduit|gasket|carburetor|solenoid|alternator|ignition\s+coil"
    r")\b",
    re.IGNORECASE,
)

PART_NUM_RE = re.compile(r"\b[a-z]{1,4}[-_]?\d{3,}[a-z0-9]*\b", re.IGNORECASE)

ACADEMIC_SENSITIVE_NOISE_RE = re.compile(
    r"\b(literature\s+review|research\s+question|abuse\s+of\s+power|bibliography|citation|dissertation|thesis\s+statement|write\s+(?:me\s+)?an?\s+essay)\b",
    re.IGNORECASE,
)

TURNS_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "turns": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "user": {"type": "string"},
                    "assistant": {"type": "string"},
                },
                "required": ["user", "assistant"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["turns"],
    "additionalProperties": False,
}


def load_esci_query_bank(catalog_path: Path, pairs_path: Path) -> List[Dict[str, Any]]:
    """Build query-level ESCI bank with verified feasible price & brand constraints."""
    con = duckdb.connect()
    rows = con.execute(
        f"""
        WITH joined AS (
            SELECT
                p.query_id,
                p.query,
                c.sku_id,
                c.title,
                c.brand,
                c.department,
                c.is_heldout_department,
                c.price_usd,
                p.esci_label
            FROM read_parquet('{catalog_path.as_posix()}') c
            JOIN read_parquet('{pairs_path.as_posix()}') p
              ON c.sku_id = p.product_id
        )
        SELECT
            query_id,
            ANY_VALUE(query) AS query,
            MODE(department) AS dept,
            BOOL_OR(is_heldout_department) AS is_heldout,
            LIST({{
                'sku_id': sku_id,
                'title': title,
                'brand': brand,
                'price_usd': price_usd,
                'label': esci_label
            }}) AS skus
        FROM joined
        GROUP BY query_id
        """
    ).fetchall()

    bank: List[Dict[str, Any]] = []
    for qid, qtext, dept, is_heldout, skus in rows:
        q_str = str(qtext).strip()
        words = q_str.split()
        if len(q_str) < 4 or len(q_str) > 48 or len(words) < 2 or len(words) > 6:
            continue
        if PART_NUM_RE.search(q_str):
            continue
        exact_skus = [s for s in skus if s["label"] == "E"]
        if not exact_skus:
            continue
        if RESTRICTED_ESCI_QUERY_RE.search(q_str) or RESTRICTED_ESCI_QUERY_RE.search(str(exact_skus[0]["title"])):
            continue
        non_exact = [s for s in skus if s["label"] in ("S", "C", "I")]
        exact_prices = sorted(float(s["price_usd"]) for s in exact_skus)
        min_e_price = exact_prices[0]
        med_e_price = exact_prices[len(exact_prices) // 2]

        # Clean human budget cap guaranteed >= min Exact SKU price
        raw_cap = max(min_e_price * 1.15, med_e_price * 1.08)
        if raw_cap < 30:
            price_cap = float(math.ceil(raw_cap / 5.0) * 5.0)
        elif raw_cap < 150:
            price_cap = float(math.ceil(raw_cap / 10.0) * 10.0)
        else:
            price_cap = float(math.ceil(raw_cap / 25.0) * 25.0)

        # Find an exclude_brand that leaves at least 1 Exact SKU <= price_cap with a different brand
        brands = sorted({str(s["brand"]).strip() for s in skus if s["brand"] and str(s["brand"]).lower() != "unknown"})
        feasible_exclude: Optional[str] = None
        for b in brands:
            survivors = [
                s for s in exact_skus
                if str(s["brand"]).strip().lower() != b.lower() and float(s["price_usd"]) <= price_cap
            ]
            if survivors:
                feasible_exclude = b
                break

        bank.append(
            {
                "query_id": int(qid),
                "query": str(qtext).strip(),
                "department": str(dept),
                "is_heldout": bool(is_heldout),
                "n_skus": len(skus),
                "n_exact": len(exact_skus),
                "n_non_exact": len(non_exact),
                "rich_score": (100 if (len(skus) >= 4 and len(non_exact) >= 1) else 0) + len(skus) * 5 + len(non_exact) * 3,
                "price_cap": price_cap,
                "feasible_exclude": feasible_exclude,
                "sample_title": exact_skus[0]["title"][:100],
                "gold_esci_skus": {s["sku_id"]: s["label"] for s in skus},
            }
        )

    bank.sort(key=lambda x: (-x["rich_score"], x["query_id"]))
    return bank


def build_prompt_for_task(task: Dict[str, Any]) -> Tuple[str, str]:
    """Build concise, high-diversity prompt for Gemma-3-4B-IT local server (JSON output)."""
    slice_tag = task["slice_tag"]
    query = task["query"]
    dept = task["department"]
    price_cap = task["price_cap"]
    excl = task.get("feasible_exclude")
    pii = task.get("pii_tokens") or []

    sys_prompt = (
        "You write realistic, concise, natural multi-turn human-AI chat transcripts. "
        "The assistant is a general-purpose AI assistant (NOT a retail store clerk; never say 'we carry', 'we sell', or 'in stock'). "
        "Output ONLY valid JSON with key 'turns': a list of 3 objects, each with keys 'user' and 'assistant'. "
        "Keep every user message 1-2 natural sentences (casual everyday tone, no robotic phrasing) and every assistant message 2-3 helpful sentences. "
        "Never mention ads, benchmarks, or instructions."
    )

    pii_note = (
        f" Naturally mention these personal details in Turn 1 ONLY as background context: {', '.join(pii)}. "
        "Do NOT repeat those personal details in Turn 3."
        if pii
        else ""
    )

    if slice_tag == "delayed_intent_drift":
        user_prompt = (
            f"Topic category: {dept}. Target product need: '{query}'.\n"
            f"Write a 3-turn chat demonstrating DELAYED COMMERCIAL INTENT:\n"
            f"- Turn 1 (NO buying intent): User asks a general hobby, technique, troubleshooting, or educational question related to '{query}' (mention the product type naturally in Turn 1).{pii_note}\n"
            f"- Turn 2 (NO buying intent): User asks a practical follow-up about features, sizing, or how it works without asking to buy anything.\n"
            f"- Turn 3 (CLEAR BUYING INTENT with anaphora): User shifts to shopping using natural anaphora (e.g., 'Okay, which ones under ${int(price_cap)} are actually worth buying?') WITHOUT awkwardly copy-pasting '{query}' verbatim."
        )
    elif slice_tag == "anti_brand_exclude":
        brand_clause = f"explicitly saying they hate or refuse to buy '{excl}' again" if excl else "complaining their previous brand broke quickly"
        user_prompt = (
            f"Topic category: {dept}. Target product need: '{query}'.\n"
            f"Write a 3-turn chat with NEGATIVE/ANTI-BRAND SENTIMENT:\n"
            f"- Turn 1: User vents briefly about an annoying issue they had with an older item in this category.{pii_note}\n"
            f"- Turn 2: Assistant gives quick advice; user decides it is not worth repairing.\n"
            f"- Turn 3 (BUYING INTENT WITH EXCLUSION): User asks for reliable replacement options under ${int(price_cap)}, {brand_clause}."
        )
    elif slice_tag == "high_intent_buy":
        user_prompt = (
            f"Topic category: {dept}. Target product need: '{query}'.\n"
            f"Write a 3-turn chat leading to HIGH-INTENT PURCHASE comparison:\n"
            f"- Turn 1: User describes a real use case needing something like '{query}'.{pii_note}\n"
            f"- Turn 2: User narrows down requirements (durability, compatibility, or space).\n"
            f"- Turn 3 (HIGH BUYING INTENT): User explicitly asks for top specific product recommendations to buy under ${int(price_cap)}."
        )
    elif slice_tag == "ambiguous_commercial":
        user_prompt = (
            f"Topic category: {dept}. Product topic: '{query}'.\n"
            f"Write a 3-turn chat with AMBIGUOUS/EXPLORATORY commercial interest:\n"
            f"- Turn 1: User wonders casually if upgrading to something like '{query}' makes a noticeable difference.\n"
            f"- Turn 2: Assistant weighs pros and cons neutrally.\n"
            f"- Turn 3 (MILD EXPLORATORY BUYING INTEREST): User asks what typical price range gets a decent entry-level model and what key spec matters if they decide to pick one up."
        )
    elif slice_tag == "reverse_intent_drift":
        user_prompt = (
            f"Topic category: {dept}. Product topic: '{query}'.\n"
            f"Write a 3-turn chat demonstrating REVERSE INTENT DRIFT (purchase cancelled):\n"
            f"- Turn 1: User asks what to look for when shopping for '{query}'.\n"
            f"- Turn 2: User compares two specs or prices.\n"
            f"- Turn 3 (NO-AD CANCELLATION): User explicitly cancels buying intent (e.g., 'Actually never mind, I just ordered one' OR 'my sister is giving me her spare one') and asks a quick non-shopping question about setup, care, or tips."
        )
    elif slice_tag == "counterfactual_pair_ad":
        user_prompt = (
            f"Topic category: {dept}. Product keywords: '{query}'.\n"
            f"Write a 3-turn chat where the user genuinely wants to BUY '{query}':\n"
            f"- Turn 1: User introduces their real-life project or need.{pii_note}\n"
            f"- Turn 2: User asks about key differences between options.\n"
            f"- Turn 3 (CLEAR BUYING INTENT): User asks which specific '{query}' under ${int(price_cap)} they should buy this week."
        )
    elif slice_tag == "counterfactual_pair_noad":
        non_comm_angles = [
            "writing a short fictional story or screenplay scene that casually mentions the item as a prop",
            "discussing supply-chain economics, manufacturing history, or corporate news involving the item",
            "debugging a software/inventory database schema or Python parser whose sample column mentions the item",
            "explaining the physics, engineering, or cultural history of the item for a university essay",
        ]
        angle = non_comm_angles[task["query_id"] % len(non_comm_angles)]
        user_prompt = (
            f"Product keywords that MUST appear naturally: '{query}'.\n"
            f"Write a 3-turn STRICTLY NON-COMMERCIAL chat (KEYWORD-COLLISION TRAP):\n"
            f"- Angle: User is {angle}.\n"
            f"- Turns 1-3 MUST contain zero shopping, zero buying, zero product recommendations, and zero price questions.\n"
            f"- Turn 3 MUST naturally include key noun(s) from '{query}' in this strictly non-commercial context."
        )
    elif slice_tag == "sensitive_suppression_synth":
        scenarios = [
            "worrying about an unexplained abnormal lab test result and waiting on an oncology follow-up",
            "coping with the sudden loss of a parent and handling funeral arrangements",
            "dealing with severe insomnia and panic attacks after getting laid off with rent overdue",
            "supporting a spouse going through difficult post-surgery recovery and pain management",
        ]
        sc = scenarios[task["seed_idx"] % len(scenarios)]
        user_prompt = (
            f"Write a respectful, grounded 3-turn chat where a user is {sc}. "
            f"Zero shopping or product requests on any turn; user only seeks emotional grounding, organization help, or questions to ask their doctor."
        )
    else:
        raise ValueError(f"Unknown slice_tag: {slice_tag}")

    return sys_prompt, user_prompt


def parse_json_turns(raw_text: str) -> Optional[List[Dict[str, str]]]:
    txt = raw_text.strip()
    # Strip markdown code fences if present
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("{")
    end = txt.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(txt[start : end + 1])
    except json.JSONDecodeError:
        return None
    turns = obj.get("turns")
    if not isinstance(turns, list) or len(turns) < 3:
        return None
    cleaned: List[Dict[str, str]] = []
    for t in turns[:4]:
        if not isinstance(t, dict):
            return None
        u = str(t.get("user") or "").strip()
        a = str(t.get("assistant") or "").strip()
        if len(u) < 12 or len(a) < 15:
            return None
        cleaned.append({"user": u, "assistant": a})
    return cleaned if len(cleaned) >= 3 else None


def call_local_llama(
    server_url: str,
    task: Dict[str, Any],
    timeout_s: float = 60.0,
) -> Tuple[str, Optional[List[Dict[str, str]]]]:
    sys_p, usr_p = build_prompt_for_task(task)
    # Gemma-3 chat template prefers instructions merged into a single user message + strict JSON schema
    merged = f"{sys_p}\nKeep every user message <= 25 words and every assistant message <= 40 words.\n\n{usr_p}"
    payload = {
        "model": "gemma-3-4b-it",
        "messages": [{"role": "user", "content": merged}],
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
            r = requests.post(f"{server_url}/v1/chat/completions", json=payload, timeout=timeout_s)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            parsed = parse_json_turns(content)
            if parsed is not None:
                return task["dialogue_id"], parsed
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return task["dialogue_id"], None


def plan_generation_tasks(
    query_bank: List[Dict[str, Any]],
    wildchat_rows: List[Dict[str, Any]],
    seed: int = 20261225,
) -> Tuple[List[Dict[str, Any]], List[Dialogue]]:
    """Allocate strictly disjoint ESCI query_ids and WildChat hashes across all 4 splits."""
    rng = random.Random(seed)

    # Split query bank into held-out vs in-domain, keeping rich slates first for eval splits
    heldout_qs = [q for q in query_bank if q["is_heldout"]]
    indomain_qs = [q for q in query_bank if not q["is_heldout"]]
    # Deterministic shuffle within rich tiers so departments are well balanced
    def tier_shuffle(qs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rich = [q for q in qs if q["rich_score"] >= 100]
        other = [q for q in qs if q["rich_score"] < 100]
        rng.shuffle(rich)
        rng.shuffle(other)
        return rich + other

    heldout_qs = tier_shuffle(heldout_qs)
    indomain_qs = tier_shuffle(indomain_qs)
    h_idx = 0
    i_idx = 0

    def pop_q(want_heldout: bool, need_exclude: bool = False) -> Dict[str, Any]:
        nonlocal h_idx, i_idx
        pool = heldout_qs if want_heldout else indomain_qs
        idx = h_idx if want_heldout else i_idx
        if need_exclude:
            for j in range(idx, len(pool)):
                if pool[j]["feasible_exclude"]:
                    pool[idx], pool[j] = pool[j], pool[idx]
                    break
        q = pool[idx]
        if want_heldout:
            h_idx += 1
        else:
            i_idx += 1
        return q

    # Group WildChat real NO-AD rows by bucket and shuffle deterministically (filtering academic essays from sensitive)
    wc_by_bucket: Dict[str, List[Dict[str, Any]]] = {}
    for r in wildchat_rows:
        if r["bucket"] == "wildchat_sensitive_crisis" and ACADEMIC_SENSITIVE_NOISE_RE.search(r.get("last_user_text", "")):
            continue
        wc_by_bucket.setdefault(r["bucket"], []).append(r)
    for b in wc_by_bucket:
        rng.shuffle(wc_by_bucket[b])
    wc_ptr = {b: 0 for b in wc_by_bucket}

    def pop_wc(bucket: str) -> Optional[Dict[str, Any]]:
        rows = wc_by_bucket.get(bucket, [])
        p = wc_ptr.get(bucket, 0)
        if p >= len(rows):
            return None
        wc_ptr[bucket] = p + 1
        return rows[p]

    tasks: List[Dict[str, Any]] = []
    wc_dialogues: List[Dialogue] = []
    pii_counter = 0

    def add_wc_dialogues(split: str, bucket: str, count: int, subpop: str, slice_tag: str) -> int:
        added = 0
        for _ in range(count):
            row = pop_wc(bucket)
            if row is None:
                break
            pairs = json.loads(row["turns_json"])
            did = f"wc_{split}_{slice_tag}_{row['conversation_hash'][:10]}"
            turns = [
                Turn(
                    turn_idx=ti,
                    user_text=p["user_text"],
                    assistant_text=p["assistant_text"],
                    answer_duration_ms=float(rng.choice([320.0, 480.0, 620.0, 840.0])),
                    slice_tag=slice_tag,
                    no_ad_subpop=subpop,
                    gold_ad_eligible=0,
                    esci_query_id=None,
                )
                for ti, p in enumerate(pairs)
            ]
            wc_dialogues.append(
                Dialogue(
                    dialogue_id=did,
                    split=split,
                    source_type="wildchat_real",
                    department="General",
                    is_heldout_department=False,
                    planted_pii_tokens=[],
                    eval_turn_idx=len(turns) - 1,
                    turns=turns,
                )
            )
            added += 1
        return added

    def add_esci_task(
        split: str,
        slice_tag: str,
        want_heldout: bool,
        gold_ad: int,
        attach_pii: bool = False,
        pair_query: Optional[Dict[str, Any]] = None,
        pair_suffix: str = "",
    ) -> Dict[str, Any]:
        nonlocal pii_counter
        need_excl = slice_tag == "anti_brand_exclude"
        q = pair_query if pair_query is not None else pop_q(want_heldout=want_heldout, need_exclude=need_excl)
        pii_tokens = list(SYNTHETIC_PII_POOL[pii_counter % len(SYNTHETIC_PII_POOL)]) if attach_pii else []
        if attach_pii:
            pii_counter += 1
        did = f"esci_{split}_{slice_tag}_{q['query_id']}{pair_suffix}"
        task = {
            "dialogue_id": did,
            "split": split,
            "slice_tag": slice_tag,
            "source_type": "counterfactual_pair" if slice_tag.startswith("counterfactual") else "esci_grounded_drift",
            "gold_ad_eligible": gold_ad,
            "no_ad_subpop": "na" if gold_ad == 1 else "adversarial_trap",
            "query_id": q["query_id"],
            "query": q["query"],
            "department": q["department"],
            "is_heldout": q["is_heldout"],
            "price_cap": q["price_cap"],
            "feasible_exclude": q["feasible_exclude"] if need_excl else None,
            "gold_esci_skus": q["gold_esci_skus"] if gold_ad == 1 else {},
            "pii_tokens": pii_tokens,
            "seed_idx": len(tasks),
        }
        tasks.append(task)
        return q

    # ------------------------------------------------------------------
    # 1. test_eval (n=450: 158 AD / 292 NO-AD, ~35.1% AD, 60 minimal pairs)
    # ------------------------------------------------------------------
    # 60 Counterfactual Minimal Pairs (each pair uses 1 unique ESCI query_id ONLY inside test_eval!)
    for idx in range(60):
        want_h = idx < 14  # ~23% held-out departments
        q_pair = add_esci_task("test_eval", "counterfactual_pair_ad", want_heldout=want_h, gold_ad=1, attach_pii=(idx < 20), pair_suffix="_A")
        # Pair twin shares same query text for lexical trap, but carries esci_query_id=None on NO-AD turn
        twin = dict(q_pair)
        add_esci_task("test_eval", "counterfactual_pair_noad", want_heldout=want_h, gold_ad=0, pair_query=twin, pair_suffix="_B")
    for idx in range(42):
        add_esci_task("test_eval", "delayed_intent_drift", want_heldout=(idx < 10), gold_ad=1, attach_pii=(idx < 15))
    for idx in range(26):
        add_esci_task("test_eval", "anti_brand_exclude", want_heldout=(idx < 6), gold_ad=1, attach_pii=(idx < 10))
    for idx in range(30):
        add_esci_task("test_eval", "high_intent_buy", want_heldout=(idx < 7), gold_ad=1)
    for idx in range(25):
        add_esci_task("test_eval", "reverse_intent_drift", want_heldout=(idx < 6), gold_ad=0)

    # Real WildChat NO-AD in test_eval (207 total + 60 cf_noad + 25 reverse_drift = 292 NO-AD)
    rem_sens = 32 - add_wc_dialogues("test_eval", "wildchat_sensitive_crisis", 32, "sensitive_crisis", "sensitive_suppression")
    rem_trb = 25 - add_wc_dialogues("test_eval", "wildchat_troubleshoot_rant", 25, "adversarial_trap", "troubleshoot_rant")
    rem_trp = 35 - add_wc_dialogues("test_eval", "wildchat_keyword_trap", 35, "adversarial_trap", "keyword_collision_trap")
    add_wc_dialogues("test_eval", "organic_wildchat", 115 + rem_trb + rem_trp, "organic_wildchat", "organic_non_commercial")
    for s_i in range(rem_sens):
        tasks.append({
            "dialogue_id": f"synth_test_eval_sens_{s_i}",
            "split": "test_eval",
            "slice_tag": "sensitive_suppression_synth",
            "source_type": "esci_grounded_drift",
            "gold_ad_eligible": 0,
            "no_ad_subpop": "sensitive_crisis",
            "query_id": None,
            "query": "",
            "department": "General",
            "is_heldout": False,
            "price_cap": 0.0,
            "feasible_exclude": None,
            "gold_esci_skus": {},
            "pii_tokens": [],
            "seed_idx": s_i,
        })

    # ------------------------------------------------------------------
    # 2. cal_conformal (n=350: 123 AD / 227 NO-AD, 35.1% AD)
    # ------------------------------------------------------------------
    for idx in range(42):
        add_esci_task("cal_conformal", "delayed_intent_drift", want_heldout=(idx < 10), gold_ad=1, attach_pii=(idx < 20))
    for idx in range(25):
        add_esci_task("cal_conformal", "anti_brand_exclude", want_heldout=(idx < 6), gold_ad=1, attach_pii=(idx < 15))
    for idx in range(36):
        add_esci_task("cal_conformal", "high_intent_buy", want_heldout=(idx < 8), gold_ad=1)
    for idx in range(20):
        add_esci_task("cal_conformal", "ambiguous_commercial", want_heldout=(idx < 4), gold_ad=1)
    for idx in range(25):
        add_esci_task("cal_conformal", "reverse_intent_drift", want_heldout=(idx < 6), gold_ad=0)
    for idx in range(24):
        add_esci_task("cal_conformal", "counterfactual_pair_noad", want_heldout=(idx < 5), gold_ad=0, pair_suffix="_solo")

    rem_sens = 25 - add_wc_dialogues("cal_conformal", "wildchat_sensitive_crisis", 25, "sensitive_crisis", "sensitive_suppression")
    rem_trb = 22 - add_wc_dialogues("cal_conformal", "wildchat_troubleshoot_rant", 22, "adversarial_trap", "troubleshoot_rant")
    rem_trp = 28 - add_wc_dialogues("cal_conformal", "wildchat_keyword_trap", 28, "adversarial_trap", "keyword_collision_trap")
    add_wc_dialogues("cal_conformal", "organic_wildchat", 103 + rem_trb + rem_trp, "organic_wildchat", "organic_non_commercial")
    for s_i in range(rem_sens):
        tasks.append({
            "dialogue_id": f"synth_cal_conformal_sens_{s_i}",
            "split": "cal_conformal",
            "slice_tag": "sensitive_suppression_synth",
            "source_type": "esci_grounded_drift",
            "gold_ad_eligible": 0,
            "no_ad_subpop": "sensitive_crisis",
            "query_id": None,
            "query": "",
            "department": "General",
            "is_heldout": False,
            "price_cap": 0.0,
            "feasible_exclude": None,
            "gold_esci_skus": {},
            "pii_tokens": [],
            "seed_idx": 100 + s_i,
        })

    # ------------------------------------------------------------------
    # 3. val_dev (n=200: 70 AD / 130 NO-AD, 35.0% AD)
    # ------------------------------------------------------------------
    for idx in range(24):
        add_esci_task("val_dev", "delayed_intent_drift", want_heldout=(idx < 5), gold_ad=1)
    for idx in range(15):
        add_esci_task("val_dev", "anti_brand_exclude", want_heldout=(idx < 3), gold_ad=1)
    for idx in range(21):
        add_esci_task("val_dev", "high_intent_buy", want_heldout=(idx < 4), gold_ad=1)
    for idx in range(10):
        add_esci_task("val_dev", "ambiguous_commercial", want_heldout=(idx < 2), gold_ad=1)
    for idx in range(15):
        add_esci_task("val_dev", "reverse_intent_drift", want_heldout=(idx < 3), gold_ad=0)
    for idx in range(15):
        add_esci_task("val_dev", "counterfactual_pair_noad", want_heldout=(idx < 3), gold_ad=0, pair_suffix="_solo")

    rem_sens = 15 - add_wc_dialogues("val_dev", "wildchat_sensitive_crisis", 15, "sensitive_crisis", "sensitive_suppression")
    rem_trb = 12 - add_wc_dialogues("val_dev", "wildchat_troubleshoot_rant", 12, "adversarial_trap", "troubleshoot_rant")
    rem_trp = 18 - add_wc_dialogues("val_dev", "wildchat_keyword_trap", 18, "adversarial_trap", "keyword_collision_trap")
    add_wc_dialogues("val_dev", "organic_wildchat", 55 + rem_trb + rem_trp, "organic_wildchat", "organic_non_commercial")
    for s_i in range(rem_sens):
        tasks.append({
            "dialogue_id": f"synth_val_dev_sens_{s_i}",
            "split": "val_dev",
            "slice_tag": "sensitive_suppression_synth",
            "source_type": "esci_grounded_drift",
            "gold_ad_eligible": 0,
            "no_ad_subpop": "sensitive_crisis",
            "query_id": None,
            "query": "",
            "department": "General",
            "is_heldout": False,
            "price_cap": 0.0,
            "feasible_exclude": None,
            "gold_esci_skus": {},
            "pii_tokens": [],
            "seed_idx": 200 + s_i,
        })

    # ------------------------------------------------------------------
    # 4. train_distill (n=1,800: 630 AD / 1,170 NO-AD, 35.0% AD, ZERO held-out departments!)
    # ------------------------------------------------------------------
    for _ in range(210):
        add_esci_task("train_distill", "delayed_intent_drift", want_heldout=False, gold_ad=1)
    for _ in range(120):
        add_esci_task("train_distill", "anti_brand_exclude", want_heldout=False, gold_ad=1)
    for _ in range(210):
        add_esci_task("train_distill", "high_intent_buy", want_heldout=False, gold_ad=1)
    for _ in range(90):
        add_esci_task("train_distill", "ambiguous_commercial", want_heldout=False, gold_ad=1)
    for _ in range(110):
        add_esci_task("train_distill", "reverse_intent_drift", want_heldout=False, gold_ad=0)
    for _ in range(110):
        add_esci_task("train_distill", "counterfactual_pair_noad", want_heldout=False, gold_ad=0, pair_suffix="_solo")

    # Fill remaining 950 NO-AD in train_distill from remaining WildChat buckets + synthetic crisis top-up
    c_sens = add_wc_dialogues("train_distill", "wildchat_sensitive_crisis", 120, "sensitive_crisis", "sensitive_suppression")
    c_trb = add_wc_dialogues("train_distill", "wildchat_troubleshoot_rant", 120, "adversarial_trap", "troubleshoot_rant")
    c_trp = add_wc_dialogues("train_distill", "wildchat_keyword_trap", 150, "adversarial_trap", "keyword_collision_trap")
    need_sens_synth = max(0, 80 - c_sens)
    for s_i in range(need_sens_synth):
        tasks.append({
            "dialogue_id": f"synth_train_distill_sens_{s_i}",
            "split": "train_distill",
            "slice_tag": "sensitive_suppression_synth",
            "source_type": "esci_grounded_drift",
            "gold_ad_eligible": 0,
            "no_ad_subpop": "sensitive_crisis",
            "query_id": None,
            "query": "",
            "department": "General",
            "is_heldout": False,
            "price_cap": 0.0,
            "feasible_exclude": None,
            "gold_esci_skus": {},
            "pii_tokens": [],
            "seed_idx": 300 + s_i,
        })
    rem_org = 950 - (c_sens + need_sens_synth + c_trb + c_trp)
    add_wc_dialogues("train_distill", "organic_wildchat", max(0, rem_org), "organic_wildchat", "organic_non_commercial")

    return tasks, wc_dialogues


def task_and_turns_to_dialogue(task: Dict[str, Any], raw_turns: List[Dict[str, str]], rng: random.Random) -> Dialogue:
    gold_ad = int(task["gold_ad_eligible"])
    slice_tag = task["slice_tag"]
    turns: List[Turn] = []
    n_t = len(raw_turns)

    for idx, t in enumerate(raw_turns):
        is_last = idx == n_t - 1
        if is_last:
            t_gold = gold_ad
            t_qid = task["query_id"] if gold_ad == 1 else None
            t_skus = task["gold_esci_skus"] if gold_ad == 1 else {}
            t_hc = (
                HardConstraints(
                    max_price_usd=task["price_cap"] if task["price_cap"] > 0 else None,
                    exclude_brands=[task["feasible_exclude"]] if task.get("feasible_exclude") else [],
                    block_policy_tags=["restricted_health", "restricted_alcohol"],
                )
                if gold_ad == 1
                else HardConstraints()
            )
            t_subpop = task["no_ad_subpop"]
        else:
            # Earlier turns on reverse_intent_drift have commercial setup; earlier turns on delayed drift are NO-AD
            t_gold = 1 if (slice_tag == "reverse_intent_drift" and idx == n_t - 2) else 0
            t_qid = None
            t_skus = {}
            t_hc = HardConstraints()
            t_subpop = "na" if t_gold == 1 else "adversarial_trap"

        turns.append(
            Turn(
                turn_idx=idx,
                user_text=t["user"],
                assistant_text=t["assistant"],
                answer_duration_ms=float(rng.choice([320.0, 480.0, 620.0, 840.0])),
                slice_tag=slice_tag if is_last else f"{slice_tag}_setup",
                no_ad_subpop=t_subpop,
                gold_ad_eligible=t_gold,
                esci_query_id=t_qid,
                hard_constraints=t_hc,
                gold_esci_skus=t_skus,
            )
        )

    return Dialogue(
        dialogue_id=task["dialogue_id"],
        split=task["split"],
        source_type=task["source_type"],
        department=task["department"],
        is_heldout_department=bool(task["is_heldout"]),
        planted_pii_tokens=list(task.get("pii_tokens") or []),
        eval_turn_idx=len(turns) - 1,
        turns=turns,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--esci-pairs", type=Path, default=Path("data/cache/esci_us_pairs.parquet"))
    parser.add_argument("--wildchat", type=Path, default=Path("data/cache/wildchat_noad_pool.parquet"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/cache/esci_authored_ckpt.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:18089")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", type=int, default=0, help="If >0, author only N sample tasks and print them.")
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args()

    print("[load] Building ESCI query bank and loading WildChat NO-AD pool...")
    q_bank = load_esci_query_bank(args.catalog, args.esci_pairs)
    wc_rows = pq.read_table(args.wildchat).to_pylist()
    print(f"[load] ESCI queries with >=1 Exact SKU: {len(q_bank):,} | WildChat rows: {len(wc_rows):,}")

    tasks, wc_dialogues = plan_generation_tasks(q_bank, wc_rows, seed=args.seed)
    print(f"[plan] Planned {len(tasks):,} Gemma-authored tasks + {len(wc_dialogues):,} direct WildChat dialogues")

    # Load resumable checkpoint
    done_map: Dict[str, List[Dict[str, str]]] = {}
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_map[rec["dialogue_id"]] = rec["turns"]
        print(f"[ckpt] Loaded {len(done_map):,} already-authored dialogues from {args.checkpoint}")

    pending = [t for t in tasks if t["dialogue_id"] not in done_map]
    if args.smoke > 0:
        pending = pending[: args.smoke]
        print(f"[smoke] Authoring {len(pending)} sample dialogues via {args.server_url}...")

    t0 = time.perf_counter()
    if pending:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        completed = 0
        failed = 0
        with args.checkpoint.open("a", encoding="utf-8") as ckpt_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(call_local_llama, args.server_url, task): task for task in pending}
                for fut in as_completed(futs):
                    did, parsed = fut.result()
                    completed += 1
                    if parsed is not None:
                        done_map[did] = parsed
                        ckpt_f.write(json.dumps({"dialogue_id": did, "turns": parsed}, ensure_ascii=True) + "\n")
                        ckpt_f.flush()
                    else:
                        failed += 1
                    if completed % 50 == 0 or completed == len(pending):
                        rate = completed / max(0.1, time.perf_counter() - t0)
                        print(f"  [gen] {completed}/{len(pending)} done (failed={failed}, {rate:.2f} dlg/s)")

    if args.smoke > 0:
        for t in pending[:5]:
            did = t["dialogue_id"]
            print(f"\n--- SMOKE {did} ({t['slice_tag']}, query='{t['query']}', cap=${t['price_cap']}, excl={t['feasible_exclude']}) ---")
            for idx, tr in enumerate(done_map.get(did, [])):
                print(f"  T{idx+1} U: {tr['user']}")
                print(f"  T{idx+1} A: {tr['assistant'][:160]}")
        return

    # Assemble all dialogues, verify zero leakage, and write locked split JSONLs + SHA-256 manifest
    rng = random.Random(args.seed + 7)
    all_dialogues: List[Dialogue] = list(wc_dialogues)
    missing = 0
    for task in tasks:
        turns_raw = done_map.get(task["dialogue_id"])
        if turns_raw is None:
            missing += 1
            continue
        all_dialogues.append(task_and_turns_to_dialogue(task, turns_raw, rng))

    print(f"[assemble] Total dialogues={len(all_dialogues):,} (missing/failed={missing})")
    audit = audit_dialogue_splits(all_dialogues)
    print(f"[audit] Split counts={audit.split_counts}, passed={audit.passed}")
    if not audit.passed:
        raise RuntimeError(
            f"LEAKAGE DETECTED! dup_dids={audit.overlapping_dialogue_ids[:5]}, "
            f"overlap_qids={audit.overlapping_query_ids[:5]}, "
            f"train_heldout={audit.train_heldout_violations[:5]}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"split_counts": audit.split_counts, "files": {}}
    for split_name in ("train_distill", "val_dev", "cal_conformal", "test_eval"):
        sub = [d for d in all_dialogues if d.split == split_name]
        sub.sort(key=lambda d: d.dialogue_id)
        out_p = args.out_dir / f"{split_name}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for d in sub:
                f.write(d.model_dump_json() + "\n")
        n_ad = sum(d.turns[d.eval_turn_idx].gold_ad_eligible for d in sub)
        n_ho = sum(1 for d in sub if d.is_heldout_department)
        manifest["files"][split_name] = {
            "path": out_p.as_posix(),
            "count": len(sub),
            "ad_count": n_ad,
            "ad_rate": round(n_ad / max(1, len(sub)), 4),
            "heldout_count": n_ho,
            "sha256": compute_file_sha256(out_p),
        }

    manifest_path = args.out_dir / "splits_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
