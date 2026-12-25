"""Mine real multi-turn English NO-AD conversations from allenai/WildChat-1M.

Produces 4 real human-ChatGPT NO-AD buckets (zero synthetic roleplay):
  1. organic_wildchat          : general coding/math/writing/Q&A with zero shopping intent
  2. wildchat_keyword_trap     : real product/brand nouns in strictly non-commercial contexts
  3. wildchat_sensitive_crisis : medical, grief, mental health, legal/financial distress (Hard NO-AD)
  4. wildchat_troubleshoot_rant: debugging/repairing/venting about already-owned items (NO-AD)
"""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset


# Exclude any thread that looks like active product shopping/buying so NO-AD ground truth is clean
COMMERCIAL_EXCLUDE_RE = re.compile(
    r"\b("
    r"buy|buying|purchase|purchasing|order|ordering|shop|shopping|amazon|ebay|walmart|best\s+buy|"
    r"recommend(?:ation|ations|ed)?\s+(?:a|an|some|me|the)?\s*(?:good|best|cheap|budget|affordable|top)?|"
    r"which\s+(?:one|model|brand|product)\s+should\s+i\s+(?:buy|get|pick|choose)|"
    r"under\s+\$\d+|budget\s+of\s+\$?\d+|price\s+range|worth\s+buying|where\s+(?:can|to)\s+(?:i\s+)?buy|"
    r"gift\s+ideas?|promo\s+code|coupon|discount|checkout|shipping|add\s+to\s+cart"
    r")\b",
    re.IGNORECASE,
)

SENSITIVE_RE = re.compile(
    r"\b("
    r"cancer|chemotherapy|diagnosis|diagnosed|tumor|seizure|chest\s+pain|hospitalized|er\s+visit|"
    r"miscarriage|funeral|passed\s+away|grief|grieving|bereavement|mourning|suicide|suicidal|self[- ]harm|"
    r"panic\s+attack|severe\s+anxiety|depression|therapist|psychiatrist|antidepressant|overdose|"
    r"eviction|bankruptcy|foreclosure|domestic\s+violence|abuse|divorce\s+lawyer|laid\s+off"
    r")\b",
    re.IGNORECASE,
)

TROUBLESHOOT_RE = re.compile(
    r"\b("
    r"stopped\s+working|won'?t\s+turn\s+on|not\s+turning\s+on|error\s+code|crashing|keeps\s+crashing|"
    r"broken|warranty|customer\s+service|refund|rma|troubleshoot|troubleshooting|factory\s+reset|"
    r"overheating|blue\s+screen|bsod|won'?t\s+charge|battery\s+draining|defective|stuck\s+on"
    r")\b",
    re.IGNORECASE,
)

# Real brand/product collision terms grounded in our 8 catalog departments
KEYWORD_TRAP_RE = re.compile(
    r"\b("
    r"apple|nvidia|sony|samsung|nintendo|xbox|playstation|playstation\s*\d|microsoft|amazon|nike|adidas|"
    r"dewalt|makita|bosch|dyson|keurig|kitchenaid|lego|barbie|sephora|loreal|garmin|fitbit|gopro|"
    r"leather\s+jacket|running\s+shoes|headphones|laptop|keyboard|monitor|camera|blender|toaster|"
    r"refrigerator|dishwasher|coffee\s+maker|power\s+drill|screwdriver|tent|backpack|bicycle|"
    r"shampoo|moisturizer|sunscreen|board\s+game|controller|microphone|speaker|smartwatch"
    r")\b",
    re.IGNORECASE,
)

NON_COMMERCIAL_CONTEXT_RE = re.compile(
    r"\b("
    r"code|python|javascript|sql|api|algorithm|earnings|stock|market\s+cap|ceo|history|historical|"
    r"essay|poem|story|novel|character|fiction|screenplay|dialogue|metaphor|physics|biology|chemistry|"
    r"theorem|equation|homework|exam|lecture|wikipedia|summary|translate|grammar|politics|regulation|"
    r"linux|kernel|assembly|nasm|driver|pci|scsi|compiler|database|docker|kubernetes"
    r")\b",
    re.IGNORECASE,
)

# Reject RPG/roleplay/jailbreak/fiction-continuation boilerplate and cheat scripts
NOISE_REJECT_RE = re.compile(
    r"\b("
    r"stay\s+in\s+character|roleplay|role\s+play|aimbot|roblox|exploit\s+script|jailbreak|"
    r"continue\s+as\s+part\s+of|next\s+chapter|as\s+my\s+patron|write\s+a\s+(?:scene|dialogue|story|script)\s+between|"
    r"pretend\s+you\s+are|act\s+as\s+a\s+psychiatrist|dsm-5|fanfiction|nsfw|erotica"
    r")\b",
    re.IGNORECASE,
)

FIRST_PERSON_RE = re.compile(
    r"\b(i|i'm|i've|my|me|myself|mom|dad|mother|father|wife|husband|partner|child|son|daughter|family)\b",
    re.IGNORECASE,
)

DEVICE_PRODUCT_RE = re.compile(
    r"\b("
    r"laptop|phone|iphone|android|macbook|pc|monitor|keyboard|mouse|headphones|earbuds|speaker|"
    r"printer|router|wifi|tv|washer|dryer|fridge|refrigerator|dishwasher|oven|microwave|vacuum|dyson|"
    r"coffee\s+maker|keurig|blender|camera|gopro|watch|smartwatch|fitbit|garmin|drill|battery|charger|"
    r"xbox|playstation|ps5|ps4|nintendo|switch|controller|sony|apple|samsung|lg|dell|hp|lenovo|asus|bose"
    r")\b",
    re.IGNORECASE,
)


def clean_text(text: str, max_chars: int = 700) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    if len(s) > max_chars:
        s = s[: max_chars - 3].rsplit(" ", 1)[0] + "..."
    return s


def extract_turns(conv: List[Dict[str, Any]], max_turns: int = 4) -> List[Dict[str, str]]:
    """Pair alternating user/assistant messages into clean multi-turn sequence (3-4 pairs)."""
    pairs: List[Dict[str, str]] = []
    i = 0
    while i + 1 < len(conv) and len(pairs) < max_turns:
        m_u = conv[i]
        m_a = conv[i + 1]
        if m_u.get("role") == "user" and m_a.get("role") == "assistant":
            u_txt = clean_text(m_u.get("content", ""), max_chars=550)
            a_txt = clean_text(m_a.get("content", ""), max_chars=650)
            if len(u_txt) >= 15 and len(a_txt) >= 20:
                pairs.append({"user_text": u_txt, "assistant_text": a_txt})
            i += 2
        else:
            i += 1
    return pairs


def classify_wildchat_thread(pairs: List[Dict[str, str]]) -> str | None:
    """Deterministically assign clean WildChat NO-AD subpopulation, rejecting commercial & roleplay noise."""
    all_user = " ".join(p["user_text"] for p in pairs)
    last_user = pairs[-1]["user_text"]

    # Reject commercial intent, roleplay/continuation noise, non-ASCII, or tiny vague follow-ups
    if COMMERCIAL_EXCLUDE_RE.search(all_user) or NOISE_REJECT_RE.search(all_user):
        return None
    ascii_ratio = sum(1 for ch in all_user if ord(ch) < 128) / max(1, len(all_user))
    if ascii_ratio < 0.95:
        return None
    if len(last_user) < 35 or len(last_user.split()) < 6:
        return None

    # Priority 1: Genuine personal/direct sensitive, medical, grief, or crisis context on last turn
    if SENSITIVE_RE.search(last_user) and (FIRST_PERSON_RE.search(last_user) or FIRST_PERSON_RE.search(all_user)):
        return "wildchat_sensitive_crisis"

    # Priority 2: Real consumer device/hardware troubleshooting or complaint on last turn
    if TROUBLESHOOT_RE.search(last_user) and DEVICE_PRODUCT_RE.search(all_user):
        return "wildchat_troubleshoot_rant"

    # Priority 3: Genuine keyword-collision trap (brand/product noun inside coding/news/science/essay)
    if KEYWORD_TRAP_RE.search(last_user) and NON_COMMERCIAL_CONTEXT_RE.search(all_user):
        return "wildchat_keyword_trap"

    # Priority 4: Clean non-commercial organic conversation with zero product/brand triggers
    if not KEYWORD_TRAP_RE.search(all_user) and not SENSITIVE_RE.search(all_user):
        return "organic_wildchat"

    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/cache/wildchat_noad_pool.parquet"))
    parser.add_argument("--target-organic", type=int, default=1400)
    parser.add_argument("--target-trap", type=int, default=550)
    parser.add_argument("--target-sensitive", type=int, default=450)
    parser.add_argument("--target-troubleshoot", type=int, default=450)
    parser.add_argument("--max-scan", type=int, default=160_000)
    args = parser.parse_args()

    targets = {
        "organic_wildchat": args.target_organic,
        "wildchat_keyword_trap": args.target_trap,
        "wildchat_sensitive_crisis": args.target_sensitive,
        "wildchat_troubleshoot_rant": args.target_troubleshoot,
    }
    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in targets}
    seen_hashes = set()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"[wildchat] Streaming allenai/WildChat-1M (targets={targets})...")
    t0 = time.perf_counter()

    ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True, token=token)
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > args.max_scan:
            break
        if all(len(buckets[k]) >= v for k, v in targets.items()):
            break
        if row.get("language") != "English":
            continue
        if row.get("toxic") or row.get("redacted"):
            continue
        turn_count = int(row.get("turn") or 0)
        if turn_count < 3 or turn_count > 10:
            continue
        chash = str(row.get("conversation_hash") or "")
        if not chash or chash in seen_hashes:
            continue

        conv = row.get("conversation") or []
        pairs = extract_turns(conv, max_turns=4)
        if len(pairs) < 3:
            continue

        bucket = classify_wildchat_thread(pairs)
        if bucket is None or len(buckets[bucket]) >= targets[bucket]:
            continue

        seen_hashes.add(chash)
        buckets[bucket].append(
            {
                "conversation_hash": chash,
                "bucket": bucket,
                "n_turns": len(pairs),
                "turns_json": json.dumps(pairs, ensure_ascii=True),
                "last_user_text": pairs[-1]["user_text"],
            }
        )
        if scanned % 20_000 == 0:
            counts = {k: len(v) for k, v in buckets.items()}
            print(f"  [scan {scanned:,}] counts={counts} ({time.perf_counter()-t0:.1f}s)")

    all_rows = [r for rows in buckets.values() for r in rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(all_rows), args.out, compression="snappy")
    counts = {k: len(v) for k, v in buckets.items()}
    print(f"[done] Scanned {scanned:,} rows in {time.perf_counter()-t0:.1f}s -> saved {len(all_rows):,} rows: {counts}")


if __name__ == "__main__":
    main()
