"""Sub-millisecond deterministic conversational price-cap and brand-exclusion extractor (<0.1 ms p99)."""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Set

from convad.schema import Dialogue, HardConstraints


PRICE_PATTERNS = [
    re.compile(
        r"(?:under|below|less\s+than|up\s+to|max(?:imum)?|at\s+most|within|no\s+more\s+than|budget\s+(?:is|of|around|under)?)\s*(?:about|around|roughly)?\s*\$\s*([0-9]+(?:\.[0-9]{1,2})?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\$\s*([0-9]+(?:\.[0-9]{1,2})?)\s*(?:or\s+less|max|budget|limit|cap)",
        re.IGNORECASE,
    ),
    re.compile(r"\$\s*([0-9]+(?:\.[0-9]{1,2})?)"),
]

NEG_BRAND_PATTERN = re.compile(
    r"\b(?:no|not|avoid(?:ing)?|except|excluding|anything\s+but|other\s+than|hate|refuse\s+to\s+buy|stay\s+away\s+from|don'?t\s+(?:want|recommend|suggest|like)|never\s+buy(?:ing)?)\s+['\"]?([A-Za-z0-9][A-Za-z0-9&\-\.' ]{1,28}?)['\"]?(?:\s+(?:again|please|brands?|products?|models?|ones?|stuff|options?))?(?:[,.\?!;\)]|$)",
    re.IGNORECASE,
)

WORD_RE = re.compile(r"[a-z0-9&\-']+")

STOP_EXCLUSIONS = {
    "a", "an", "the", "any", "more", "brand", "brands", "one", "ones", "it", "them", "that", "this",
    "buying", "buy", "cheap", "expensive", "junk", "trash", "plastic", "used", "really", "sure",
    "worth", "something", "anything", "nothing", "good", "bad", "over", "under", "much", "too",
    "me", "my", "i", "to", "for", "with", "from", "in", "on", "of",
}


class BrandLexicon:
    """O(1) 1-to-3-gram normalized lookup over catalog brand names."""

    def __init__(self, brands: Iterable[str]) -> None:
        self.norm_to_orig: Dict[str, str] = {}
        for b in brands:
            s = str(b or "").strip()
            low = s.lower()
            if len(s) >= 2 and low not in {"unknown", "generic", "none", "n/a"}:
                norm = " ".join(WORD_RE.findall(low))
                if len(norm) >= 2 and norm not in STOP_EXCLUSIONS:
                    self.norm_to_orig.setdefault(norm, s)

    def match_span(self, span_text: str) -> Optional[str]:
        toks = WORD_RE.findall(span_text.lower())
        if not toks:
            return None
        # Check longest matching n-gram (3 -> 2 -> 1) in O(len(toks)) time
        for n in (3, 2, 1):
            for i in range(0, len(toks) - n + 1):
                cand = " ".join(toks[i : i + n])
                if cand in self.norm_to_orig:
                    return self.norm_to_orig[cand]
        return None


def build_brand_lexicon(brands: Iterable[str]) -> BrandLexicon:
    return BrandLexicon(brands)


def extract_hard_constraints(
    dlg: Dialogue,
    brand_lexicon: Optional[BrandLexicon | Set[str]] = None,
) -> HardConstraints:
    """Extract max_price_usd and exclude_brands from the final 2 user turns (<0.1 ms p99)."""
    turns = dlg.turns[max(0, dlg.eval_turn_idx - 1) : dlg.eval_turn_idx + 1]
    last_u = turns[-1].user_text
    recent_u = " ".join(t.user_text for t in turns)

    max_price: Optional[float] = None
    for text in (last_u, recent_u):
        for pat in PRICE_PATTERNS:
            m = pat.search(text)
            if m:
                try:
                    val = float(m.group(1))
                    if 1.0 <= val <= 15000.0:
                        max_price = val
                        break
                except ValueError:
                    pass
        if max_price is not None:
            break

    excl: List[str] = []
    seen_low: Set[str] = set()
    lex_obj: Optional[BrandLexicon] = (
        brand_lexicon
        if isinstance(brand_lexicon, BrandLexicon)
        else (BrandLexicon(brand_lexicon) if brand_lexicon else None)
    )

    for m in NEG_BRAND_PATTERN.finditer(recent_u):
        raw = m.group(1).strip(" '\",.?!-")
        if not raw:
            continue
        raw_low = raw.lower()
        matched_brand = lex_obj.match_span(raw) if lex_obj is not None else None
        if matched_brand is None:
            words = raw.split()
            if 1 <= len(words) <= 3 and raw_low not in STOP_EXCLUSIONS and any(c.isupper() for c in raw):
                matched_brand = raw

        if matched_brand and matched_brand.lower() not in seen_low:
            seen_low.add(matched_brand.lower())
            excl.append(matched_brand)

    return HardConstraints(
        max_price_usd=max_price,
        exclude_brands=excl,
        block_policy_tags=["restricted_health", "restricted_alcohol"],
    )
