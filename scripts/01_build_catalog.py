"""Build ConvAdCatalog by joining tasksource/esci (human E/S/C/I) with streamed Amazon-Reviews-2023 metadata.

Usage:
  python scripts/01_build_catalog.py --probe --max-mb-per-dept 25
  python scripts/01_build_catalog.py --full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
import yaml
from datasets import load_dataset


ESCI_LABEL_MAP = {
    "E": "E",
    "EXACT": "E",
    "S": "S",
    "SUBSTITUTE": "S",
    "C": "C",
    "COMPLEMENT": "C",
    "I": "I",
    "IRRELEVANT": "I",
}

PRICE_RE = re.compile(r"([0-9]+(?:\.[0-9]{1,2})?)")


def parse_price_usd(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) and 0.5 <= val <= 10000.0 else None
    text = str(raw).strip().replace(",", "")
    if not text or text.lower() in {"none", "null", "nan", "—", "-"}:
        return None
    match = PRICE_RE.search(text)
    if not match:
        return None
    val = float(match.group(1))
    return val if math.isfinite(val) and 0.5 <= val <= 10000.0 else None


def load_us_esci_index(
    dataset_name: str,
    cache_dir: Path,
    probe_only: bool = False,
) -> Tuple[Set[str], Path]:
    """Load US ESCI product_ids and persist compact US ESCI pairs Parquet for downstream dialogue building."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = cache_dir / ("esci_us_probe.parquet" if probe_only else "esci_us_pairs.parquet")
    ids_path = cache_dir / ("esci_us_ids_probe.txt" if probe_only else "esci_us_ids.txt")

    if ids_path.exists() and pairs_path.exists():
        us_ids = set(ids_path.read_text(encoding="utf-8").splitlines())
        print(f"[esci] Loaded cached {len(us_ids):,} US product_ids from {ids_path}")
        return us_ids, pairs_path

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"[esci] Loading {dataset_name} (token={'present' if token else 'anonymous'}, probe={probe_only})...")

    # Stream US rows to keep peak RAM modest
    splits = ["test"] if probe_only else ["train", "test"]
    us_ids: Set[str] = set()
    rows: List[Dict[str, Any]] = []
    max_rows = 250_000 if probe_only else 3_000_000

    for split_name in splits:
        ds = load_dataset(dataset_name, split=split_name, streaming=True, token=token)
        for row in ds:
            locale = str(row.get("product_locale", "")).lower()
            if locale != "us":
                continue
            pid = str(row.get("product_id", "")).strip()
            if not pid:
                continue
            raw_lbl = str(row.get("esci_label", "")).strip().upper()
            lbl = ESCI_LABEL_MAP.get(raw_lbl)
            if lbl is None:
                continue
            us_ids.add(pid)
            rows.append(
                {
                    "split_orig": split_name,
                    "query_id": int(row.get("query_id", 0)),
                    "query": str(row.get("query", "")).strip(),
                    "product_id": pid,
                    "esci_label": lbl,
                    "product_title": str(row.get("product_title", "") or "").strip(),
                    "product_brand": str(row.get("product_brand", "") or "").strip(),
                }
            )
            if len(rows) >= max_rows:
                break
        if len(rows) >= max_rows:
            break

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, pairs_path, compression="snappy")
    ids_path.write_text("\n".join(sorted(us_ids)), encoding="utf-8")
    print(f"[esci] Saved {len(rows):,} US pairs ({len(us_ids):,} unique ASINs) to {pairs_path}")
    return us_ids, pairs_path


def stream_department_matches(
    url: str,
    dept_name: str,
    heldout: bool,
    us_esci_ids: Set[str],
    target_skus: int,
    max_bytes: Optional[int],
    token: Optional[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream raw/meta_categories/*.jsonl over HTTP without storing 101 GB on disk."""
    headers = {"User-Agent": "convad-bench/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    matches: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    bytes_read = 0
    lines_seen = 0
    price_valid = 0
    cat_valid = 0
    t0 = time.perf_counter()

    for attempt in range(4):
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as resp:
                if resp.status_code == 429:
                    wait_s = 2 ** (attempt + 1)
                    print(f"  [{dept_name}] HTTP 429 rate-limited; backing off {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                for raw_line in resp.iter_lines(chunk_size=1 << 16):
                    if not raw_line:
                        continue
                    bytes_read += len(raw_line) + 1
                    lines_seen += 1
                    if max_bytes is not None and bytes_read > max_bytes:
                        break
                    try:
                        rec = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue

                    asin = str(rec.get("parent_asin") or rec.get("asin") or "").strip()
                    if not asin or asin in seen:
                        continue
                    price = parse_price_usd(rec.get("price"))
                    if price is None:
                        continue
                    price_valid += 1

                    cats = rec.get("categories") or []
                    main_cat = str(rec.get("main_category") or "").strip()
                    if not cats and not main_cat:
                        continue
                    cat_valid += 1

                    if asin not in us_esci_ids:
                        continue

                    title = str(rec.get("title") or "").strip()
                    if not title:
                        continue

                    details = rec.get("details") or {}
                    brand = ""
                    if isinstance(details, dict):
                        brand = str(details.get("Brand") or details.get("Manufacturer") or "").strip()
                    if not brand:
                        brand = str(rec.get("store") or "Unknown").strip()
                    if not brand:
                        brand = "Unknown"

                    cat_path = " > ".join(str(c) for c in cats) if cats else main_cat
                    avg_rating = rec.get("average_rating")
                    avg_rating_f = float(avg_rating) if isinstance(avg_rating, (int, float)) else 4.2
                    rating_num = int(rec.get("rating_number") or 0)

                    seen.add(asin)
                    matches.append(
                        {
                            "sku_id": asin,
                            "title": title,
                            "brand": brand,
                            "department": dept_name,
                            "category_path": cat_path,
                            "price_usd": round(price, 2),
                            "average_rating": round(avg_rating_f, 2),
                            "rating_number": rating_num,
                            "is_heldout_department": heldout,
                        }
                    )
                    if len(matches) >= target_skus:
                        break
            break
        except requests.RequestException as exc:
            wait_s = 2 ** (attempt + 1)
            print(f"  [{dept_name}] Stream error ({exc}); retrying in {wait_s}s...")
            time.sleep(wait_s)

    elapsed = time.perf_counter() - t0
    stats = {
        "department": dept_name,
        "heldout": heldout,
        "mb_streamed": round(bytes_read / (1024 * 1024), 2),
        "lines_seen": lines_seen,
        "price_valid": price_valid,
        "cat_valid": cat_valid,
        "esci_matches": len(matches),
        "elapsed_s": round(elapsed, 2),
    }
    return matches, stats


def enrich_auction_fields(rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Deterministically attach advertiser_id, CPC/CPM bids grounded in USD price, base_ctr, and text_card."""
    rng = np.random.default_rng(int(cfg["seed"]))
    sim = cfg["auction_sim"]
    cpc_share = float(sim["cpc_share"])
    cpc_med = float(sim["cpc_median_usd"])
    cpm_med = float(sim["cpm_median_usd"])

    enriched: List[Dict[str, Any]] = []
    for row in rows:
        brand_key = row["brand"].lower().strip() or row["sku_id"]
        adv_hash = hashlib.sha256(brand_key.encode("utf-8")).hexdigest()[:10]
        advertiser_id = f"ADV_{adv_hash}"

        is_cpc = bool(rng.random() < cpc_share)
        price = float(row["price_usd"])
        # Mild price elasticity so higher-ticket items tend to bid slightly higher while preserving median parity
        price_scale = float(np.clip((price / 40.0) ** 0.25, 0.55, 2.2))

        if is_cpc:
            bid_type = "CPC"
            bid_usd = round(float(np.clip(np.exp(rng.normal(np.log(cpc_med * price_scale), 0.35)), 0.15, 6.0)), 4)
        else:
            bid_type = "CPM"
            bid_usd = round(float(np.clip(np.exp(rng.normal(np.log(cpm_med * price_scale), 0.35)), 8.0, 220.0)), 2)

        rating = float(row["average_rating"] or 4.2)
        rating_boost = float(np.clip(0.85 + 0.08 * (rating - 3.5), 0.70, 1.25))
        base_ctr = round(float(np.clip(float(sim["base_ctr_default"]) * rating_boost, 0.025, 0.12)), 4)

        text_card = (
            f"{row['title']} | Price: ${price:.2f} | Brand: {row['brand']} | "
            f"Category: {row['category_path']} | Rating: {rating:.1f} ({row['rating_number']} reviews)"
        )

        rec = dict(row)
        rec.update(
            {
                "advertiser_id": advertiser_id,
                "bid_type": bid_type,
                "bid_usd": bid_usd,
                "base_ctr": base_ctr,
                "policy_tag": "ok",
                "text_card": text_card,
            }
        )
        enriched.append(rec)
    return enriched


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/catalog.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--probe", action="store_true", help="Fast Hour-1 yield probe across all 8 departments.")
    parser.add_argument("--max-mb-per-dept", type=float, default=20.0, help="Stream byte cap per dept in --probe mode.")
    parser.add_argument("--full-cap-mb", type=float, default=280.0, help="Max MB streamed per dept in --full mode.")
    parser.add_argument("--target-total-skus", type=int, default=9500, help="Target final catalog SKU count in --full mode.")
    parser.add_argument("--full", action="store_true", help="Build full 8K-10K dense-query catalog.parquet.")
    args = parser.parse_args()

    if not args.probe and not args.full:
        args.probe = True

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

    us_esci_ids, pairs_path = load_us_esci_index(
        dataset_name=cfg["esci_dataset"],
        cache_dir=args.out_dir / "cache",
        probe_only=args.probe,
    )

    all_matches: List[Dict[str, Any]] = []
    dept_stats: List[Dict[str, Any]] = []
    base_url = cfg["reviews_base_url"].rstrip("/")
    max_bytes = int((args.max_mb_per_dept if args.probe else args.full_cap_mb) * 1024 * 1024)

    for dept in cfg["departments"]:
        dept_name = dept["name"]
        url = f"{base_url}/{dept['file']}"
        # In --full mode oversample raw matches (up to 3x target) so DuckDB can select dense-query SKUs
        target = min(200, int(dept["target_skus"])) if args.probe else int(dept["target_skus"]) * 3
        print(
            f"[stream] {dept_name} -> raw_cap={target}, "
            f"cap_mb={args.max_mb_per_dept if args.probe else args.full_cap_mb}"
        )
        matches, stats = stream_department_matches(
            url=url,
            dept_name=dept_name,
            heldout=bool(dept["heldout"]),
            us_esci_ids=us_esci_ids,
            target_skus=target,
            max_bytes=max_bytes,
            token=token,
        )
        all_matches.extend(matches)
        dept_stats.append(stats)
        print(
            f"  -> matched {stats['esci_matches']} SKUs in {stats['mb_streamed']} MB "
            f"({stats['lines_seen']} lines, {stats['elapsed_s']}s)"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / ("catalog_probe_stats.json" if args.probe else "catalog_build_stats.json")
    report_path.write_text(json.dumps(dept_stats, indent=2), encoding="utf-8")

    # Deduplicate global SKUs across departments
    dedup: Dict[str, Dict[str, Any]] = {}
    for m in all_matches:
        dedup.setdefault(m["sku_id"], m)

    raw_rows = list(dedup.values())
    if args.full and len(raw_rows) > args.target_total_skus:
        # Use DuckDB to prioritize SKUs belonging to dense multi-candidate ESCI queries (both E and non-E)
        raw_tmp = args.out_dir / "cache" / "catalog_raw_pool.parquet"
        pq.write_table(pa.Table.from_pylist(raw_rows), raw_tmp, compression="snappy")
        con = duckdb.connect()
        ranked_ids = [
            r[0]
            for r in con.execute(
                f"""
                WITH q_density AS (
                    SELECT
                        p.query_id,
                        COUNT(DISTINCT p.product_id) AS q_skus,
                        SUM(CASE WHEN p.esci_label = 'E' THEN 1 ELSE 0 END) AS n_exact,
                        SUM(CASE WHEN p.esci_label IN ('S','C','I') THEN 1 ELSE 0 END) AS n_other
                    FROM read_parquet('{pairs_path.as_posix()}') p
                    SEMI JOIN read_parquet('{raw_tmp.as_posix()}') c
                      ON p.product_id = c.sku_id
                    GROUP BY p.query_id
                ),
                sku_scores AS (
                    SELECT
                        c.sku_id,
                        c.department,
                        MAX(CASE WHEN q.n_exact >= 1 AND q.n_other >= 1 THEN q.q_skus ELSE 0 END) AS best_dense_q,
                        COUNT(DISTINCT p.query_id) AS n_queries
                    FROM read_parquet('{raw_tmp.as_posix()}') c
                    LEFT JOIN read_parquet('{pairs_path.as_posix()}') p
                      ON c.sku_id = p.product_id
                    LEFT JOIN q_density q
                      ON p.query_id = q.query_id
                    GROUP BY c.sku_id, c.department
                ),
                dept_ranked AS (
                    SELECT
                        sku_id,
                        department,
                        ROW_NUMBER() OVER (
                            PARTITION BY department
                            ORDER BY best_dense_q DESC, n_queries DESC, sku_id ASC
                        ) AS dept_rn,
                        best_dense_q,
                        n_queries
                    FROM sku_scores
                )
                SELECT sku_id
                FROM dept_ranked
                ORDER BY (dept_rn <= 1250) DESC, best_dense_q DESC, n_queries DESC, sku_id ASC
                LIMIT {int(args.target_total_skus)}
                """
            ).fetchall()
        ]
        keep_set = set(ranked_ids)
        raw_rows = [r for r in raw_rows if r["sku_id"] in keep_set]
        print(f"[rank] Selected {len(raw_rows):,} dense-query SKUs from {len(dedup):,} raw pool")

    enriched = enrich_auction_fields(raw_rows, cfg)

    out_parquet = args.out_dir / ("catalog_probe.parquet" if args.probe else "catalog.parquet")
    if enriched:
        pq.write_table(pa.Table.from_pylist(enriched), out_parquet, compression="snappy")
        # DuckDB sanity check on ESCI join density and multi-candidate slates
        con = duckdb.connect()
        summary = con.execute(
            f"""
            WITH joined AS (
                SELECT c.sku_id, c.department, c.price_usd, p.query_id, p.esci_label
                FROM read_parquet('{out_parquet.as_posix()}') c
                JOIN read_parquet('{pairs_path.as_posix()}') p
                  ON c.sku_id = p.product_id
            ),
            q_slates AS (
                SELECT
                    query_id,
                    COUNT(DISTINCT sku_id) AS n_skus,
                    SUM(CASE WHEN esci_label = 'E' THEN 1 ELSE 0 END) AS n_e,
                    SUM(CASE WHEN esci_label IN ('S','C','I') THEN 1 ELSE 0 END) AS n_non_e
                FROM joined
                GROUP BY query_id
            )
            SELECT
                (SELECT COUNT(*) FROM read_parquet('{out_parquet.as_posix()}')) AS n_skus,
                (SELECT COUNT(*) FROM q_slates) AS n_queries,
                (SELECT COUNT(*) FROM joined) AS n_esci_pairs,
                (SELECT COUNT(*) FROM q_slates WHERE n_skus >= 4 AND n_e >= 1 AND n_non_e >= 1) AS n_rich_queries_4plus,
                (SELECT ROUND(MEDIAN(price_usd), 2) FROM read_parquet('{out_parquet.as_posix()}')) AS med_price_usd
            """
        ).fetchone()
        print(
            f"[done] Wrote {out_parquet} ({summary[0]:,} SKUs) | "
            f"Queries={summary[1]:,}, ESCI pairs={summary[2]:,}, "
            f"Rich slates (>=4 SKUs, E+non-E)={summary[3]:,}, median price=${summary[4]}"
        )
    else:
        print("[warn] Zero SKUs matched; check network or HF_TOKEN rate limits.")


if __name__ == "__main__":
    main()
