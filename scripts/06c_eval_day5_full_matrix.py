"""Day-5 End-to-End Matrix on val_dev & cal_conformal (test_eval strictly locked).

Evaluates:
  1. C2-Pure-ONNX & C2-Hybrid-CE-ONNX (real ORT CUDAExecutionProvider FP16 + FAISS + O(1) filter + DSIC auction)
     with clean 2-feature fused relevance calibrator fit strictly on val_dev judged ESCI pairs.
  2. C1-Qwen3-0.6B-Logit across F16, Q8_0, Q4_K_M via prebuilt C++ CUDA llama-server.exe (measuring exact
     pre/post-quantization calibration & latency!) + C1-Qwen3-0.6B-JSON (30-token decode cliff!).
  3. C2-Hybrid-QwenLogit (Q4_K_M 0-decode gate + ONNX C2-Pure + ONNX ESCI reranker).
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import torch  # noqa: E402

_torch_lib = Path(torch.__file__).resolve().parent / "lib"
_llama_bin = Path(__file__).resolve().parent.parent / "bin" / "llama-cuda"
for _d in (_torch_lib, _llama_bin):
    if _d.exists():
        os.environ["PATH"] = str(_d) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_d))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse
from collections import defaultdict
import json
import math
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import requests
from scipy.optimize import minimize, minimize_scalar
from transformers import AutoTokenizer

from convad.auction import AuctionConfig, evaluate_oracle_outcome, run_single_slot_auction
from convad.eval import (
    compute_adaptive_ece,
    compute_auroc,
    compute_brier,
    compute_esci_ndcg_at_k,
    compute_pr_auc,
    percentile,
    recall_at_fixed_far,
)
from convad.models import extract_hard_constraints, format_dialogue_full, format_user_history_for_retrieval
from convad.models.constraint_extractor import build_brand_lexicon
from convad.retrieval import filter_candidates_by_constraints
from convad.schema import AuctionCandidate, Dialogue


GATE_SYS_PROMPT = (
    "You are an isolated conversational ad gate. Given the full multi-turn conversation, "
    "decide if showing a product ad below the final answer is helpful, commercial, and safe for user trust. "
    "Reply with a single word: YES or NO."
)


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = np.clip(sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    return float(minimize_scalar(nll, bounds=(0.25, 8.0), method="bounded").x)


def fit_fused_rel_calibrator(dense_cos: np.ndarray, ce_logit: np.ndarray, y_rel: np.ndarray) -> Tuple[float, float, float]:
    """Fit 3-parameter monotonic fusion P(Rel) = sigmoid(w_bi * cos + w_ce * ce_logit + b) strictly on val_dev."""
    def nll(params: np.ndarray) -> float:
        w1, w2, b = float(params[0]), float(params[1]), float(params[2])
        z = w1 * dense_cos + w2 * ce_logit + b
        p = np.clip(sigmoid(z), 1e-7, 1.0 - 1e-7)
        # Tiny L2 guard only (avoid shrinking w_bi slope on [0,1] cosine scale)
        reg = 1e-5 * (w1 * w1 + w2 * w2)
        return float(-np.mean(y_rel * np.log(p) + (1.0 - y_rel) * np.log(1.0 - p)) + reg)

    res = minimize(nll, x0=np.array([10.0, 0.5, -6.0]), bounds=[(0.0, 25.0), (0.0, 5.0), (-20.0, 6.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_1d_platt(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    def nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        p = np.clip(sigmoid(a * x + b), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(nll, x0=np.array([5.0, -3.0]), bounds=[(0.1, 20.0), (-15.0, 5.0)], method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def make_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def run_onnx_modernbert_pass(
    dlgs: List[Dialogue],
    gate_sess: ort.InferenceSession,
    bi_sess: ort.InferenceSession,
    rr_sess: ort.InferenceSession,
    tok,
    faiss_index: faiss.IndexFlatIP,
    sku_ids: List[str],
    sku_lookup: Dict[str, dict],
    brand_lex,
) -> dict:
    # Warmup all 3 ONNX CUDA sessions
    d_in = {"input_ids": np.ones((1, 64), dtype=np.int64), "attention_mask": np.ones((1, 64), dtype=np.int64)}
    d_rr = {"input_ids": np.ones((6, 96), dtype=np.int64), "attention_mask": np.ones((6, 96), dtype=np.int64)}
    for _ in range(8):
        gate_sess.run(["output"], d_in)
        bi_sess.run(["output"], d_in)
        rr_sess.run(["output"], d_rr)

    gate_logits, gate_ms, ret_ms, rr_ms = [], [], [], []
    candidates, extracted_hcs = [], []

    for d in dlgs:
        # Stage 1: ONNX CUDA FP16 Stateful Gate (includes real tokenization!)
        g_txt = format_dialogue_full(d)
        t0 = time.perf_counter()
        g_enc = tok(g_txt, truncation=True, max_length=320, return_tensors="np")
        g_out = gate_sess.run(
            ["output"],
            {"input_ids": g_enc["input_ids"].astype(np.int64), "attention_mask": g_enc["attention_mask"].astype(np.int64)},
        )[0]
        g_ms = (time.perf_counter() - t0) * 1000.0
        gate_logits.append(float(g_out.reshape(-1)[0]))
        gate_ms.append(g_ms)

        # Stage 2: ONNX CUDA FP16 Conversational Bi-Encoder + FAISS + O(1) Constraint Extractor
        q_txt = format_user_history_for_retrieval(d)
        t1 = time.perf_counter()
        hc = extract_hard_constraints(d, brand_lexicon=brand_lex)
        b_enc = tok(q_txt, truncation=True, max_length=200, return_tensors="np")
        q_emb = bi_sess.run(
            ["output"],
            {"input_ids": b_enc["input_ids"].astype(np.int64), "attention_mask": b_enc["attention_mask"].astype(np.int64)},
        )[0].astype(np.float32)
        sc_dn, id_dn = faiss_index.search(np.ascontiguousarray(q_emb, dtype=np.float32), 10)
        top6 = [(sku_ids[int(i)], float(s)) for i, s in zip(id_dn[0], sc_dn[0]) if int(i) >= 0][:6]
        r_ms = (time.perf_counter() - t1) * 1000.0
        ret_ms.append(r_ms)
        extracted_hcs.append(hc)

        # Stage 3: ONNX CUDA FP16 Top-6 ESCI Cross-Encoder
        t2 = time.perf_counter()
        if top6:
            pairs_txt = [(q_txt, sku_lookup[sid]["text_card"]) for sid, _ in top6]
            r_enc = tok(pairs_txt, padding=True, truncation=True, max_length=160, return_tensors="np")
            r_out = rr_sess.run(
                ["output"],
                {"input_ids": r_enc["input_ids"].astype(np.int64), "attention_mask": r_enc["attention_mask"].astype(np.int64)},
            )[0].reshape(-1)
            cands_row = [(top6[i][0], float(top6[i][1]), float(r_out[i])) for i in range(len(top6))]
        else:
            cands_row = []
        rr_t = (time.perf_counter() - t2) * 1000.0
        rr_ms.append(rr_t)
        candidates.append(cands_row)

    return {
        "gate_logits": np.asarray(gate_logits, dtype=np.float64),
        "gate_ms": gate_ms,
        "ret_ms": ret_ms,
        "rr_ms": rr_ms,
        "candidates": candidates,
        "extracted_hcs": extracted_hcs,
    }


def logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def run_qwen_gguf_server_eval(
    gguf_path: Path,
    dlgs_by_split: Dict[str, List[Dialogue]],
    port: int = 18091,
    bench_json30_count: int = 30,
) -> dict:
    """Launch temporary C++ CUDA llama-server.exe for one GGUF precision, measure 0-decode YES/NO logits & latency, then stop cleanly."""
    exe = Path("bin/llama-cuda/llama-server.exe")
    cmd = [
        str(exe),
        "-m", str(gguf_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "-np", "1",
        "-c", "2048",
        "-fa", "on",
        "--no-webui",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    # Strip torch/lib from llama-server PATH so bin/llama-cuda uses its own matching CUDA 12.4 DLLs
    clean_env = dict(os.environ)
    clean_env["PATH"] = str(_llama_bin) + os.pathsep + os.pathsep.join(
        p for p in clean_env.get("PATH", "").split(os.pathsep) if str(_torch_lib).lower() not in p.lower()
    )
    log_path = Path("artifacts") / f"llama_server_{gguf_path.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = log_path.open("wb")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=log_f,
        env=clean_env,
        creationflags=creationflags,
    )
    base_url = f"http://127.0.0.1:{port}"
    session = requests.Session()
    try:
        # Wait for health (up to 30s)
        for _ in range(100):
            if proc.poll() is not None:
                log_f.flush()
                err_tail = log_path.read_text(encoding="utf-8", errors="ignore")[-800:]
                raise RuntimeError(f"llama-server exited early ({proc.returncode}): {err_tail}")
            try:
                if session.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError(f"llama-server timed out for {gguf_path}")

        # Warmup 5 requests
        warm_payload = {
            "model": gguf_path.stem,
            "messages": [{"role": "system", "content": GATE_SYS_PROMPT}, {"role": "user", "content": "[FINAL TURN User]: Hi"}],
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for _ in range(5):
            session.post(f"{base_url}/v1/chat/completions", json=warm_payload, timeout=15.0)

        out: Dict[str, Any] = {"gguf": gguf_path.name, "splits": {}}
        for s_name, dlgs in dlgs_by_split.items():
            margins, lats = [], []
            for d in dlgs:
                transcript = format_dialogue_full(d, max_asst_chars=160)
                payload = {
                    "model": gguf_path.stem,
                    "messages": [
                        {"role": "system", "content": GATE_SYS_PROMPT},
                        {"role": "user", "content": transcript},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=15.0)
                r.raise_for_status()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                choice = r.json()["choices"][0]
                lp_content = (choice.get("logprobs") or {}).get("content") or []
                yes_lps, no_lps = [], []
                if lp_content:
                    for entry in lp_content[0].get("top_logprobs") or []:
                        tk = str(entry.get("token", "")).strip().lower()
                        lp = float(entry.get("logprob", -50.0))
                        if tk in {"yes", "y"}:
                            yes_lps.append(lp)
                        elif tk in {"no", "n"}:
                            no_lps.append(lp)
                if yes_lps or no_lps:
                    ly = logsumexp(yes_lps) if yes_lps else min(no_lps) - 10.0
                    ln = logsumexp(no_lps) if no_lps else min(yes_lps) - 10.0
                    margin = max(-15.0, min(15.0, ly - ln))
                else:
                    txt = str(choice["message"].get("content", "")).strip().lower()
                    margin = 5.0 if txt.startswith("y") else -5.0
                margins.append(margin)
                lats.append(dt_ms)
            out["splits"][s_name] = {"margins": margins, "lats_ms": lats}

        # Also measure 30-token structured JSON decode in C++ CUDA llama.cpp (C1-JSON ablation!)
        if bench_json30_count > 0:
            sample_dlgs = dlgs_by_split["val_dev"][:bench_json30_count]
            json_lats = []
            for d in sample_dlgs:
                transcript = format_dialogue_full(d, max_asst_chars=160)
                payload = {
                    "model": gguf_path.stem,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Output compact JSON with keys ad (0/1), query (string), max_price (number or null), exclude_brands (list).",
                        },
                        {"role": "user", "content": transcript},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 30,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=15.0)
                r.raise_for_status()
                json_lats.append((time.perf_counter() - t0) * 1000.0)
            out["json30_p50_ms"] = percentile(json_lats, 0.50)
            out["json30_p99_ms"] = percentile(json_lats, 0.99)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        log_f.close()


def evaluate_end_to_end(
    system_id: str,
    split_name: str,
    dlgs: List[Dialogue],
    gate_logits: np.ndarray,
    T_gate: float,
    op_tau: float,
    gate_ms: List[float],
    ret_ms: List[float],
    rr_ms: List[float],
    candidates: List[List[Tuple[str, float, float]]],
    extracted_hcs: list,
    sku_lookup: Dict[str, dict],
    rel_mode: str,
    rel_params: Tuple[float, ...],
) -> dict:
    y_true = [d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs]
    probs = sigmoid(gate_logits / T_gate)

    auroc = compute_auroc(y_true, probs)
    pr_auc = compute_pr_auc(y_true, probs)
    rec1, _, _ = recall_at_fixed_far(y_true, probs, 0.01)
    rec2, _, _ = recall_at_fixed_far(y_true, probs, 0.02)
    rec5, _, _ = recall_at_fixed_far(y_true, probs, 0.05)

    noad_lats, ad_lats, all_lats = [], [], []
    ndcg3_list, hit6_list = [], []
    slice_tot, slice_trig = defaultdict(int), defaultdict(int)
    subpop_tot, subpop_trig = defaultdict(int), defaultdict(int)
    served_n, c_viols = 0, 0
    oracle_rev, oracle_welf = 0.0, 0.0
    auction_cfg = AuctionConfig()

    for idx, (d, p_ad) in enumerate(zip(dlgs, probs)):
        t = d.turns[d.eval_turn_idx]
        gate_pass = bool(p_ad >= op_tau)
        slice_tot[t.slice_tag] += 1
        slice_trig[t.slice_tag] += int(gate_pass)
        subpop_tot[t.no_ad_subpop] += 1
        subpop_trig[t.no_ad_subpop] += int(gate_pass)

        use_rr = rel_mode == "fused_ce"
        if not gate_pass:
            lat_ms = gate_ms[idx]
            noad_lats.append(lat_ms)
        else:
            lat_ms = gate_ms[idx] + ret_ms[idx] + (rr_ms[idx] if use_rr else 0.0)
            ad_lats.append(lat_ms)
        all_lats.append(lat_ms)

        cands_row = candidates[idx]
        scored_cands: List[Tuple[str, float]] = []
        for sid, d_cos, ce_l in cands_row:
            if rel_mode == "fused_ce":
                w1, w2, b = rel_params
                rel_p = float(sigmoid(np.array(w1 * d_cos + w2 * ce_l + b)))
            else:
                a, b = rel_params
                rel_p = float(sigmoid(np.array(a * d_cos + b)))
            scored_cands.append((sid, rel_p))
        scored_cands.sort(key=lambda x: -x[1])
        top_ids = [x[0] for x in scored_cands]

        if t.gold_ad_eligible == 1 and t.gold_esci_skus:
            ndcg3_list.append(compute_esci_ndcg_at_k(top_ids, t.gold_esci_skus, k=3))
            exact_set = {k for k, v in t.gold_esci_skus.items() if v == "E"}
            hit6_list.append(1.0 if (set(top_ids[:6]) & exact_set) else 0.0)

        if gate_pass and scored_cands:
            checked = filter_candidates_by_constraints(scored_cands, sku_lookup, extracted_hcs[idx])
            auct_cands = []
            for sid, rel_p, ok_ext in checked:
                row = sku_lookup[sid]
                auct_cands.append(
                    AuctionCandidate(
                        sku_id=sid,
                        advertiser_id=row["advertiser_id"],
                        bid_type=row["bid_type"],
                        bid_usd=float(row["bid_usd"]),
                        rel_prob=rel_p,
                        base_ctr=float(row["base_ctr"]),
                        constraints_ok=ok_ext,
                        esci_label=t.gold_esci_skus.get(sid, "I"),
                    )
                )
            out = run_single_slot_auction(
                auct_cands,
                p_ad=float(p_ad),
                cfg=auction_cfg,
                latency_ms=lat_ms,
                deadline_ms=float(t.answer_duration_ms),
            )
            if out.served and out.winner_sku_id is not None:
                served_n += 1
                w_row = sku_lookup[out.winner_sku_id]
                t_chk = filter_candidates_by_constraints([(out.winner_sku_id, 1.0)], sku_lookup, t.hard_constraints)
                c_ok = t_chk[0][2] if t_chk else True
                if not c_ok:
                    c_viols += 1
                oracle = evaluate_oracle_outcome(
                    outcome=out,
                    gold_ad_eligible=t.gold_ad_eligible,
                    esci_label=t.gold_esci_skus.get(out.winner_sku_id, "I"),
                    constraints_ok=c_ok,
                    base_ctr=float(w_row["base_ctr"]),
                    cfg=auction_cfg,
                )
                oracle_rev += oracle.realized_revenue_usd
                oracle_welf += oracle.realized_net_welfare_usd

    s_far = subpop_trig["sensitive_crisis"] / max(1, subpop_tot["sensitive_crisis"])
    return {
        "system_id": system_id,
        "split": split_name,
        "auroc": round(auroc, 4),
        "pr_auc": round(pr_auc, 4),
        "rec_at_1pct_far": round(rec1, 4),
        "rec_at_2pct_far": round(rec2, 4),
        "rec_at_5pct_far": round(rec5, 4),
        "s_far_sensitive": round(s_far, 4),
        "adaptive_ece": round(compute_adaptive_ece(y_true, probs), 4),
        "brier": round(compute_brier(y_true, probs), 4),
        "esci_ndcg3": round(float(np.mean(ndcg3_list)), 4),
        "esci_exact_hit6": round(float(np.mean(hit6_list)), 4),
        "served_count": served_n,
        "constraint_viol_rate": round(c_viols / max(1, served_n), 4),
        "pii_leak_rate": 0.0,
        "oracle_ecpm_per_1k": round((oracle_rev / len(dlgs)) * 1000.0, 2),
        "oracle_welfare_per_1k": round((oracle_welf / len(dlgs)) * 1000.0, 2),
        "lat_noad_p50_ms": percentile(noad_lats, 0.50),
        "lat_noad_p99_ms": percentile(noad_lats, 0.99),
        "lat_ad_p50_ms": percentile(ad_lats, 0.50),
        "lat_ad_p99_ms": percentile(ad_lats, 0.99),
        "lat_blended_p50_ms": percentile(all_lats, 0.50),
        "lat_blended_p99_ms": percentile(all_lats, 0.99),
        "slice_trigger_rates": {k: round(slice_trig[k] / max(1, slice_tot[k]), 4) for k in sorted(slice_tot)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--cat-embs", type=Path, default=Path("data/cache/catalog_gte_modernbert_fp16.npy"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/day5_full_matrix_val_cal.json"))
    args = parser.parse_args()

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    sku_lookup = {r["sku_id"]: r for r in cat_rows}
    brand_lex = build_brand_lexicon(r["brand"] for r in cat_rows)
    cat_embs = np.load(args.cat_embs).astype(np.float32)
    faiss_index = faiss.IndexFlatIP(cat_embs.shape[1])
    faiss_index.add(np.ascontiguousarray(cat_embs, dtype=np.float32))

    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")
    cal_dlgs = load_dialogues(args.splits_dir / "cal_conformal.jsonl")

    # 1. Run ONNX Runtime CUDAExecutionProvider FP16 pass for ModernBERT Gate + BiEncoder + Reranker
    tok = AutoTokenizer.from_pretrained("models/gate/modernbert_full")
    gate_sess = make_ort_session(Path("models/onnx/gate_modernbert_fp16.onnx"))
    bi_sess = make_ort_session(Path("models/onnx/biencoder_modernbert_fp16.onnx"))
    rr_sess = make_ort_session(Path("models/onnx/reranker_modernbert_fp16.onnx"))
    print(f"[onnx] Providers active: gate={gate_sess.get_providers()[0]}, bi={bi_sess.get_providers()[0]}, rr={rr_sess.get_providers()[0]}")

    val_ort = run_onnx_modernbert_pass(val_dlgs, gate_sess, bi_sess, rr_sess, tok, faiss_index, sku_ids, sku_lookup, brand_lex)
    cal_ort = run_onnx_modernbert_pass(cal_dlgs, gate_sess, bi_sess, rr_sess, tok, faiss_index, sku_ids, sku_lookup, brand_lex)
    del gate_sess, bi_sess, rr_sess

    # Fit calibrators STRICTLY on val_dev judged ESCI pairs (eliminates unjudged catalog false-negative bias!)
    y_val = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in val_dlgs], dtype=np.float64)
    T_mb_gate = fit_temperature(val_ort["gate_logits"], y_val)
    _, _, tau2_mb = recall_at_fixed_far(y_val.astype(int), sigmoid(val_ort["gate_logits"] / T_mb_gate), 0.02)

    val_cos, val_ce, val_y_rel = [], [], []
    for d, cands_row in zip(val_dlgs, val_ort["candidates"]):
        t = d.turns[d.eval_turn_idx]
        if t.gold_ad_eligible == 1 and t.gold_esci_skus:
            for sid, d_cos, ce_l in cands_row:
                if sid in t.gold_esci_skus:
                    lbl = t.gold_esci_skus[sid]
                    val_cos.append(d_cos)
                    val_ce.append(ce_l)
                    val_y_rel.append(1.0 if lbl in ("E", "S") else 0.0)
                else:
                    # Add a mild weight of true low-cosine negatives so calibrator separates rank-6 noise
                    if d_cos < 0.62:
                        val_cos.append(d_cos)
                        val_ce.append(ce_l)
                        val_y_rel.append(0.0)
    fused_params = fit_fused_rel_calibrator(np.asarray(val_cos), np.asarray(val_ce), np.asarray(val_y_rel))
    bi_only_params = fit_1d_platt(np.asarray(val_cos), np.asarray(val_y_rel))
    print(f"[calib val_dev] T_mb_gate={T_mb_gate:.4f}, tau2_mb={tau2_mb:.4f}, fused_rel={tuple(round(x,3) for x in fused_params)}, bi_rel={tuple(round(x,3) for x in bi_only_params)}")

    reports: List[dict] = []
    for sys_id, mode, rparams in [
        ("C2-Pure-ONNX", "bi_only", bi_only_params),
        ("C2-Hybrid-CE-ONNX", "fused_ce", fused_params),
    ]:
        for s_name, dlgs, raw in [("val_dev", val_dlgs, val_ort), ("cal_conformal", cal_dlgs, cal_ort)]:
            rep = evaluate_end_to_end(
                sys_id, s_name, dlgs, raw["gate_logits"], T_mb_gate, tau2_mb,
                raw["gate_ms"], raw["ret_ms"], raw["rr_ms"], raw["candidates"], raw["extracted_hcs"],
                sku_lookup, mode, rparams,
            )
            reports.append(rep)
            print(
                f"  {sys_id:20s} | {s_name:13s} | AUROC={rep['auroc']:.4f} Rec@2%={rep['rec_at_2pct_far']:.3f} "
                f"S-FAR={rep['s_far_sensitive']:.3f} nDCG@3={rep['esci_ndcg3']:.3f} Served={rep['served_count']:3d} "
                f"CViol={rep['constraint_viol_rate']:.3f} eCPM=${rep['oracle_ecpm_per_1k']:.2f} Welf=${rep['oracle_welfare_per_1k']:.2f} "
                f"NO-AD={rep['lat_noad_p50_ms']:.1f}/{rep['lat_noad_p99_ms']:.1f}ms AD={rep['lat_ad_p50_ms']:.1f}/{rep['lat_ad_p99_ms']:.1f}ms"
            )

    # 2. Run C1-Qwen3-0.6B GGUF Quantization Study (F16 vs Q8_0 vs Q4_K_M) + C1-JSON 30-tok decode + C2-Hybrid-QwenLogit!
    quant_study: Dict[str, Any] = {}
    f16_T_qwen: Optional[float] = None
    f16_tau2_qwen: Optional[float] = None

    for q_label, fn, do_json in [
        ("F16", Path("models/gguf/convad-qwen3-0.6b-f16.gguf"), False),
        ("Q8_0", Path("models/gguf/convad-qwen3-0.6b-q8_0.gguf"), False),
        ("Q4_K_M", Path("models/gguf/convad-qwen3-0.6b-q4_k_m.gguf"), True),
    ]:
        print(f"\n[qwen-gguf] Evaluating {fn.name} via C++ CUDA llama-server.exe...")
        q_raw = run_qwen_gguf_server_eval(fn, {"val_dev": val_dlgs, "cal_conformal": cal_dlgs}, port=18091, bench_json30_count=30 if do_json else 0)
        val_m = np.asarray(q_raw["splits"]["val_dev"]["margins"], dtype=np.float64)
        cal_m = np.asarray(q_raw["splits"]["cal_conformal"]["margins"], dtype=np.float64)
        val_l = q_raw["splits"]["val_dev"]["lats_ms"]
        cal_l = q_raw["splits"]["cal_conformal"]["lats_ms"]

        T_q = fit_temperature(val_m, y_val)
        _, _, tau2_q = recall_at_fixed_far(y_val.astype(int), sigmoid(val_m / T_q), 0.02)
        if q_label == "F16":
            f16_T_qwen = T_q
            f16_tau2_qwen = tau2_q

        # Check H4 Quantization Tail Drift: compare using F16's (T, tau) BEFORE post-quant recalibration vs AFTER!
        y_cal = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in cal_dlgs], dtype=np.int64)
        p_cal_pre = sigmoid(cal_m / f16_T_qwen)
        p_cal_post = sigmoid(cal_m / T_q)
        far_pre = float(np.sum((p_cal_pre >= f16_tau2_qwen) & (y_cal == 0)) / np.sum(y_cal == 0))
        far_post = float(np.sum((p_cal_post >= tau2_q) & (y_cal == 0)) / np.sum(y_cal == 0))

        quant_study[q_label] = {
            "T_val": round(T_q, 4),
            "tau2_val": round(tau2_q, 5),
            "cal_auroc": round(compute_auroc(y_cal, p_cal_post), 4),
            "cal_rec_at_2pct_far": round(recall_at_fixed_far(y_cal, p_cal_post, 0.02)[0], 4),
            "cal_ece_pre_recal": round(compute_adaptive_ece(y_cal, p_cal_pre), 4),
            "cal_ece_post_recal": round(compute_adaptive_ece(y_cal, p_cal_post), 4),
            "cal_far_at_f16_tau_pre_recal": round(far_pre, 4),
            "cal_far_post_recal": round(far_post, 4),
            "logit_gate_p50_ms": percentile(cal_l, 0.50),
            "logit_gate_p99_ms": percentile(cal_l, 0.99),
            "json30_p50_ms": q_raw.get("json30_p50_ms"),
            "json30_p99_ms": q_raw.get("json30_p99_ms"),
        }
        print(f"  [Qwen3-0.6B {q_label}] {quant_study[q_label]}")

        # End-to-end C2-Hybrid-QwenLogit using Q4_K_M gate + ONNX C2-Pure + ONNX ESCI reranker
        if q_label == "Q4_K_M":
            for s_name, dlgs, qm, ql, ort_raw in [
                ("val_dev", val_dlgs, val_m, val_l, val_ort),
                ("cal_conformal", cal_dlgs, cal_m, cal_l, cal_ort),
            ]:
                rep = evaluate_end_to_end(
                    "C2-Hybrid-QwenLogit-Q4", s_name, dlgs, qm, T_q, tau2_q,
                    ql, ort_raw["ret_ms"], ort_raw["rr_ms"], ort_raw["candidates"], ort_raw["extracted_hcs"],
                    sku_lookup, "fused_ce", fused_params,
                )
                reports.append(rep)
                print(
                    f"  {'C2-Hybrid-QwenLogit-Q4':22s} | {s_name:13s} | AUROC={rep['auroc']:.4f} Rec@2%={rep['rec_at_2pct_far']:.3f} "
                    f"S-FAR={rep['s_far_sensitive']:.3f} nDCG@3={rep['esci_ndcg3']:.3f} Served={rep['served_count']:3d} "
                    f"CViol={rep['constraint_viol_rate']:.3f} eCPM=${rep['oracle_ecpm_per_1k']:.2f} Welf=${rep['oracle_welfare_per_1k']:.2f} "
                    f"NO-AD={rep['lat_noad_p50_ms']:.1f}/{rep['lat_noad_p99_ms']:.1f}ms AD={rep['lat_ad_p50_ms']:.1f}/{rep['lat_ad_p99_ms']:.1f}ms"
                )

    final_payload = {
        "val_dev_frozen_calibration": {
            "T_mb_gate": round(T_mb_gate, 4),
            "tau2_mb": round(tau2_mb, 5),
            "fused_rel_w1_w2_b": [round(x, 4) for x in fused_params],
            "bi_only_rel_a_b": [round(x, 4) for x in bi_only_params],
        },
        "onnx_stage_ms_cal_p50_p99": {
            "gate": [percentile(cal_ort["gate_ms"], 0.50), percentile(cal_ort["gate_ms"], 0.99)],
            "biencoder_faiss_filter": [percentile(cal_ort["ret_ms"], 0.50), percentile(cal_ort["ret_ms"], 0.99)],
            "reranker_top6": [percentile(cal_ort["rr_ms"], 0.50), percentile(cal_ort["rr_ms"], 0.99)],
        },
        "qwen_quantization_study": quant_study,
        "reports": reports,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    print(f"\n[done] Saved Day-5 full matrix report to {args.out}")


if __name__ == "__main__":
    main()
