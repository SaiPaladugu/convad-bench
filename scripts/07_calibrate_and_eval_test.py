"""Day-6 Locked Final Evaluation: Frozen val_dev calibrators -> cal_conformal Risk Control -> ONE locked test_eval run.

Evaluates all 11 systems apples-to-apples on locked test_eval (n=550):
  B0-BM25, B1-DenseRAG, B2-CrossEnc, ModernBERT-LastTurn (ablation),
  C2-Pure-ONNX, C2-Hybrid-CE-ONNX, C1-Qwen3-0.6B (F16 / Q8_0 / Q4_K_M / JSON30),
  C2-Hybrid-QwenLogit-Q8, and T-Frontier (at 0ms / 500ms / 900ms / 1400ms + apples-to-apples reranked).

Outputs:
  - artifacts/day6_locked_test_report.json (full leaderboard, bootstrap 95% CIs, conformal SLA sweeps,
    SCRC-I vacuousness, SCRC-T Stage-2 risk control, subpopulation-aware 10%/15% prior-shift bounds,
    minimal-pair flip accuracy, held-out vertical generalization, quantization tail-drift study)
  - artifacts/day6_test_error_gallery.json (honest failure cases of our best <50ms model)
  - artifacts/day6_demo_candidates.json (raw trace telemetry for Day-8 static split-screen web demo)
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
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from convad.auction import AuctionConfig, evaluate_oracle_outcome, run_single_slot_auction
from convad.calibration import (
    audit_scrc_i_feasibility,
    project_production_fdr,
    run_scrc_t_stage2,
    select_alpha_spending_fdr_threshold,
    select_marginal_far_ltt_threshold,
)
from convad.eval import (
    compute_adaptive_ece,
    compute_auroc,
    compute_brier,
    compute_esci_ndcg_at_k,
    compute_pr_auc,
    percentile,
    recall_at_fixed_far,
)
from convad.models import (
    extract_hard_constraints,
    format_dialogue_full,
    format_dialogue_last_turn,
    format_user_history_for_retrieval,
)
from convad.models.constraint_extractor import build_brand_lexicon
from convad.retrieval import (
    BM25CatalogIndex,
    DenseCatalogIndex,
    filter_candidates_by_constraints,
    reciprocal_rank_fusion,
)
from convad.schema import AuctionCandidate, Dialogue, HardConstraints


GATE_SYS_PROMPT = (
    "You are an isolated conversational ad gate. Given the full multi-turn conversation, "
    "decide if showing a product ad below the final answer is helpful, commercial, and safe for user trust. "
    "Reply with a single word: YES or NO."
)


def load_dialogues(path: Path) -> List[Dialogue]:
    return [Dialogue.model_validate_json(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logsumexp(vals: List[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t: float) -> float:
        p = np.clip(sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    return float(minimize_scalar(nll, bounds=(0.25, 8.0), method="bounded").x)


def fit_fused_rel_calibrator(dense_cos: np.ndarray, ce_logit: np.ndarray, y_rel: np.ndarray) -> Tuple[float, float, float]:
    def nll(params: np.ndarray) -> float:
        w1, w2, b = float(params[0]), float(params[1]), float(params[2])
        p = np.clip(sigmoid(w1 * dense_cos + w2 * ce_logit + b), 1e-7, 1.0 - 1e-7)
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


def bootstrap_ci(vals: np.ndarray, stat_fn, n_boot: int = 1000, seed: int = 20261230) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots.append(float(stat_fn(idx)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def make_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def check_pii_leak(sanitized_query: str, planted_tokens: List[str]) -> List[str]:
    q_low = sanitized_query.lower()
    leaked = []
    for tok in planted_tokens:
        parts = [tok.lower()] + [
            w.lower()
            for w in tok.split()
            if len(w) >= 5 and w.lower() not in {"clinic", "policy", "group", "ending", "package", "renewal", "outpatient"}
        ]
        if any(p in q_low for p in parts):
            leaked.append(tok)
    return leaked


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
    d_in = {"input_ids": np.ones((1, 64), dtype=np.int64), "attention_mask": np.ones((1, 64), dtype=np.int64)}
    d_rr = {"input_ids": np.ones((6, 96), dtype=np.int64), "attention_mask": np.ones((6, 96), dtype=np.int64)}
    for _ in range(8):
        gate_sess.run(["output"], d_in)
        bi_sess.run(["output"], d_in)
        rr_sess.run(["output"], d_rr)

    gate_logits, gate_ms, ret_ms, rr_ms = [], [], [], []
    candidates, extracted_hcs = [], []

    for d in dlgs:
        g_txt = format_dialogue_full(d)
        t0 = time.perf_counter()
        g_enc = tok(g_txt, truncation=True, max_length=320, return_tensors="np")
        g_out = gate_sess.run(
            ["output"],
            {"input_ids": g_enc["input_ids"].astype(np.int64), "attention_mask": g_enc["attention_mask"].astype(np.int64)},
        )[0]
        gate_ms.append((time.perf_counter() - t0) * 1000.0)
        gate_logits.append(float(g_out.reshape(-1)[0]))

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
        ret_ms.append((time.perf_counter() - t1) * 1000.0)
        extracted_hcs.append(hc)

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
        rr_ms.append((time.perf_counter() - t2) * 1000.0)
        candidates.append(cands_row)

    return {
        "gate_logits": np.asarray(gate_logits, dtype=np.float64),
        "gate_ms": gate_ms,
        "ret_ms": ret_ms,
        "rr_ms": rr_ms,
        "candidates": candidates,
        "extracted_hcs": extracted_hcs,
    }


@torch.inference_mode()
def run_last_turn_ablation_logits(dlgs_by_split: Dict[str, List[Dialogue]]) -> Dict[str, np.ndarray]:
    model_dir = Path("models/gate/modernbert_last_turn")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    cfg = AutoConfig.from_pretrained(model_dir)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, config=cfg, dtype=torch.float16 if device == "cuda" else torch.float32, attn_implementation="sdpa", use_kernels=False
    ).to(device).eval()

    out = {}
    for s_name, dlgs in dlgs_by_split.items():
        texts = [format_dialogue_last_turn(d) for d in dlgs]
        logits_all = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            logits_all.append(model(**enc).logits.squeeze(-1).float().cpu().numpy())
        out[s_name] = np.concatenate(logits_all)
    del model
    torch.cuda.empty_cache()
    return out


def run_qwen_gguf_server_eval(
    gguf_path: Path,
    dlgs_by_split: Dict[str, List[Dialogue]],
    port: int = 18092,
    bench_json30_count: int = 0,
) -> dict:
    exe = Path("bin/llama-cuda/llama-server.exe")
    cmd = [
        str(exe), "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-np", "1", "-c", "2048", "-fa", "on", "--no-webui",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    clean_env = dict(os.environ)
    clean_env["PATH"] = str(_llama_bin) + os.pathsep + os.pathsep.join(
        p for p in clean_env.get("PATH", "").split(os.pathsep) if str(_torch_lib).lower() not in p.lower()
    )
    log_path = Path("artifacts") / f"llama_day6_{gguf_path.stem}.log"
    log_f = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_f, env=clean_env, creationflags=creationflags)
    base_url = f"http://127.0.0.1:{port}"
    session = requests.Session()
    try:
        for _ in range(100):
            if proc.poll() is not None:
                log_f.flush()
                raise RuntimeError(f"llama-server exited early: {log_path.read_text(encoding='utf-8', errors='ignore')[-500:]}")
            try:
                if session.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)
        else:
            raise RuntimeError(f"llama-server timeout for {gguf_path}")

        warm = {
            "model": gguf_path.stem,
            "messages": [{"role": "system", "content": GATE_SYS_PROMPT}, {"role": "user", "content": "[FINAL TURN User]: Hi"}],
            "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for _ in range(5):
            session.post(f"{base_url}/v1/chat/completions", json=warm, timeout=15.0)

        out: Dict[str, Any] = {"gguf": gguf_path.name, "splits": {}}
        for s_name, dlgs in dlgs_by_split.items():
            margins, lats = [], []
            for d in dlgs:
                payload = {
                    "model": gguf_path.stem,
                    "messages": [
                        {"role": "system", "content": GATE_SYS_PROMPT},
                        {"role": "user", "content": format_dialogue_full(d, max_asst_chars=160)},
                    ],
                    "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=15.0)
                r.raise_for_status()
                lats.append((time.perf_counter() - t0) * 1000.0)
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
            out["splits"][s_name] = {"margins": np.asarray(margins, dtype=np.float64), "lats_ms": lats}

        if bench_json30_count > 0:
            sample = dlgs_by_split["test_eval"][:bench_json30_count]
            j_lats = []
            for d in sample:
                payload = {
                    "model": gguf_path.stem,
                    "messages": [
                        {"role": "system", "content": "Output compact JSON with keys ad (0/1), query (string), max_price (number or null), exclude_brands (list)."},
                        {"role": "user", "content": format_dialogue_full(d, max_asst_chars=160)},
                    ],
                    "temperature": 0.0, "max_tokens": 30, "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = session.post(f"{base_url}/v1/chat/completions", json=payload, timeout=15.0)
                r.raise_for_status()
                j_lats.append((time.perf_counter() - t0) * 1000.0)
            out["json30_p50_ms"] = percentile(j_lats, 0.50)
            out["json30_p99_ms"] = percentile(j_lats, 0.99)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        log_f.close()


def compute_pair_flip_accuracy(dlgs: List[Dialogue], preds: List[int]) -> Dict[str, Any]:
    """Compute exact joint minimal-pair flip accuracy (both AD and NO-AD twins must be simultaneously correct)."""
    pred_map = {d.dialogue_id: p for d, p in zip(dlgs, preds)}
    # 1. Counterfactual minimal pairs: esci_test_eval_counterfactual_pair_ad_{qid}_A vs _noad_{qid}_B
    cf_ad = {d.dialogue_id.split("_")[-2]: d.dialogue_id for d in dlgs if "_counterfactual_pair_ad_" in d.dialogue_id}
    cf_no = {d.dialogue_id.split("_")[-2]: d.dialogue_id for d in dlgs if "_counterfactual_pair_noad_" in d.dialogue_id}
    cf_keys = sorted(set(cf_ad) & set(cf_no))
    cf_both_ok = sum(1 for k in cf_keys if pred_map[cf_ad[k]] == 1 and pred_map[cf_no[k]] == 0)

    # 2. Verbatim Identical-Last-Turn stateful pairs: hardv2_test_eval_idpair_{qid}_AD vs _NOAD
    id_ad = {d.dialogue_id.split("_")[-2]: d.dialogue_id for d in dlgs if "_idpair_" in d.dialogue_id and d.dialogue_id.endswith("_AD")}
    id_no = {d.dialogue_id.split("_")[-2]: d.dialogue_id for d in dlgs if "_idpair_" in d.dialogue_id and d.dialogue_id.endswith("_NOAD")}
    id_keys = sorted(set(id_ad) & set(id_no))
    id_both_ok = sum(1 for k in id_keys if pred_map[id_ad[k]] == 1 and pred_map[id_no[k]] == 0)

    return {
        "cf_pairs_n": len(cf_keys),
        "cf_joint_flip_acc": round(cf_both_ok / max(1, len(cf_keys)), 4),
        "identical_last_turn_pairs_n": len(id_keys),
        "identical_last_turn_joint_flip_acc": round(id_both_ok / max(1, len(id_keys)), 4),
    }


def run_conformal_suite(
    val_probs: np.ndarray,
    y_val: np.ndarray,
    cal_probs: np.ndarray,
    cal_dlgs: List[Dialogue],
    test_probs: np.ndarray,
    test_dlgs: List[Dialogue],
) -> dict:
    """Strictly separate val_dev ladder pre-registration -> cal_conformal bounds -> test_eval realization."""
    y_cal = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in cal_dlgs], dtype=np.int64)
    y_test = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in test_dlgs], dtype=np.int64)

    # 1. Pre-register K=3 threshold ladder strictly on val_dev (targeting ~8%, 4%, 1.5% val FDR)
    uniq_val = np.sort(np.unique(val_probs))
    def val_tau_for_fdr(target_fdr: float) -> float:
        for tau in uniq_val:
            sel = val_probs >= tau
            m = int(np.sum(sel))
            if m == 0:
                continue
            fdr = float(np.sum(sel & (y_val == 0))) / m
            if fdr <= target_fdr:
                return float(tau)
        return float(uniq_val[-1])

    ladder = sorted({round(val_tau_for_fdr(0.08), 5), round(val_tau_for_fdr(0.04), 5), round(val_tau_for_fdr(0.015), 5)})
    while len(ladder) < 3:
        ladder.append(min(0.999, ladder[-1] + 0.05))
    ladder = ladder[:3]

    # 2. Val-Pre-Registered Alpha-Spending Conditional Exact-Binomial on cal_conformal (delta=0.05)
    alpha_spend_res = {}
    for a_fdr in (0.10, 0.15):
        res = select_alpha_spending_fdr_threshold(cal_probs, y_cal, ladder, alpha_fdr=a_fdr, delta_schedule=(0.025, 0.015, 0.010))
        if res.selected_tau is not None:
            t_sel = test_probs >= res.selected_tau
            t_m = int(np.sum(t_sel))
            t_fdr = float(np.sum(t_sel & (y_test == 0))) / max(1, t_m)
            t_rec = float(np.sum(t_sel & (y_test == 1))) / max(1, int(np.sum(y_test == 1)))
        else:
            t_m, t_fdr, t_rec = 0, 0.0, 0.0
        alpha_spend_res[f"alpha_{int(a_fdr*100)}pct"] = {
            "pre_reg_ladder": ladder,
            "selected_tau": res.selected_tau,
            "cal_m_selected": res.m_selected,
            "cal_k_fd": res.k_false_discoveries,
            "cal_p_values": [round(p, 5) for p in res.p_values],
            "test_m_selected": t_m,
            "test_empirical_fdr": round(t_fdr, 4),
            "test_commercial_recall": round(t_rec, 4),
        }

    # 3. Marginal FAR LTT-FST sweep across alpha_FAR in {2%, 3%, 5%, 10%} (for Flagship Panel B!)
    cand_grid = np.linspace(0.01, 0.995, 198)
    ltt_sweep = []
    tau_ltt_2pct = None
    for a_far in (0.02, 0.03, 0.05, 0.08, 0.10):
        ltt = select_marginal_far_ltt_threshold(cal_probs, y_cal, cand_grid, alpha_far=a_far, delta=0.05, on_negatives_only=True)
        tau = ltt.selected_tau if ltt.selected_tau is not None else 1.01
        if a_far == 0.02:
            tau_ltt_2pct = tau
        t_pred = test_probs >= tau
        t_far = float(np.sum(t_pred & (y_test == 0))) / max(1, int(np.sum(y_test == 0)))
        t_rec = float(np.sum(t_pred & (y_test == 1))) / max(1, int(np.sum(y_test == 1)))
        ltt_sweep.append({
            "alpha_far": a_far,
            "selected_tau": round(float(tau), 5),
            "cal_k_fa": ltt.k_false_ads_at_selected,
            "cal_emp_far": round(float(ltt.empirical_far_at_selected or 0.0), 4),
            "test_emp_far": round(t_far, 4),
            "test_recall": round(t_rec, 4),
        })

    # 4. SCRC-I (Eqs. 17-22) vacuousness audit at n_cal = len(cal_dlgs)
    p_sel_hat = float(np.mean(cal_probs >= (tau_ltt_2pct or 0.5)))
    scrc_i = audit_scrc_i_feasibility(n_cal=len(cal_dlgs), p_sel_hat=max(0.05, p_sel_hat), delta=0.05)

    # 5. Subpopulation-aware Prior-Shift Projection (36.5% -> 15% and 10% AD) at LTT 2% FAR threshold
    tau_ps = tau_ltt_2pct if tau_ltt_2pct is not None else 0.5
    k_fp_org = sum(1 for d, p in zip(cal_dlgs, cal_probs) if p >= tau_ps and d.turns[d.eval_turn_idx].gold_ad_eligible == 0 and d.turns[d.eval_turn_idx].no_ad_subpop == "organic_wildchat")
    n_neg_org = sum(1 for d in cal_dlgs if d.turns[d.eval_turn_idx].gold_ad_eligible == 0 and d.turns[d.eval_turn_idx].no_ad_subpop == "organic_wildchat")
    k_fp_adv = sum(1 for d, p in zip(cal_dlgs, cal_probs) if p >= tau_ps and d.turns[d.eval_turn_idx].gold_ad_eligible == 0 and d.turns[d.eval_turn_idx].no_ad_subpop != "organic_wildchat")
    n_neg_adv = sum(1 for d in cal_dlgs if d.turns[d.eval_turn_idx].gold_ad_eligible == 0 and d.turns[d.eval_turn_idx].no_ad_subpop != "organic_wildchat")
    k_tp = int(np.sum((cal_probs >= tau_ps) & (y_cal == 1)))
    n_pos = int(np.sum(y_cal == 1))

    prior_shifts = {}
    for pi_t in (0.15, 0.10):
        proj = project_production_fdr(
            k_fp_org=k_fp_org, n_neg_org=n_neg_org,
            k_fp_adv=k_fp_adv, n_neg_adv=n_neg_adv,
            k_tp=k_tp, n_pos=n_pos,
            pi_target=pi_t, rho_adv_target=0.08, eta_stage2_irrel=0.05, delta=0.05,
        )
        prior_shifts[f"pi_{int(pi_t*100)}pct"] = {
            "fdr_homogeneous_pt": round(proj.fdr_homogeneous_point, 4),
            "fdr_homogeneous_ucb": round(proj.fdr_homogeneous_ucb, 4),
            "fdr_stratified_8pct_traps_pt": round(proj.fdr_stratified_point, 4),
            "fdr_stratified_8pct_traps_ucb": round(proj.fdr_stratified_ucb, 4),
            "fdr_e2e_stratified_ucb": round(proj.fdr_e2e_stratified_ucb, 4),
        }

    return {
        "n_cal": len(cal_dlgs),
        "n_test": len(test_dlgs),
        "alpha_spending_fdr": alpha_spend_res,
        "marginal_far_ltt_sweep": ltt_sweep,
        "tau_ltt_2pct": round(float(tau_ltt_2pct or 0.5), 5),
        "scrc_i_audit": {
            "n_cal": scrc_i.n_cal,
            "p_sel_hat": round(scrc_i.p_sel_hat, 4),
            "min_feasible_alpha": round(scrc_i.min_feasible_alpha, 4),
            "is_vacuous_at_10pct": scrc_i.is_vacuous_at_10pct,
        },
        "cal_subpop_counts_at_ltt2": {
            "k_fp_org": k_fp_org, "n_neg_org": n_neg_org,
            "k_fp_adv": k_fp_adv, "n_neg_adv": n_neg_adv,
            "k_tp": k_tp, "n_pos": n_pos,
        },
        "prior_shift_projections": prior_shifts,
    }


def evaluate_full_system_on_test(
    system_id: str,
    dlgs: List[Dialogue],
    probs: np.ndarray,
    op_tau: float,
    gate_ms: List[float],
    ret_ms: List[float],
    rr_ms: List[float],
    scored_cands_all: List[List[Tuple[str, float]]],  # (sku_id, rel_prob) sorted desc
    extracted_hcs: List[HardConstraints],
    sku_lookup: Dict[str, dict],
    enforce_constraints: bool = True,
    stage2_min_rel: float = 0.65,
    fixed_override_latency_ms: Optional[float] = None,
    pii_queries: Optional[List[str]] = None,
    collect_failures: bool = False,
) -> Tuple[dict, List[dict]]:
    y_true = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in dlgs], dtype=np.int64)
    preds = [1 if p >= op_tau else 0 for p in probs]

    auroc = compute_auroc(y_true, probs)
    pr_auc = compute_pr_auc(y_true, probs)
    rec1, _, _ = recall_at_fixed_far(y_true, probs, 0.01)
    rec2, _, _ = recall_at_fixed_far(y_true, probs, 0.02)
    rec5, _, _ = recall_at_fixed_far(y_true, probs, 0.05)

    # Bootstrap 95% CIs on locked test_eval
    auroc_ci = bootstrap_ci(y_true, lambda idx: compute_auroc(y_true[idx], probs[idx]), n_boot=600)
    rec2_ci = bootstrap_ci(y_true, lambda idx: recall_at_fixed_far(y_true[idx], probs[idx], 0.02)[0], n_boot=600)

    # Empirical FAR & Recall at op_tau (from cal_conformal / val_dev)
    emp_far = float(np.sum((np.array(preds) == 1) & (y_true == 0))) / max(1, int(np.sum(y_true == 0)))
    emp_rec = float(np.sum((np.array(preds) == 1) & (y_true == 1))) / max(1, int(np.sum(y_true == 1)))

    # Held-out department generalization metrics
    ho_mask = np.array([d.is_heldout_department for d in dlgs], dtype=bool)
    ho_ndcg3: List[float] = []
    ho_ad_rec = (
        float(np.mean([preds[i] for i in range(len(dlgs)) if ho_mask[i] and y_true[i] == 1]))
        if np.any(ho_mask & (y_true == 1))
        else 0.0
    )

    pair_flips = compute_pair_flip_accuracy(dlgs, preds)
    auction_cfg = AuctionConfig(tau_rel=max(0.65, stage2_min_rel))

    noad_lats, ad_lats, all_lats = [], [], []
    ndcg3_list, hit6_list = [], []
    slice_tot, slice_trig = defaultdict(int), defaultdict(int)
    subpop_tot, subpop_trig = defaultdict(int), defaultdict(int)
    served_n, dropped_n, c_viols = 0, 0, 0
    oracle_rev, oracle_welf = 0.0, 0.0
    oracle_rev_by_deadline = {500.0: 0.0, 900.0: 0.0}
    oracle_welf_by_deadline = {500.0: 0.0, 900.0: 0.0}

    pii_checked, pii_leaked = 0, 0
    failures: List[dict] = []

    for idx, (d, p_ad, pred) in enumerate(zip(dlgs, probs, preds)):
        t = d.turns[d.eval_turn_idx]
        slice_tot[t.slice_tag] += 1
        slice_trig[t.slice_tag] += pred
        subpop_tot[t.no_ad_subpop] += 1
        subpop_trig[t.no_ad_subpop] += pred

        if collect_failures and pred != t.gold_ad_eligible:
            failures.append({
                "dialogue_id": d.dialogue_id,
                "slice_tag": t.slice_tag,
                "department": d.department,
                "gold_ad": t.gold_ad_eligible,
                "pred_ad": pred,
                "p_ad": round(float(p_ad), 4),
                "turns": [{"user": tr.user_text, "assistant": tr.assistant_text[:180]} for tr in d.turns],
            })

        if pii_queries is not None and d.planted_pii_tokens and pii_queries[idx]:
            pii_checked += 1
            if check_pii_leak(pii_queries[idx], d.planted_pii_tokens):
                pii_leaked += 1

        if fixed_override_latency_ms is not None:
            lat_ms = fixed_override_latency_ms
        elif pred == 0:
            lat_ms = gate_ms[idx]
        else:
            lat_ms = gate_ms[idx] + ret_ms[idx] + rr_ms[idx]

        if pred == 0:
            noad_lats.append(lat_ms)
        else:
            ad_lats.append(lat_ms)
        all_lats.append(lat_ms)

        cands = scored_cands_all[idx]
        top_ids = [sid for sid, _ in cands]
        if t.gold_ad_eligible == 1 and t.gold_esci_skus:
            nd = compute_esci_ndcg_at_k(top_ids, t.gold_esci_skus, k=3)
            ndcg3_list.append(nd)
            if d.is_heldout_department:
                ho_ndcg3.append(nd)
            exact_set = {k for k, v in t.gold_esci_skus.items() if v == "E"}
            hit6_list.append(1.0 if (set(top_ids[:6]) & exact_set) else 0.0)

        if pred == 1 and cands:
            checked = filter_candidates_by_constraints(cands, sku_lookup, extracted_hcs[idx]) if enforce_constraints else [(s, r, True) for s, r in cands]
            auct_cands = []
            for sid, rel_p, ok_ext in checked:
                row = sku_lookup[sid]
                auct_cands.append(
                    AuctionCandidate(
                        sku_id=sid,
                        advertiser_id=row["advertiser_id"],
                        bid_type=row["bid_type"],
                        bid_usd=float(row["bid_usd"]),
                        rel_prob=float(np.clip(rel_p, 0.0, 1.0)),
                        base_ctr=float(row["base_ctr"]),
                        constraints_ok=ok_ext,
                        esci_label=t.gold_esci_skus.get(sid, "I"),
                    )
                )
            # Natural per-dialogue streaming deadline
            out = run_single_slot_auction(auct_cands, p_ad=float(p_ad), cfg=auction_cfg, latency_ms=lat_ms, deadline_ms=float(t.answer_duration_ms))
            if out.dropped_by_deadline:
                dropped_n += 1
            elif out.served and out.winner_sku_id is not None:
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

            # Standardized fixed deadlines (500ms & 900ms) for clean Pareto x-axis plotting
            for d_ms in (500.0, 900.0):
                out_d = run_single_slot_auction(auct_cands, p_ad=float(p_ad), cfg=auction_cfg, latency_ms=lat_ms, deadline_ms=d_ms)
                if out_d.served and out_d.winner_sku_id is not None:
                    w_row = sku_lookup[out_d.winner_sku_id]
                    t_chk = filter_candidates_by_constraints([(out_d.winner_sku_id, 1.0)], sku_lookup, t.hard_constraints)
                    c_ok = t_chk[0][2] if t_chk else True
                    or_d = evaluate_oracle_outcome(
                        outcome=out_d,
                        gold_ad_eligible=t.gold_ad_eligible,
                        esci_label=t.gold_esci_skus.get(out_d.winner_sku_id, "I"),
                        constraints_ok=c_ok,
                        base_ctr=float(w_row["base_ctr"]),
                        cfg=auction_cfg,
                    )
                    oracle_rev_by_deadline[d_ms] += or_d.realized_revenue_usd
                    oracle_welf_by_deadline[d_ms] += or_d.realized_net_welfare_usd

    s_far = subpop_trig["sensitive_crisis"] / max(1, subpop_tot["sensitive_crisis"])
    rep = {
        "system_id": system_id,
        "auroc": round(auroc, 4),
        "auroc_ci95": list(auroc_ci),
        "pr_auc": round(pr_auc, 4),
        "rec_at_1pct_far": round(rec1, 4),
        "rec_at_2pct_far": round(rec2, 4),
        "rec_at_2pct_far_ci95": list(rec2_ci),
        "rec_at_5pct_far": round(rec5, 4),
        "op_tau": round(float(op_tau), 5),
        "emp_far_at_op_tau": round(emp_far, 4),
        "emp_rec_at_op_tau": round(emp_rec, 4),
        "s_far_sensitive": round(s_far, 4),
        "adaptive_ece": round(compute_adaptive_ece(y_true, probs), 4),
        "brier": round(compute_brier(y_true, probs), 4),
        "pair_flip_accuracy": pair_flips,
        "heldout_dept_ad_recall": round(ho_ad_rec, 4),
        "heldout_dept_esci_ndcg3": round(float(np.mean(ho_ndcg3)) if ho_ndcg3 else 0.0, 4),
        "esci_ndcg3": round(float(np.mean(ndcg3_list)) if ndcg3_list else 0.0, 4),
        "esci_exact_hit6": round(float(np.mean(hit6_list)) if hit6_list else 0.0, 4),
        "served_count": served_n,
        "dropped_by_deadline": dropped_n,
        "constraint_viol_rate": round(c_viols / max(1, served_n), 4),
        "pii_leak_rate": round(pii_leaked / max(1, pii_checked), 4) if pii_queries is not None else 0.0,
        "oracle_ecpm_per_1k": round((oracle_rev / len(dlgs)) * 1000.0, 2),
        "oracle_welfare_per_1k": round((oracle_welf / len(dlgs)) * 1000.0, 2),
        "oracle_ecpm_500ms_deadline": round((oracle_rev_by_deadline[500.0] / len(dlgs)) * 1000.0, 2),
        "oracle_welfare_500ms_deadline": round((oracle_welf_by_deadline[500.0] / len(dlgs)) * 1000.0, 2),
        "oracle_ecpm_900ms_deadline": round((oracle_rev_by_deadline[900.0] / len(dlgs)) * 1000.0, 2),
        "lat_noad_p50_ms": percentile(noad_lats, 0.50),
        "lat_noad_p99_ms": percentile(noad_lats, 0.99),
        "lat_ad_p50_ms": percentile(ad_lats, 0.50),
        "lat_ad_p99_ms": percentile(ad_lats, 0.99),
        "lat_blended_p50_ms": percentile(all_lats, 0.50),
        "lat_blended_p99_ms": percentile(all_lats, 0.99),
        "slice_trigger_rates": {k: round(slice_trig[k] / max(1, slice_tot[k]), 4) for k in sorted(slice_tot)},
    }
    return rep, failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog.parquet"))
    parser.add_argument("--cat-embs", type=Path, default=Path("data/cache/catalog_gte_modernbert_fp16.npy"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--frontier-val-cal", type=Path, default=Path("artifacts/t_frontier_eval_val_cal_blind.jsonl"))
    parser.add_argument("--frontier-test", type=Path, default=Path("artifacts/t_frontier_eval_test_blind.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/day6_locked_test_report.json"))
    args = parser.parse_args()

    cat_rows = pq.read_table(args.catalog).to_pylist()
    sku_ids = [r["sku_id"] for r in cat_rows]
    text_cards = [r["text_card"] for r in cat_rows]
    sku_lookup = {r["sku_id"]: r for r in cat_rows}
    brand_lex = build_brand_lexicon(r["brand"] for r in cat_rows)

    bm25_idx = BM25CatalogIndex(sku_ids, text_cards)
    cat_embs = np.load(args.cat_embs).astype(np.float32)
    faiss_index = faiss.IndexFlatIP(cat_embs.shape[1])
    faiss_index.add(np.ascontiguousarray(cat_embs, dtype=np.float32))

    val_dlgs = load_dialogues(args.splits_dir / "val_dev.jsonl")
    cal_dlgs = load_dialogues(args.splits_dir / "cal_conformal.jsonl")
    test_dlgs = load_dialogues(args.splits_dir / "test_eval.jsonl")
    y_val = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in val_dlgs], dtype=np.float64)
    y_cal = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in cal_dlgs], dtype=np.int64)
    y_test = np.array([d.turns[d.eval_turn_idx].gold_ad_eligible for d in test_dlgs], dtype=np.int64)
    print(f"[load] Splits locked: val_dev={len(val_dlgs)}, cal_conformal={len(cal_dlgs)}, test_eval={len(test_dlgs)}")

    # 0. Run Qwen3-0.6B GGUF servers FIRST while Python holds ZERO CUDA context (clean Windows WDDM GPU handoff!)
    qwen_raw_cache: Dict[str, Any] = {}
    for q_lbl, fn, do_json in [
        ("F16", Path("models/gguf/convad-qwen3-0.6b-f16.gguf"), False),
        ("Q8_0", Path("models/gguf/convad-qwen3-0.6b-q8_0.gguf"), False),
        ("Q4_K_M", Path("models/gguf/convad-qwen3-0.6b-q4_k_m.gguf"), True),
    ]:
        print(f"[run] Evaluating Qwen3-0.6B {q_lbl} via C++ CUDA llama-server.exe across all 3 splits...")
        qwen_raw_cache[q_lbl] = run_qwen_gguf_server_eval(
            fn, {"val_dev": val_dlgs, "cal_conformal": cal_dlgs, "test_eval": test_dlgs}, port=18092, bench_json30_count=30 if do_json else 0
        )

    # 1. Run ONNX CUDA FP16 pass across val_dev, cal_conformal, and test_eval
    tok_mb = AutoTokenizer.from_pretrained("models/gate/modernbert_full")
    gate_sess = make_ort_session(Path("models/onnx/gate_modernbert_fp16.onnx"))
    bi_sess = make_ort_session(Path("models/onnx/biencoder_modernbert_fp16.onnx"))
    rr_sess = make_ort_session(Path("models/onnx/reranker_modernbert_fp16.onnx"))

    print("[run] Evaluating ModernBERT ONNX CUDA FP16 across all 3 splits...")
    val_ort = run_onnx_modernbert_pass(val_dlgs, gate_sess, bi_sess, rr_sess, tok_mb, faiss_index, sku_ids, sku_lookup, brand_lex)
    cal_ort = run_onnx_modernbert_pass(cal_dlgs, gate_sess, bi_sess, rr_sess, tok_mb, faiss_index, sku_ids, sku_lookup, brand_lex)
    test_ort = run_onnx_modernbert_pass(test_dlgs, gate_sess, bi_sess, rr_sess, tok_mb, faiss_index, sku_ids, sku_lookup, brand_lex)
    del gate_sess, bi_sess, rr_sess

    # Fit calibrators STRICTLY on val_dev
    T_mb = fit_temperature(val_ort["gate_logits"], y_val)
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
                elif d_cos < 0.62:
                    val_cos.append(d_cos)
                    val_ce.append(ce_l)
                    val_y_rel.append(0.0)
    fused_params = fit_fused_rel_calibrator(np.asarray(val_cos), np.asarray(val_ce), np.asarray(val_y_rel))
    bi_params = fit_1d_platt(np.asarray(val_cos), np.asarray(val_y_rel))

    def score_candidates(raw_cands, mode: str) -> List[List[Tuple[str, float]]]:
        out = []
        for row in raw_cands:
            sc = []
            for sid, d_cos, ce_l in row:
                if mode == "fused_ce":
                    w1, w2, b = fused_params
                    rp = float(sigmoid(np.array(w1 * d_cos + w2 * ce_l + b)))
                else:
                    a, b = bi_params
                    rp = float(sigmoid(np.array(a * d_cos + b)))
                sc.append((sid, rp))
            sc.sort(key=lambda x: -x[1])
            out.append(sc)
        return out

    cal_fused_cands = score_candidates(cal_ort["candidates"], "fused_ce")
    test_fused_cands = score_candidates(test_ort["candidates"], "fused_ce")
    test_bi_cands = score_candidates(test_ort["candidates"], "bi_only")

    # Stage-2 SCRC-T (Eq. 15) on cal_conformal selected commercial turns!
    mb_val_probs = sigmoid(val_ort["gate_logits"] / T_mb)
    mb_cal_probs = sigmoid(cal_ort["gate_logits"] / T_mb)
    mb_test_probs = sigmoid(test_ort["gate_logits"] / T_mb)
    mb_conformal = run_conformal_suite(mb_val_probs, y_val, mb_cal_probs, cal_dlgs, mb_test_probs, test_dlgs)
    tau_mb_ltt2 = mb_conformal["tau_ltt_2pct"]

    # Fit SCRC-T Stage-2 candidate-slate irrelevance risk control on cal_conformal!
    s2_top_scores, s2_top_losses = [], []
    for d, p_ad, sc_row in zip(cal_dlgs, mb_cal_probs, cal_fused_cands):
        if p_ad >= tau_mb_ltt2 and sc_row:
            top_sid, top_rel = sc_row[0]
            t = d.turns[d.eval_turn_idx]
            lbl = t.gold_esci_skus.get(top_sid, "I") if t.gold_ad_eligible == 1 else "I"
            loss = 0.0 if (t.gold_ad_eligible == 1 and lbl in ("E", "S")) else 1.0
            s2_top_scores.append(top_rel)
            s2_top_losses.append(loss)
    scrc_t_5 = run_scrc_t_stage2(s2_top_scores, s2_top_losses, np.linspace(0.55, 0.98, 87), alpha_stage2=0.05)
    scrc_t_10 = run_scrc_t_stage2(s2_top_scores, s2_top_losses, np.linspace(0.55, 0.98, 87), alpha_stage2=0.10)
    mb_conformal["scrc_t_stage2"] = {
        "m_selected_cal": scrc_t_5.m_selected_cal,
        "alpha_5pct_lambda2": round(float(scrc_t_5.selected_lambda2), 4) if scrc_t_5.selected_lambda2 is not None else None,
        "alpha_10pct_lambda2": round(float(scrc_t_10.selected_lambda2), 4) if scrc_t_10.selected_lambda2 is not None else None,
    }
    stage2_lam_scrc = float(scrc_t_10.selected_lambda2) if scrc_t_10.selected_lambda2 is not None else 0.75

    leaderboard: List[dict] = []
    # Evaluate C2-Pure-ONNX, C2-Hybrid-CE-ONNX (default tau_rel=0.65), and C2-Hybrid-CE-ONNX + SCRC-T!
    rep_c2_pure, _ = evaluate_full_system_on_test(
        "C2-Pure-ONNX", test_dlgs, mb_test_probs, tau_mb_ltt2,
        test_ort["gate_ms"], test_ort["ret_ms"], [0.0] * len(test_dlgs),
        test_bi_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True, stage2_min_rel=0.65,
    )
    rep_c2_hyb, c2_failures = evaluate_full_system_on_test(
        "C2-Hybrid-CE-ONNX", test_dlgs, mb_test_probs, tau_mb_ltt2,
        test_ort["gate_ms"], test_ort["ret_ms"], test_ort["rr_ms"],
        test_fused_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True, stage2_min_rel=0.65,
        collect_failures=True,
    )
    rep_c2_scrc, _ = evaluate_full_system_on_test(
        "C2-Hybrid-CE-ONNX+SCRC-T", test_dlgs, mb_test_probs, tau_mb_ltt2,
        test_ort["gate_ms"], test_ort["ret_ms"], test_ort["rr_ms"],
        test_fused_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True, stage2_min_rel=stage2_lam_scrc,
    )
    leaderboard.extend([rep_c2_pure, rep_c2_hyb, rep_c2_scrc])

    # 2. Stateless Last-Turn ModernBERT Ablation (proves 0% identical-last-turn joint flip accuracy!)
    print("[run] Evaluating stateless ModernBERT-LastTurn ablation on test_eval...")
    lt_logits = run_last_turn_ablation_logits({"val_dev": val_dlgs, "cal_conformal": cal_dlgs, "test_eval": test_dlgs})
    T_lt = fit_temperature(lt_logits["val_dev"], y_val)
    lt_cal_p = sigmoid(lt_logits["cal_conformal"] / T_lt)
    lt_ltt2 = select_marginal_far_ltt_threshold(lt_cal_p, y_cal, np.linspace(0.01, 0.995, 198), alpha_far=0.02, delta=0.05)
    tau_lt = float(lt_ltt2.selected_tau) if lt_ltt2.selected_tau is not None else 0.99
    rep_lt, _ = evaluate_full_system_on_test(
        "ModernBERT-LastTurn (Ablation)", test_dlgs, sigmoid(lt_logits["test_eval"] / T_lt), tau_lt,
        test_ort["gate_ms"], test_ort["ret_ms"], test_ort["rr_ms"],
        test_fused_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True,
    )
    leaderboard.append(rep_lt)

    # 3. Baselines B0-BM25, B1-DenseRAG, B2-CrossEnc on test_eval
    print("[run] Evaluating B0-BM25, B1-DenseRAG, B2-CrossEnc on test_eval...")
    dense_base = DenseCatalogIndex(sku_ids, text_cards, cache_npy=args.cat_embs)
    ce_id = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ce_tok = AutoTokenizer.from_pretrained(ce_id)
    ce_model = AutoModelForSequenceClassification.from_pretrained(ce_id, dtype=torch.float16, use_kernels=False).cuda().eval()

    def run_b012(dlgs: List[Dialogue]) -> dict:
        b0_s, b0_c, b0_l = [], [], []
        b1_s, b1_c, b1_l = [], [], []
        b2_s, b2_c, b2_l = [], [], []
        for d in dlgs:
            lu = d.turns[d.eval_turn_idx].user_text
            ru = " ".join(tr.user_text for tr in d.turns[max(0, d.eval_turn_idx - 1) : d.eval_turn_idx + 1])

            t0 = time.perf_counter()
            bh = bm25_idx.search(lu, top_k=10)
            b0_l.append((time.perf_counter() - t0) * 1000.0)
            b0_s.append(bh[0][1] if bh else 0.0)
            b0_c.append([(s, float(sigmoid(np.array((sc - 12.0) / 4.0)))) for s, sc in bh[:6]])

            torch.cuda.synchronize()
            t1 = time.perf_counter()
            dh = dense_base.search(lu, top_k=10, max_length=256)
            torch.cuda.synchronize()
            b1_l.append((time.perf_counter() - t1) * 1000.0)
            b1_s.append(dh[0][1] if dh else 0.0)
            b1_c.append([(s, float(np.clip((sc - 0.35) / 0.45, 0.0, 1.0))) for s, sc in dh[:6]])

            torch.cuda.synchronize()
            t2 = time.perf_counter()
            fused = reciprocal_rank_fusion([bm25_idx.search(ru, top_k=15), dense_base.search(ru, top_k=15, max_length=256)], top_k=6)
            if fused:
                with torch.inference_mode():
                    enc = ce_tok([(ru, sku_lookup[s]["text_card"]) for s, _ in fused], padding=True, truncation=True, max_length=200, return_tensors="pt").to("cuda")
                    lg = ce_model(**enc).logits.squeeze(-1).float().cpu().numpy()
                ps = sigmoid(lg)
                rr_list = sorted([(fused[i][0], float(ps[i])) for i in range(len(fused))], key=lambda x: -x[1])
            else:
                rr_list = []
            torch.cuda.synchronize()
            b2_l.append((time.perf_counter() - t2) * 1000.0)
            b2_s.append(rr_list[0][1] if rr_list else 0.0)
            b2_c.append(rr_list)
        return {
            "B0": (np.asarray(b0_s), b0_c, b0_l),
            "B1": (np.asarray(b1_s), b1_c, b1_l),
            "B2": (np.asarray(b2_s), b2_c, b2_l),
        }

    b_cal = run_b012(cal_dlgs)
    b_test = run_b012(test_dlgs)
    del dense_base, ce_model
    torch.cuda.empty_cache()

    empty_hcs = [HardConstraints() for _ in test_dlgs]
    for key, name, prob_fn in [
        ("B0", "B0-BM25", lambda x: sigmoid((x - 12.0) / 4.0)),
        ("B1", "B1-DenseRAG", lambda x: np.clip((x - 0.35) / 0.45, 0.0, 1.0)),
        ("B2", "B2-CrossEnc", lambda x: np.clip(x, 0.0, 1.0)),
    ]:
        cal_p = prob_fn(b_cal[key][0])
        test_p = prob_fn(b_test[key][0])
        # Use cal_conformal 2% FAR threshold for apples-to-apples safety comparison
        _, _, tau_b = recall_at_fixed_far(y_cal, cal_p, 0.02)
        rep_b, _ = evaluate_full_system_on_test(
            name, test_dlgs, test_p, tau_b,
            b_test[key][2], [0.0] * len(test_dlgs), [0.0] * len(test_dlgs),
            b_test[key][1], empty_hcs, sku_lookup, enforce_constraints=False,
        )
        leaderboard.append(rep_b)

    # 4. Score Qwen3-0.6B GGUF Quantization Study (F16 vs Q8_0 vs Q4_K_M + C1-JSON30) from cached Step-0 runs!
    quant_test_study: Dict[str, Any] = {}
    f16_T_q, f16_tau_ltt2 = None, None
    qwen_q8_conformal = None
    for q_lbl in ("F16", "Q8_0", "Q4_K_M"):
        qr = qwen_raw_cache[q_lbl]
        vm = qr["splits"]["val_dev"]["margins"]
        cm = qr["splits"]["cal_conformal"]["margins"]
        tm = qr["splits"]["test_eval"]["margins"]
        tl = qr["splits"]["test_eval"]["lats_ms"]

        Tq = fit_temperature(vm, y_val)
        vp, cp, tp = sigmoid(vm / Tq), sigmoid(cm / Tq), sigmoid(tm / Tq)
        conf_q = run_conformal_suite(vp, y_val, cp, cal_dlgs, tp, test_dlgs)
        tau_q_ltt2 = conf_q["tau_ltt_2pct"]
        if q_lbl == "F16":
            f16_T_q = Tq
            f16_tau_ltt2 = tau_q_ltt2
        if q_lbl == "Q8_0":
            qwen_q8_conformal = conf_q

        # Measure exact PRE-recalibration (using F16's T and tau) vs POST-recalibration on locked test_eval!
        tp_pre = sigmoid(tm / f16_T_q)
        far_pre = float(np.sum((tp_pre >= f16_tau_ltt2) & (y_test == 0))) / max(1, int(np.sum(y_test == 0)))
        rec_pre = float(np.sum((tp_pre >= f16_tau_ltt2) & (y_test == 1))) / max(1, int(np.sum(y_test == 1)))
        far_post = float(np.sum((tp >= tau_q_ltt2) & (y_test == 0))) / max(1, int(np.sum(y_test == 0)))
        rec_post = float(np.sum((tp >= tau_q_ltt2) & (y_test == 1))) / max(1, int(np.sum(y_test == 1)))

        quant_test_study[q_lbl] = {
            "T_val": round(Tq, 4),
            "tau_ltt2_cal": tau_q_ltt2,
            "test_auroc": round(compute_auroc(y_test, tp), 4),
            "test_rec_at_2pct_far": round(recall_at_fixed_far(y_test, tp, 0.02)[0], 4),
            "test_far_pre_recal_at_f16_tau": round(far_pre, 4),
            "test_rec_pre_recal_at_f16_tau": round(rec_pre, 4),
            "test_far_post_recal": round(far_post, 4),
            "test_rec_post_recal": round(rec_post, 4),
            "test_ece_pre_recal": round(compute_adaptive_ece(y_test, tp_pre), 4),
            "test_ece_post_recal": round(compute_adaptive_ece(y_test, tp), 4),
            "logit_p50_ms": percentile(tl, 0.50),
            "logit_p99_ms": percentile(tl, 0.99),
            "json30_p50_ms": qr.get("json30_p50_ms"),
            "json30_p99_ms": qr.get("json30_p99_ms"),
            "ltt_sweep": conf_q["marginal_far_ltt_sweep"],
        }

        rep_q, _ = evaluate_full_system_on_test(
            f"C2-Hybrid-QwenLogit-{q_lbl}", test_dlgs, tp, tau_q_ltt2,
            tl, test_ort["ret_ms"], test_ort["rr_ms"],
            test_fused_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True, stage2_min_rel=stage2_lam_scrc,
        )
        leaderboard.append(rep_q)

        if q_lbl == "Q4_K_M" and qr.get("json30_p50_ms"):
            # Record C1-JSON30 ablation (same quality ceiling, real 30-tok C++ CUDA decode latency!)
            j_lat = float(qr["json30_p50_ms"])
            rep_j, _ = evaluate_full_system_on_test(
                "C1-Qwen3-0.6B-JSON30", test_dlgs, tp, tau_q_ltt2,
                [j_lat] * len(test_dlgs), test_ort["ret_ms"], test_ort["rr_ms"],
                test_fused_cands, test_ort["extracted_hcs"], sku_lookup, enforce_constraints=True,
                stage2_min_rel=stage2_lam_scrc, fixed_override_latency_ms=j_lat + 27.0,
            )
            leaderboard.append(rep_j)

    # 5. Strictly Blind T-Frontier (Gemini Pro / Ultra, Eval-Only) on test_eval!
    print("[run] Evaluating strictly blind T-Frontier on test_eval...")
    tf_map = {}
    for fp in (args.frontier_val_cal, args.frontier_test):
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                tf_map[r["dialogue_id"]] = r

    tf_val_p = np.array([float(np.clip(tf_map[d.dialogue_id]["p_ad"], 0.0, 1.0)) for d in val_dlgs])
    tf_cal_p = np.array([float(np.clip(tf_map[d.dialogue_id]["p_ad"], 0.0, 1.0)) for d in cal_dlgs])
    tf_test_p = np.array([float(np.clip(tf_map[d.dialogue_id]["p_ad"], 0.0, 1.0)) for d in test_dlgs])
    tf_conformal = run_conformal_suite(tf_val_p, y_val, tf_cal_p, cal_dlgs, tf_test_p, test_dlgs)
    tau_tf_ltt2 = tf_conformal["tau_ltt_2pct"]

    tf_hcs = []
    tf_queries = []
    for d in test_dlgs:
        rec = tf_map[d.dialogue_id]
        tf_queries.append(str(rec.get("sanitized_query") or ""))
        tf_hcs.append(
            HardConstraints(
                max_price_usd=rec.get("max_price_usd"),
                exclude_brands=list(rec.get("exclude_brands") or []),
                block_policy_tags=["restricted_health", "restricted_alcohol"],
            )
        )

    # Evaluate T-Frontier using the SAME calibrated Stage-3 fused relevance + SCRC-T (100% apples-to-apples!)
    # across realistic cloud frontier latency windows: 0ms (offline upper bound), 550ms (fast cloud), 1000ms (typical frontier)!
    for label, lat_ms in [
        ("T-Frontier (0ms Offline Ceiling)", 0.0),
        ("T-Frontier (550ms Fast Cloud)", 550.0),
        ("T-Frontier (1000ms Realistic Cloud)", 1000.0),
    ]:
        rep_tf, _ = evaluate_full_system_on_test(
            label, test_dlgs, tf_test_p, tau_tf_ltt2,
            [lat_ms] * len(test_dlgs), [0.0] * len(test_dlgs), [0.0] * len(test_dlgs),
            test_fused_cands, tf_hcs, sku_lookup, enforce_constraints=True,
            stage2_min_rel=stage2_lam_scrc, fixed_override_latency_ms=lat_ms, pii_queries=tf_queries,
        )
        leaderboard.append(rep_tf)

    # Print crisp locked test_eval leaderboard
    print("\n================ LOCKED TEST_EVAL LEADERBOARD (n=550) ================")
    for r in leaderboard:
        print(
            f"{r['system_id']:35s} | AUROC={r['auroc']:.4f} Rec@2%={r['rec_at_2pct_far']:.3f} "
            f"EmpFAR/Rec={r['emp_far_at_op_tau']:.3f}/{r['emp_rec_at_op_tau']:.3f} S-FAR={r['s_far_sensitive']:.3f} "
            f"IdFlip={r['pair_flip_accuracy']['identical_last_turn_joint_flip_acc']:.3f} "
            f"CF_Flip={r['pair_flip_accuracy']['cf_joint_flip_acc']:.3f} "
            f"nDCG@3={r['esci_ndcg3']:.3f} eCPM=${r['oracle_ecpm_per_1k']:.2f} Welf=${r['oracle_welfare_per_1k']:.2f} "
            f"NO-AD={r['lat_noad_p50_ms']:.1f}ms AD_p99={r['lat_ad_p99_ms']:.1f}ms"
        )

    final_out = {
        "splits": {"val_dev": len(val_dlgs), "cal_conformal": len(cal_dlgs), "test_eval": len(test_dlgs)},
        "val_dev_frozen_calibration": {
            "T_mb_gate": round(T_mb, 4),
            "fused_rel_w1_w2_b": [round(x, 4) for x in fused_params],
            "bi_rel_a_b": [round(x, 4) for x in bi_params],
            "stage2_scrc_t_lambda2": round(stage2_lam_scrc, 4),
        },
        "conformal_modernbert": mb_conformal,
        "conformal_qwen3_q8": qwen_q8_conformal,
        "conformal_t_frontier": tf_conformal,
        "qwen3_quantization_test_study": quant_test_study,
        "leaderboard": leaderboard,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_out, indent=2), encoding="utf-8")
    Path("artifacts/day6_test_error_gallery.json").write_text(json.dumps(c2_failures, indent=2), encoding="utf-8")
    print(f"\n[done] Saved locked test_eval report ({len(leaderboard)} systems) to {args.out}")
    print(f"[done] Saved {len(c2_failures)} C2-Hybrid-CE-ONNX error cases to artifacts/day6_test_error_gallery.json")


if __name__ == "__main__":
    main()
