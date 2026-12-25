"""Core evaluation metrics: AUROC, PR-AUC, Recall@FAR, Adaptive ECE, ESCI nDCG@3, and Oracle Economics."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


ESCI_GRADED_GAIN: Dict[str, float] = {"E": 3.0, "S": 2.0, "C": 1.0, "I": 0.0}


def compute_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    # Exact Mann-Whitney U with tie handling
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def compute_pr_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / n_pos
    # Stepwise Average Precision
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def recall_at_fixed_far(
    y_true: Sequence[int],
    scores: Sequence[float],
    max_far: float,
) -> Tuple[float, float, float]:
    """Return (best_recall, achieved_far, threshold) subject to FAR <= max_far."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0, float("inf")

    uniq = np.sort(np.unique(s))[::-1]
    best_rec = 0.0
    best_far = 0.0
    best_tau = float(uniq[0] + 1e-6)

    for tau in uniq:
        pred = s >= tau
        far = float(np.sum(pred & (y == 0))) / n_neg
        if far <= max_far + 1e-12:
            rec = float(np.sum(pred & (y == 1))) / n_pos
            if rec >= best_rec:
                best_rec = rec
                best_far = far
                best_tau = float(tau)
    return best_rec, best_far, best_tau


def compute_adaptive_ece(
    y_true: Sequence[int],
    probs: Sequence[float],
    n_bins: int = 15,
) -> float:
    """Equal-mass Adaptive Expected Calibration Error (lower finite-sample bias than uniform bins)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    order = np.argsort(p)
    y_s = y[order]
    p_s = p[order]
    edges = np.linspace(0, n, min(n_bins, n) + 1, dtype=int)
    ece = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        w = (hi - lo) / n
        ece += w * abs(float(np.mean(y_s[lo:hi])) - float(np.mean(p_s[lo:hi])))
    return float(ece)


def compute_brier(y_true: Sequence[int], probs: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def compute_esci_ndcg_at_k(
    ranked_sku_ids: Sequence[str],
    gold_esci_skus: Dict[str, str],
    k: int = 3,
) -> float:
    if not gold_esci_skus:
        return 0.0
    gains = [ESCI_GRADED_GAIN.get(gold_esci_skus.get(sid, "I"), 0.0) for sid in ranked_sku_ids[:k]]
    dcg = sum((2.0 ** g - 1.0) / math.log2(rank + 1.0) for rank, g in enumerate(gains, start=1))
    ideal_gains = sorted((ESCI_GRADED_GAIN.get(lbl, 0.0) for lbl in gold_esci_skus.values()), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(rank + 1.0) for rank, g in enumerate(ideal_gains, start=1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(float(s[idx]), 2)
