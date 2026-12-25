"""Generate crisp light-mode publication figures from locked Day-6 and Day-7 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fbfcfd",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.8,
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#cbd5e1",
    })


def plot_flagship_pareto_and_conformal(
    day6_path: Path,
    out_png: Path,
    out_svg: Path,
) -> None:
    setup_style()
    d = json.loads(day6_path.read_text(encoding="utf-8"))
    lb = {r["system_id"]: r for r in d["leaderboard"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.14, left=0.07, right=0.98)

    # ---------------- PANEL A: Systems Pareto Frontier (Latency vs Effective Recall @ 2% FAR under 500ms deadline) ----------------
    ax1.axvspan(0.4, 50.0, color="#dcfce7", alpha=0.45, zorder=0, label="<50 ms sidecar SLA zone")
    ax1.axvline(50.0, color="#15803d", linestyle=":", linewidth=1.3, zorder=1)
    ax1.axvline(500.0, color="#b91c1c", linestyle="--", linewidth=1.3, zorder=1, label="500 ms streaming deadline")

    # Plot Deadline-Adjusted Commercial Recall @ 2% FAR (x = measured AD p99 ms, y = deadline-adjusted Recall@2%FAR %)
    # Use clean absolute coordinates (xytext in data coords via textcoords="data") so zero labels ever overlap!
    n_ad_test = 200.0
    points = [
        ("B0-BM25", "B0: BM25 (0.7 ms)", "#94a3b8", "s", 65, (1.15, 16.0), "left"),
        ("B1-DenseRAG", "B1: Dense RAG\n(nDCG@3=0.33, IdFlip=0%)", "#f59e0b", "o", 95, (1.1, 47.0), "left"),
        ("B2-CrossEnc", "B2: MS-MARCO CE", "#a855f7", "D", 75, (1.6, 26.0), "left"),
        ("ModernBERT-LastTurn (Ablation)", "Stateless Last-Turn\n(IdFlip=0%)", "#64748b", "^", 95, (68.0, 74.0), "left"),
        ("C2-Pure-ONNX", "C2-Pure ONNX\n(30.4 ms, nDCG@3=0.56)", "#0284c7", "o", 125, (0.95, 96.0), "left"),
        ("C2-Hybrid-CE-ONNX", "C2-Hybrid-CE ONNX\n(48.7 ms, nDCG@3=0.57, 0% PII)", "#0f766e", "*", 270, (0.95, 76.0), "left"),
        ("C2-Hybrid-QwenLogit-Q8_0", "C2-Hybrid Qwen3-Q8\n(60.9 ms, IdFlip=96.2%)", "#2563eb", "P", 130, (135.0, 106.0), "left"),
        ("C1-Qwen3-0.6B-JSON30", "C1: Qwen3 JSON-30\n(116.6 ms decode)", "#ea580c", "X", 115, (165.0, 86.0), "left"),
        ("T-Frontier (550ms Fast Cloud)", "T-Frontier (550 ms)\n44.5% dropped late", "#dc2626", "v", 115, (105.0, 52.0), "left"),
        ("T-Frontier (1000ms Realistic Cloud)", "T-Frontier (1000 ms)\n100% dropped late", "#991b1b", "v", 115, (140.0, 16.0), "left"),
    ]

    for sys_id, label, color, marker, size, (tx, ty), ha in points:
        r = lb[sys_id]
        x = max(0.7, float(r["lat_ad_p99_ms"]))
        raw_rec = float(r["rec_at_2pct_far"]) * 100.0
        drop_frac = min(1.0, float(r["dropped_by_deadline"]) / n_ad_test)
        eff_rec = raw_rec * (1.0 - drop_frac)
        ax1.scatter([x], [eff_rec], c=color, marker=marker, s=size, edgecolors="#0f172a", linewidths=0.7, zorder=4)
        ax1.annotate(
            label,
            xy=(x, eff_rec),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=7.9,
            fontweight="bold" if "C2-Hybrid-CE" in sys_id else "normal",
            color="#0f172a",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.78},
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.8},
            zorder=5,
        )

    ax1.set_xscale("log")
    ax1.set_xlim(0.55, 2200)
    ax1.set_ylim(-6, 118)
    ax1.set_xlabel("End-to-End Triggered Ad p99 Latency on RTX 3070 Ti (ms, log scale)")
    ax1.set_ylabel("Deadline-Adjusted Recall @ 2% FAR (%)")
    ax1.set_title("A. Latency vs. Realized Commercial Recall (test_eval, n=550)")
    ax1.grid(True, which="major")
    ax1.legend(loc="lower left", fontsize=8.0)

    # ---------------- PANEL B: Out-of-Sample Conformal FAR Control + Q4_K_M Tail Drift ----------------
    diag_x = np.linspace(0.0, 11.0, 100)
    ax2.fill_between(diag_x, diag_x, 11.5, color="#fee2e2", alpha=0.45, label="SLA violation region (FAR > alpha)")
    ax2.plot(diag_x, diag_x, color="#991b1b", linestyle="--", linewidth=1.2, label="Safety diagonal (y = x)")

    mb_sweep = d["conformal_modernbert"]["marginal_far_ltt_sweep"]
    q8_sweep = d["qwen3_quantization_test_study"]["Q8_0"]["ltt_sweep"]
    q4_sweep = d["qwen3_quantization_test_study"]["Q4_K_M"]["ltt_sweep"]

    alphas = [r["alpha_far"] * 100.0 for r in mb_sweep]
    mb_far = [r["test_emp_far"] * 100.0 for r in mb_sweep]
    q8_far = [r["test_emp_far"] * 100.0 for r in q8_sweep]
    q4_far = [r["test_emp_far"] * 100.0 for r in q4_sweep]

    ax2.plot(alphas, mb_far, marker="o", color="#0f766e", linewidth=2.1, markersize=6.5, label="ModernBERT ONNX FP16 (LTT-FST, 5/5 safe)")
    ax2.plot(alphas, q8_far, marker="s", color="#2563eb", linewidth=2.0, markersize=6.0, label="Qwen3-0.6B Q8_0 (LTT-FST, 0.86% @ 2% SLA)")
    ax2.plot(alphas, q4_far, marker="^", color="#ea580c", linewidth=1.8, linestyle="-.", markersize=6.0, label="Qwen3-0.6B Q4_K_M (post-recal LTT, 1.71% @ 2%)")

    # Highlight Q4_K_M pre-recalibration tail breach observed on cal_conformal (2.20% at F16 tau vs 0.73% for Q8_0!)
    ax2.scatter([2.0], [2.20], c="#dc2626", marker="X", s=125, edgecolors="#0f172a", zorder=6)
    ax2.annotate(
        "Q4_K_M uncalibrated at F16 tau\n(2.20% FAR -> 3.0x drift, breaches 2% SLA)",
        xy=(2.0, 2.20),
        xytext=(2.15, 6.2),
        fontsize=7.9,
        color="#991b1b",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff1f2", "edgecolor": "#fca5a5", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.1},
    )

    # Box summarizing SCRC-I vacuousness & Alpha-Spending test FDR
    scrc_min = d["conformal_modernbert"]["scrc_i_audit"]["min_feasible_alpha"] * 100.0
    fdr10 = d["conformal_modernbert"]["alpha_spending_fdr"]["alpha_10pct"]["test_empirical_fdr"] * 100.0
    note = (
        f"Conformal Audit (cal n=430 -> test n=550):\n"
        f"- Alpha-Spending FDR @ 10% -> {fdr10:.2f}% test FDR\n"
        f"- SCRC-I (Eqs. 17-22) vacuous: min alpha = {scrc_min:.1f}%\n"
        f"- 10% AD stratified prod FDR point = 0.48%"
    )
    ax2.text(
        0.97, 0.05, note, transform=ax2.transAxes, fontsize=8.0,
        va="bottom", ha="right", bbox={"boxstyle": "round,pad=0.45", "facecolor": "#ffffff", "edgecolor": "#94a3b8", "alpha": 0.95},
    )

    ax2.set_xlim(1.3, 10.6)
    ax2.set_ylim(0.0, 10.6)
    ax2.set_xlabel("Target Marginal False-Ad Rate SLA alpha (%)")
    ax2.set_ylabel("Realized Out-of-Sample test_eval FAR (%)")
    ax2.set_title("B. Finite-Sample LTT Risk Control & INT4 Tail-Drift Audit")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "ConvAdBench: Sub-50ms Decoupled Conversational Ad Sidecar Pareto Frontier & Conformal Risk Control",
        fontsize=13, fontweight="bold", color="#0f172a", y=0.95,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"[plot] Saved flagship Figure 1 to {out_png} and {out_svg}")


def plot_systems_crossover(day7_path: Path, out_png: Path, out_svg: Path) -> None:
    setup_style()
    d = json.loads(day7_path.read_text(encoding="utf-8"))
    mb = d["modernbert_onnx_fp16"]
    qw = d["qwen3_06b_q8_llamacpp"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=300)
    fig.subplots_adjust(wspace=0.25, top=0.83, bottom=0.15, left=0.07, right=0.98)

    # Panel A: Turn-2 -> Turn-16 Session-Length Prefix-Cache Crossover
    keys = ["turn_2_90tok", "turn_4_180tok", "turn_8_380tok", "turn_16_760tok"]
    turns = [2, 4, 8, 16]
    mb_p50 = [mb["session_length_scaling"][k]["p50_ms"] for k in keys]
    mb_p99 = [mb["session_length_scaling"][k]["p99_ms"] for k in keys]
    qw_p50 = [qw["session_prefix_cached"][k]["prefix_cached_p50_ms"] for k in keys]
    qw_p99 = [qw["session_prefix_cached"][k]["prefix_cached_p99_ms"] for k in keys]

    ax1.plot(turns, mb_p50, marker="o", color="#0f766e", linewidth=2.2, label="ModernBERT ONNX FP16 p50 (no KV cache)")
    ax1.fill_between(turns, mb_p50, mb_p99, color="#0f766e", alpha=0.15, label="ModernBERT p50-p99 band")
    ax1.plot(turns, qw_p50, marker="s", color="#2563eb", linewidth=2.2, label="Qwen3-0.6B Q8_0 p50 (KV prefix cached)")
    ax1.fill_between(turns, qw_p50, qw_p99, color="#2563eb", alpha=0.15, label="Qwen3-0.6B Q8_0 p50-p99 band")

    ax1.annotate(
        "2.6x faster at Turn 16\n(7.4 ms vs 19.1 ms)",
        xy=(16, 7.38), xytext=(9.8, 10.6),
        fontsize=8.5, fontweight="bold", color="#1d4ed8",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#eff6ff", "edgecolor": "#93c5fd", "alpha": 0.95},
        arrowprops={"arrowstyle": "->", "color": "#2563eb", "lw": 1.2},
    )
    ax1.set_xticks(turns)
    ax1.set_xticklabels(["Turn 2\n(90 tok)", "Turn 4\n(180 tok)", "Turn 8\n(380 tok)", "Turn 16\n(760 tok)"])
    ax1.set_ylabel("Incremental Gate Latency on RTX 3070 Ti (ms)")
    ax1.set_title("A. Sticky-Session Prefix-Cache Crossover (Turn 2 to Turn 16)")
    ax1.set_ylim(0, 23)
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel B: Cold Concurrent Throughput (QPS / RTX 3070 Ti)
    labels = ["ModernBERT\nGate (b=1)", "ModernBERT\nGate (b=8)", "ModernBERT\nGate (b=32)", "Qwen3-Q8\n(1 worker)", "Qwen3-Q8\n(4 workers)", "Qwen3-Q8\n(8 workers)"]
    qps = [
        mb["gate_qps"]["batch_1"]["throughput_qps"],
        mb["gate_qps"]["batch_8"]["throughput_qps"],
        mb["gate_qps"]["batch_32"]["throughput_qps"],
        qw["concurrent_qps"]["workers_1"]["throughput_qps"],
        qw["concurrent_qps"]["workers_4"]["throughput_qps"],
        qw["concurrent_qps"]["workers_8"]["throughput_qps"],
    ]
    colors = ["#5eead4", "#14b8a6", "#0f766e", "#93c5fd", "#3b82f6", "#1d4ed8"]
    bars = ax2.bar(range(len(labels)), qps, color=colors, edgecolor="#0f172a", linewidth=0.7)
    for bar, val in zip(bars, qps):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 10, f"{val:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=8.3)
    ax2.set_ylabel("Cold-Prompt Throughput (Queries / sec / GPU)")
    ax2.set_title("B. Cold Concurrent Throughput (4.4x Encoder Advantage)")
    ax2.set_ylim(0, 465)
    ax2.grid(True, axis="y")

    fig.suptitle(
        "ConvAdBench Systems Regime Crossover: Bidirectional Encoder vs. Prefix-Cached 0.6B Causal Gate (RTX 3070 Ti)",
        fontsize=12.5, fontweight="bold", color="#0f172a", y=0.95,
    )
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    plt.close(fig)
    print(f"[plot] Saved systems crossover Figure 2 to {out_png} and {out_svg}")


def main() -> None:
    art = Path("artifacts")
    pub = Path(r"C:\Users\User\Desktop\COMP\Personal\portfolio\public\convad")
    pub.mkdir(parents=True, exist_ok=True)

    f1_png = art / "convadbench_pareto_conformal.png"
    f1_svg = art / "convadbench_pareto_conformal.svg"
    f2_png = art / "convadbench_systems_crossover.png"
    f2_svg = art / "convadbench_systems_crossover.svg"

    plot_flagship_pareto_and_conformal(art / "day6_locked_test_report.json", f1_png, f1_svg)
    plot_systems_crossover(art / "day7_systems_scaling.json", f2_png, f2_svg)

    for src in (f1_png, f2_png):
        shutil.copy2(src, pub / src.name)
    print(f"[copy] Synced figures to {pub}")


if __name__ == "__main__":
    main()
