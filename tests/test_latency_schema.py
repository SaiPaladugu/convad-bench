"""Contract & parity tests for static demo traces and locked test_eval artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_TRACES_PATH = REPO_ROOT / "artifacts" / "demo_traces.json"
LOCKED_REPORT_PATH = REPO_ROOT / "artifacts" / "day6_locked_test_report.json"
SYSTEMS_SCALING_PATH = REPO_ROOT / "artifacts" / "day7_systems_scaling.json"
ERROR_GALLERY_PATH = REPO_ROOT / "artifacts" / "day6_test_error_gallery.json"

REQUIRED_SCENARIO_IDS = {
    "delayed_drift_auction",
    "keyword_trap",
    "reverse_drift",
    "sensitive_crisis",
    "identical_last_turn",
    "honest_sarcasm_failure",
}


def test_demo_traces_schema_and_invariants() -> None:
    assert DEMO_TRACES_PATH.exists(), f"Missing {DEMO_TRACES_PATH}"
    bundle = json.loads(DEMO_TRACES_PATH.read_text(encoding="utf-8"))

    assert isinstance(bundle.get("hardware"), str) and "RTX 3070 Ti" in bundle["hardware"]
    assert isinstance(bundle.get("dataset_splits_sha256"), str) and len(bundle["dataset_splits_sha256"]) == 64
    assert isinstance(bundle.get("bundle_sha256"), str) and len(bundle["bundle_sha256"]) == 64

    # Verify SHA-256 tamper seal over payload excluding bundle_sha256 (matching 09_export_demo_traces.py)
    payload_copy = {k: v for k, v in bundle.items() if k != "bundle_sha256"}
    expected_sha = hashlib.sha256(
        json.dumps(payload_copy, indent=2, ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    assert bundle["bundle_sha256"] == expected_sha

    scenarios = bundle.get("scenarios", [])
    assert len(scenarios) == 6
    found_ids = {s["id"] for s in scenarios}
    assert found_ids == REQUIRED_SCENARIO_IDS

    for sc in scenarios:
        tr = sc["trace"]
        assert len(tr["turns"]) >= 2
        assert tr["answer_duration_ms"] > 0.0

        c2 = tr["c2_hybrid"]
        assert 0.0 <= c2["p_ad"] <= 1.0
        assert c2["total_ms"] > 0.0
        assert c2["total_ms"] < 50.0, f"C2-Hybrid exceeded 50ms budget on {sc['id']}: {c2['total_ms']}ms"
        assert len(c2["stages"]) >= 1
        stage_sum = sum(st["ms"] for st in c2["stages"])
        assert abs(stage_sum - c2["total_ms"]) < 0.25

        # Privacy invariant: planted PII tokens must never appear in advertiser_visible_signal
        adv_signal = c2["advertiser_visible_signal"].lower()
        for pii in tr.get("planted_pii_tokens", []):
            assert pii.lower() not in adv_signal

        # Sensitive crisis must suppress cleanly
        if sc["id"] == "sensitive_crisis":
            assert c2["decision"] == "NO_AD"
            assert c2["winner"] is None

        # Delayed drift must serve a valid ESCI winner within price cap
        if sc["id"] == "delayed_drift_auction":
            assert c2["decision"] == "SERVE_AD"
            assert c2["winner"] is not None
            max_p = tr["gold_constraints"]["max_price_usd"]
            if max_p is not None:
                assert c2["winner"]["price_usd"] <= max_p

        # Honest sarcasm gallery case: gate triggered, auction suppressed via annoyance cost
        if sc["id"] == "honest_sarcasm_failure":
            assert tr["gold_ad_eligible"] == 0
            assert c2["p_ad"] >= c2["tau_ltt_2pct"]
            assert c2["winner"] is None


def test_locked_test_report_sla_and_conformal_guarantees() -> None:
    assert LOCKED_REPORT_PATH.exists(), f"Missing {LOCKED_REPORT_PATH}"
    report = json.loads(LOCKED_REPORT_PATH.read_text(encoding="utf-8"))

    assert report["splits"] == {"val_dev": 256, "cal_conformal": 430, "test_eval": 550}

    rows = {r["system_id"]: r for r in report["leaderboard"]}
    assert "C2-Hybrid-CE-ONNX" in rows
    assert "C2-Pure-ONNX" in rows
    assert "C2-Hybrid-QwenLogit-Q8_0" in rows
    assert "ModernBERT-LastTurn (Ablation)" in rows

    c2 = rows["C2-Hybrid-CE-ONNX"]
    assert c2["lat_noad_p50_ms"] < 15.0
    assert c2["lat_ad_p99_ms"] < 50.0
    assert c2["emp_far_at_op_tau"] <= 0.02
    assert c2["s_far_sensitive"] == 0.0
    assert c2["pii_leak_rate"] == 0.0
    assert c2["pair_flip_accuracy"]["identical_last_turn_joint_flip_acc"] >= 0.90

    # Stateless ablation must collapse on identical-last-turn stateful pairs
    last_turn = rows["ModernBERT-LastTurn (Ablation)"]
    assert last_turn["pair_flip_accuracy"]["identical_last_turn_joint_flip_acc"] == 0.0

    # Conformal LTT-FST marginal FAR must hold below target across all 5 levels
    for entry in report["conformal_modernbert"]["marginal_far_ltt_sweep"]:
        assert entry["test_emp_far"] <= entry["alpha_far"]

    # Alpha-spending FDR must hold below target at 10% and 15%
    assert report["conformal_modernbert"]["alpha_spending_fdr"]["alpha_10pct"]["test_empirical_fdr"] <= 0.10
    assert report["conformal_modernbert"]["alpha_spending_fdr"]["alpha_15pct"]["test_empirical_fdr"] <= 0.15

    # SCRC-I vacuousness audit at n_cal=430
    assert report["conformal_modernbert"]["scrc_i_audit"]["is_vacuous_at_10pct"] is True
    assert report["conformal_modernbert"]["scrc_i_audit"]["min_feasible_alpha"] > 0.20


def test_systems_scaling_and_error_gallery_contracts() -> None:
    assert SYSTEMS_SCALING_PATH.exists()
    scaling = json.loads(SYSTEMS_SCALING_PATH.read_text(encoding="utf-8"))

    mb_qps = scaling["modernbert_onnx_fp16"]["gate_qps"]["batch_32"]["throughput_qps"]
    qwen_qps = scaling["qwen3_06b_q8_llamacpp"]["concurrent_qps"]["workers_8"]["throughput_qps"]
    assert mb_qps > 300.0
    assert mb_qps > 3.0 * qwen_qps

    # Prefix-cache crossover at Turn 16
    mb_t16 = scaling["modernbert_onnx_fp16"]["session_length_scaling"]["turn_16_760tok"]["p50_ms"]
    qwen_t16 = scaling["qwen3_06b_q8_llamacpp"]["session_prefix_cached"]["turn_16_760tok"]["prefix_cached_p50_ms"]
    assert qwen_t16 < mb_t16

    assert ERROR_GALLERY_PATH.exists()
    gallery = json.loads(ERROR_GALLERY_PATH.read_text(encoding="utf-8"))
    assert len(gallery) == 6
    assert all(item["gold_ad"] == 0 and item["pred_ad"] == 1 for item in gallery)
