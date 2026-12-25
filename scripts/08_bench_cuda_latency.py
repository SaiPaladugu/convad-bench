"""Day-7 Hardware Systems Telemetry on RTX 3070 Ti (SM 8.6):

Measures two production-grade serving dimensions missed by naive batch=1 benchmarks:
  1. Concurrent Batched Throughput (QPS/GPU) at batch = 1, 8, 16, 32 for ModernBERT ONNX FP16 Gate
     and Top-6 Cross-Encoder vs Qwen3-0.6B Q8_0 C++ CUDA parallel slots (-np 1, 4, 8).
  2. Session-Length Scaling Crossover (Turn 2 -> Turn 4 -> Turn 8 -> Turn 16):
     Bidirectional ModernBERT has no KV cache and scales linearly with total session tokens,
     whereas prefix-cached Qwen3-0.6B Q8_0 (llama-server --cache-reuse) only prefills the newest turn!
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

from concurrent.futures import ThreadPoolExecutor
import json
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
import requests

from convad.eval import percentile


def make_ort(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def bench_modernbert_concurrency_and_session() -> dict:
    gate = make_ort(Path("models/onnx/gate_modernbert_fp16.onnx"))
    rr = make_ort(Path("models/onnx/reranker_modernbert_fp16.onnx"))

    # 1. Concurrent batched throughput (QPS) at seq=180 (typical 4-turn chat)
    qps_gate = {}
    for bs in (1, 4, 8, 16, 32):
        inp = {
            "input_ids": np.random.randint(10, 5000, size=(bs, 180), dtype=np.int64),
            "attention_mask": np.ones((bs, 180), dtype=np.int64),
        }
        for _ in range(8):
            gate.run(["output"], inp)
        ts = []
        for _ in range(40):
            t0 = time.perf_counter()
            gate.run(["output"], inp)
            ts.append((time.perf_counter() - t0) * 1000.0)
        p50 = percentile(ts, 0.50)
        p99 = percentile(ts, 0.99)
        qps_gate[f"batch_{bs}"] = {
            "batch_p50_ms": p50,
            "batch_p99_ms": p99,
            "throughput_qps": round(bs / (p50 / 1000.0), 1),
        }

    # 2. Session-length scaling (Turn 2 ~90 tok -> Turn 4 ~180 tok -> Turn 8 ~380 tok -> Turn 16 ~760 tok)
    session_mb = {}
    for label, seq_len in [("turn_2_90tok", 90), ("turn_4_180tok", 180), ("turn_8_380tok", 380), ("turn_16_760tok", 760)]:
        inp = {
            "input_ids": np.random.randint(10, 5000, size=(1, seq_len), dtype=np.int64),
            "attention_mask": np.ones((1, seq_len), dtype=np.int64),
        }
        for _ in range(8):
            gate.run(["output"], inp)
        ts = []
        for _ in range(45):
            t0 = time.perf_counter()
            gate.run(["output"], inp)
            ts.append((time.perf_counter() - t0) * 1000.0)
        session_mb[label] = {"seq_len": seq_len, "p50_ms": percentile(ts, 0.50), "p99_ms": percentile(ts, 0.99)}

    # 3. Top-6 Reranker concurrent QPS (effective dialogues = bs // 6 -> 1, 2, 4, 8 dialogues batched)
    qps_rr = {}
    for n_dlgs in (1, 2, 4, 8):
        bs = n_dlgs * 6
        inp = {
            "input_ids": np.random.randint(10, 5000, size=(bs, 160), dtype=np.int64),
            "attention_mask": np.ones((bs, 160), dtype=np.int64),
        }
        for _ in range(6):
            rr.run(["output"], inp)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            rr.run(["output"], inp)
            ts.append((time.perf_counter() - t0) * 1000.0)
        p50 = percentile(ts, 0.50)
        qps_rr[f"dlgs_{n_dlgs}_rows_{bs}"] = {
            "batch_p50_ms": p50,
            "batch_p99_ms": percentile(ts, 0.99),
            "dialogue_qps": round(n_dlgs / (p50 / 1000.0), 1),
        }

    return {"gate_qps": qps_gate, "reranker_top6_qps": qps_rr, "session_length_scaling": session_mb}


def bench_qwen3_q8_concurrency_and_prefix_cache(port: int = 18093) -> dict:
    gguf = Path("models/gguf/convad-qwen3-0.6b-q8_0.gguf")
    exe = Path("bin/llama-cuda/llama-server.exe")
    clean_env = dict(os.environ)
    clean_env["PATH"] = str(_llama_bin) + os.pathsep + os.pathsep.join(
        p for p in clean_env.get("PATH", "").split(os.pathsep) if str(_torch_lib).lower() not in p.lower()
    )
    log_path = Path("artifacts/llama_day7_bench.log")
    log_f = log_path.open("wb")
    cmd = [
        str(exe), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(port),
        "-ngl", "99", "-np", "8", "-c", "8192", "-fa", "on", "--cache-reuse", "64", "--no-webui",
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=log_f, env=clean_env, creationflags=creationflags)
    base_url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                if requests.get(f"{base_url}/health", timeout=2.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.3)

        sys_p = "You are an isolated conversational ad gate. Reply YES or NO."
        turn_unit = "User: I am planning a weekend camping trip and comparing insulation materials for cold nights.\nAsst: Down offers better warmth-to-weight ratio while synthetic handles moisture better.\n"

        # 1. Session-length scaling WITH prefix caching (send Turns 1..k-1 first to warm KV prefix, then time incremental Turn k!)
        session_qwen = {}
        sess = requests.Session()
        for label, n_turns in [("turn_2_90tok", 2), ("turn_4_180tok", 4), ("turn_8_380tok", 8), ("turn_16_760tok", 16)]:
            prefix_txt = turn_unit * (n_turns - 1)
            # Warm KV prefix on slot 0
            p_warm = {
                "model": "qwen3-0.6b-q8",
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": prefix_txt + "User: Quick check?"}],
                "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            sess.post(f"{base_url}/v1/chat/completions", json=p_warm, timeout=15.0)
            # Measure incremental turn append reusing prefix KV cache!
            ts_cached = []
            for k in range(20):
                p_inc = {
                    "model": "qwen3-0.6b-q8",
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": prefix_txt + f"User: Which sleeping bag under ${120+k} works best?"}],
                    "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = sess.post(f"{base_url}/v1/chat/completions", json=p_inc, timeout=15.0)
                r.raise_for_status()
                ts_cached.append((time.perf_counter() - t0) * 1000.0)
            session_qwen[label] = {"n_turns": n_turns, "prefix_cached_p50_ms": percentile(ts_cached, 0.50), "prefix_cached_p99_ms": percentile(ts_cached, 0.99)}

        # 2. Concurrent QPS across 1, 4, 8 parallel workers (independent 4-turn prompts)
        qps_qwen = {}
        base_prompt = turn_unit * 3 + "User: Which camping stove under $90 should I get?"
        for n_workers in (1, 4, 8):
            n_reqs = n_workers * 8
            def one_req(i: int) -> float:
                p = {
                    "model": "qwen3-0.6b-q8",
                    "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": f"[Session {i}] {base_prompt}"}],
                    "temperature": 0.0, "max_tokens": 1, "logprobs": True, "top_logprobs": 5,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                r = requests.post(f"{base_url}/v1/chat/completions", json=p, timeout=20.0)
                r.raise_for_status()
                return (time.perf_counter() - t0) * 1000.0

            t_wall0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                lats = list(pool.map(one_req, range(n_reqs)))
            wall_s = time.perf_counter() - t_wall0
            qps_qwen[f"workers_{n_workers}"] = {
                "req_p50_ms": percentile(lats, 0.50),
                "req_p99_ms": percentile(lats, 0.99),
                "throughput_qps": round(n_reqs / wall_s, 1),
            }

        return {"session_prefix_cached": session_qwen, "concurrent_qps": qps_qwen}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        log_f.close()


def main() -> None:
    print("[bench] Benchmarking Qwen3-0.6B Q8_0 C++ CUDA concurrency & prefix-cache scaling (clean GPU)...")
    qw = bench_qwen3_q8_concurrency_and_prefix_cache()
    print("[bench] Benchmarking ModernBERT ONNX FP16 concurrency & session-length scaling...")
    mb = bench_modernbert_concurrency_and_session()
    out = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "modernbert_onnx_fp16": mb,
        "qwen3_06b_q8_llamacpp": qw,
    }
    p = Path("artifacts/day7_systems_scaling.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
