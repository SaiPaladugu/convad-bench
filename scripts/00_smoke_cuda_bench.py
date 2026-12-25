"""Day-1 Hour-1 real RTX 3070 Ti CUDA latency smoke test.

Measures actual loaded models (zero proxies) on this machine:
  1. Alibaba-NLP/gte-modernbert-base (attn_implementation="sdpa", reference_compile=False)
  2. Qwen/Qwen3-0.6B (enable_thinking=False): 0-decode single-pass logit scoring vs 30-tok JSON decode
"""

from __future__ import annotations

import os
import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import json
import statistics
from pathlib import Path
from typing import List

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer


def pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 2)


def bench_modernbert(device: str = "cuda") -> dict:
    model_id = "Alibaba-NLP/gte-modernbert-base"
    print(f"[bench] Loading {model_id} (sdpa, reference_compile=False)...")
    tok = AutoTokenizer.from_pretrained(model_id)
    cfg = AutoConfig.from_pretrained(model_id)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    model = AutoModel.from_pretrained(
        model_id,
        config=cfg,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(device).eval()

    chat_sample = (
        "User: I've been training for a half marathon and my knees ache after 10k.\n"
        "Assistant: Consider checking your cadence, strength work, and shoe cushioning.\n"
        "User: Okay, which stability running shoes under $160 work well for flat feet? No Nike please."
    )
    cand_pair = (chat_sample, "Brooks Adrenaline GTS 23 Stability Running Shoe | Price: $139.95 | Brand: Brooks")

    def time_fn(fn, n_warmup: int = 8, n_runs: int = 40) -> List[float]:
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        times: List[float] = []
        for _ in range(n_runs):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        return times

    with torch.inference_mode():
        # Stage 1 gate / bi-encoder batch=1 (including tokenization in separate wall check)
        enc1 = tok(chat_sample, return_tensors="pt", truncation=True, max_length=384).to(device)
        t_b1 = time_fn(lambda: model(**enc1))

        # Stage 3 reranker proxy: batch=10 pairs (seq<=256)
        enc10 = tok([cand_pair] * 10, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        t_b10 = time_fn(lambda: model(**enc10))

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {
        "model": model_id,
        "b1_seq_len": int(enc1["input_ids"].shape[1]),
        "b1_p50_ms": pct(t_b1, 0.50),
        "b1_p99_ms": pct(t_b1, 0.99),
        "b10_seq_len": int(enc10["input_ids"].shape[1]),
        "b10_p50_ms": pct(t_b10, 0.50),
        "b10_p99_ms": pct(t_b10, 0.99),
        "peak_vram_mb": vram_mb,
    }


def bench_qwen3_06b(device: str = "cuda") -> dict:
    model_id = "Qwen/Qwen3-0.6B"
    print(f"[bench] Loading {model_id} (FP16, enable_thinking=False)...")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        attn_implementation="sdpa",
    ).to(device).eval()

    messages = [
        {"role": "system", "content": "Decide if an ad should be shown. Reply YES or NO."},
        {
            "role": "user",
            "content": (
                "Turn 1: I've been training for a half marathon and my knees ache.\n"
                "Turn 2: Which stability running shoes under $160 work for flat feet? No Nike please."
            ),
        },
    ]
    prompt_gate = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp_gate = tok(prompt_gate, return_tensors="pt").to(device)

    # 10-candidate rerank single-pass prompt (~650-900 tokens)
    cand_block = "\n".join(
        f"{i+1}. Brooks Stability Running Shoe Model {i} | Price: ${120+i*5}.99 | Brand: Brooks | Cushioning for flat feet"
        for i in range(10)
    )
    inp_rerank = tok(prompt_gate + "\nCandidates:\n" + cand_block + "\nBest match:", return_tensors="pt").to(device)

    def time_fn(fn, n_warmup: int = 5, n_runs: int = 25) -> List[float]:
        for _ in range(n_warmup):
            fn()
        torch.cuda.synchronize()
        times: List[float] = []
        for _ in range(n_runs):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times.append(ev0.elapsed_time(ev1))
        return times

    with torch.inference_mode():
        t_logit_gate = time_fn(lambda: model(**inp_gate, use_cache=False))
        t_logit_rerank = time_fn(lambda: model(**inp_rerank, use_cache=False))
        t_json_30 = time_fn(
            lambda: model.generate(
                **inp_gate,
                max_new_tokens=30,
                min_new_tokens=30,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
            ),
            n_warmup=2,
            n_runs=10,
        )

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return {
        "model": model_id,
        "gate_seq_len": int(inp_gate["input_ids"].shape[1]),
        "logit_gate_p50_ms": pct(t_logit_gate, 0.50),
        "logit_gate_p99_ms": pct(t_logit_gate, 0.99),
        "rerank10_seq_len": int(inp_rerank["input_ids"].shape[1]),
        "logit_rerank10_p50_ms": pct(t_logit_rerank, 0.50),
        "logit_rerank10_p99_ms": pct(t_logit_rerank, 0.99),
        "json30_decode_p50_ms": pct(t_json_30, 0.50),
        "json30_decode_p99_ms": pct(t_json_30, 0.99),
        "peak_vram_mb": vram_mb,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required for smoke benchmark."
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "modernbert": bench_modernbert(),
        "qwen3_06b": bench_qwen3_06b(),
    }
    out = Path("artifacts/day1_smoke_cuda_bench.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
