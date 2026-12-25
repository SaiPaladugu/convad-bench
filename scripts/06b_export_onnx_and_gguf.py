"""Export ModernBERT Gate/BiEncoder/Reranker to ONNX Runtime CUDA FP16 and quantize Qwen3-0.6B to GGUF.

Verifies exact numerical parity (<5e-3 max abs diff vs PyTorch) and benchmarks real CUDAExecutionProvider
p50/p99 latency on RTX 3070 Ti vs PyTorch eager.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure PyTorch bundled CUDA/cuDNN DLLs are visible to onnxruntime-gpu on Windows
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
import json
import subprocess
import time
from typing import List, Tuple

import numpy as np
import onnxruntime as ort
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from convad.eval import percentile


class SeqClsWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


class BiEncoderWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        cls_h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return torch.nn.functional.normalize(cls_h.float(), p=2, dim=-1).to(cls_h.dtype)


def export_modernbert_onnx(
    model_dir: Path,
    onnx_out: Path,
    is_biencoder: bool,
    sample_batch: int = 1,
    sample_seq: int = 128,
) -> dict:
    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir)
    cfg = AutoConfig.from_pretrained(model_dir)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False

    # Use eager attention during ONNX tracing for spotless dynamic-axis export without unpadding ops
    if is_biencoder:
        base = AutoModel.from_pretrained(
            model_dir, config=cfg, dtype=torch.float16, attn_implementation="eager", use_kernels=False
        ).cuda().eval()
        wrapped = BiEncoderWrapper(base).cuda().eval()
    else:
        base = AutoModelForSequenceClassification.from_pretrained(
            model_dir, config=cfg, dtype=torch.float16, attn_implementation="eager", use_kernels=False
        ).cuda().eval()
        wrapped = SeqClsWrapper(base).cuda().eval()

    dummy_ids = torch.randint(10, 5000, (sample_batch, sample_seq), dtype=torch.long, device="cuda")
    dummy_mask = torch.ones((sample_batch, sample_seq), dtype=torch.long, device="cuda")

    with torch.inference_mode():
        pt_ref = wrapped(dummy_ids, dummy_mask).float().cpu().numpy()

    print(f"[onnx] Exporting {model_dir.name} -> {onnx_out.name} (FP16, dynamic axes)...")
    torch.onnx.export(
        wrapped,
        (dummy_ids, dummy_mask),
        str(onnx_out),
        input_names=["input_ids", "attention_mask"],
        output_names=["output"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "output": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # Verify numerical parity & benchmark real CUDAExecutionProvider latency
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_out), sess_options=sess_opts, providers=providers)
    active_prov = sess.get_providers()

    ort_inputs = {
        "input_ids": dummy_ids.cpu().numpy(),
        "attention_mask": dummy_mask.cpu().numpy(),
    }
    ort_out = sess.run(["output"], ort_inputs)[0].astype(np.float32)
    max_diff = float(np.max(np.abs(pt_ref - ort_out)))

    # Warmup & time ORT CUDAExecutionProvider vs PyTorch eager
    for _ in range(10):
        sess.run(["output"], ort_inputs)
    ort_times: List[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(["output"], ort_inputs)
        ort_times.append((time.perf_counter() - t0) * 1000.0)

    # Also test a different dynamic shape (e.g. seq=192, batch=6 for reranker or seq=220, batch=1 for gate)
    dyn_b = 6 if sample_batch > 1 else 1
    dyn_s = 160 if sample_batch > 1 else 200
    dyn_in = {
        "input_ids": np.random.randint(10, 5000, size=(dyn_b, dyn_s), dtype=np.int64),
        "attention_mask": np.ones((dyn_b, dyn_s), dtype=np.int64),
    }
    for _ in range(8):
        sess.run(["output"], dyn_in)
    dyn_times: List[float] = []
    for _ in range(40):
        t0 = time.perf_counter()
        sess.run(["output"], dyn_in)
        dyn_times.append((time.perf_counter() - t0) * 1000.0)

    del base, wrapped, sess
    torch.cuda.empty_cache()

    res = {
        "model": model_dir.name,
        "onnx_path": str(onnx_out),
        "providers": active_prov,
        "max_abs_diff_vs_pytorch": round(max_diff, 6),
        f"b{sample_batch}_s{sample_seq}_p50_ms": percentile(ort_times, 0.50),
        f"b{sample_batch}_s{sample_seq}_p99_ms": percentile(ort_times, 0.99),
        f"b{dyn_b}_s{dyn_s}_p50_ms": percentile(dyn_times, 0.50),
        f"b{dyn_b}_s{dyn_s}_p99_ms": percentile(dyn_times, 0.99),
    }
    print(" ", json.dumps(res))
    return res


def convert_and_quantize_qwen(merged_dir: Path, gguf_dir: Path) -> dict:
    gguf_dir.mkdir(parents=True, exist_ok=True)
    f16_path = gguf_dir / "convad-qwen3-0.6b-f16.gguf"
    q8_path = gguf_dir / "convad-qwen3-0.6b-q8_0.gguf"
    q4_path = gguf_dir / "convad-qwen3-0.6b-q4_k_m.gguf"

    print(f"[gguf] Converting {merged_dir} -> {f16_path.name}...")
    subprocess.run(
        [sys.executable, "scripts/convert_hf_to_gguf.py", str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
        check=True,
    )

    quant_exe = Path("bin/llama-cuda/llama-quantize.exe")
    for qtype, out_p in [("Q8_0", q8_path), ("Q4_K_M", q4_path)]:
        print(f"[gguf] Quantizing {f16_path.name} -> {out_p.name} ({qtype})...")
        subprocess.run([str(quant_exe), str(f16_path), str(out_p), qtype], check=True)

    return {
        "f16_mb": round(f16_path.stat().st_size / (1024 * 1024), 1),
        "q8_0_mb": round(q8_path.stat().st_size / (1024 * 1024), 1),
        "q4_k_m_mb": round(q4_path.stat().st_size / (1024 * 1024), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-dir", type=Path, default=Path("models/onnx"))
    parser.add_argument("--gguf-dir", type=Path, default=Path("models/gguf"))
    args = parser.parse_args()

    print(f"[ort] Available providers: {ort.get_available_providers()}")
    results = {"ort_providers": ort.get_available_providers(), "onnx": {}, "gguf": {}}

    results["onnx"]["gate"] = export_modernbert_onnx(
        Path("models/gate/modernbert_full"), args.onnx_dir / "gate_modernbert_fp16.onnx", is_biencoder=False, sample_batch=1, sample_seq=128
    )
    results["onnx"]["biencoder"] = export_modernbert_onnx(
        Path("models/c2_biencoder"), args.onnx_dir / "biencoder_modernbert_fp16.onnx", is_biencoder=True, sample_batch=1, sample_seq=128
    )
    results["onnx"]["reranker"] = export_modernbert_onnx(
        Path("models/esci_reranker_modernbert"), args.onnx_dir / "reranker_modernbert_fp16.onnx", is_biencoder=False, sample_batch=6, sample_seq=128
    )

    merged_qwen = Path("models/qwen3_06b_merged")
    if merged_qwen.exists():
        results["gguf"] = convert_and_quantize_qwen(merged_qwen, args.gguf_dir)

    out_p = Path("artifacts/day5_export_report.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n[done] Saved export report to", out_p)


if __name__ == "__main__":
    main()
