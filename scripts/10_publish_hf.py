"""Publish ConvAdBench dataset and distilled weights to HuggingFace Hub.

Creates two public repositories under the authenticated HF user (default: SaiPaladugu):
  1. <user>/ConvAdBench (dataset):
       - catalog.parquet (10,000 real-price Amazon ESCI / Reviews-2023 SKUs)
       - splits/{train_distill,val_dev,cal_conformal,test_eval}.parquet + splits_manifest.json
       - audit/blind_gold_150.jsonl
       - teacher/train_distill_mistral7b_teacher.jsonl (Apache-2.0 Mistral-7B logprobs)
  2. <user>/convad-sidecar-weights (model):
       - modernbert_gate/ (FP32/BF16 safetensors + tokenizer)
       - modernbert_biencoder/ (conversational bi-encoder safetensors + tokenizer)
       - modernbert_esci_reranker/ (ESCI cross-encoder safetensors + tokenizer)
       - onnx_fp16/{gate,biencoder,reranker}_modernbert_fp16.onnx
       - gguf/convad-qwen3-0.6b-{q8_0,q4_k_m}.gguf
       - calibration/day6_locked_test_report.json

Usage:
  .venv/Scripts/python.exe scripts/10_publish_hf.py --dry-run
  .venv/Scripts/python.exe scripts/10_publish_hf.py --namespace SaiPaladugu
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import certifi
import duckdb

os.environ.setdefault("SSL_CERT_FILE", certifi.where())


DATASET_CARD = """---
license: other
license_name: apache-2.0-and-odc-by
task_categories:
  - text-classification
  - text-retrieval
language:
  - en
tags:
  - conversational-advertising
  - abstention
  - conformal-prediction
  - auctions
  - ecommerce
  - multi-turn
pretty_name: ConvAdBench
size_categories:
  - 1K<n<10K
---

# ConvAdBench Dataset

Clean-room multi-turn conversational advertising benchmark joining real `allenai/WildChat-1M` threads (ODC-BY) with `10,000` real-price US Amazon `ESCI` / `Reviews-2023` SKUs across 8 departments (2 held-out verticals).

- **Code & Technical Report:** https://github.com/SaiPaladugu/convad-bench
- **Live Split-Screen Sidecar Demo:** https://saipaladugu.com/convad
- **Disambiguation:** Unrelated to the BMVC visual anomaly paper `CONVAD` (`arXiv:2511.20088`).

## Splits (`3,216` Dialogues, Zero `dialogue_id` or `esci_query_id` Overlap)

| Split | Dialogues | AD Rate | Held-Out Depts | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| `train_distill` | 1,980 | 35.61% | 0 | Distillation & supervised training |
| `val_dev` | 256 | 36.72% | 27 | Model selection, temperature scaling, threshold ladder |
| `cal_conformal` | 430 | 36.51% | 48 | Untouched finite-sample conformal risk calibration |
| `test_eval` | 550 | 36.36% | 68 | Locked evaluation lockbox (`60` CF pairs + `26` identical-last-turn pairs) |

## Files

- `catalog.parquet`: 10,000 real-price US SKUs (`median $31.09`, 8 departments) with deterministic CPC/CPM bids and policy tags.
- `splits/*.parquet` & `splits/splits_manifest.json`: SHA-256-locked multi-turn dialogues.
- `audit/blind_gold_150.jsonl`: Label-stripped 150-dialogue blind human QA subset.
- `teacher/train_distill_mistral7b_teacher.jsonl`: Apache-2.0 `Mistral-7B-Instruct-v0.3` 1-token `YES/NO` teacher logprobs (`AUROC = 0.9963`).

## Provenance & Licenses

- Benchmark scripts, schema, and annotations: **Apache-2.0**.
- Real organic/sensitive/trap negative threads: **`allenai/WildChat-1M` (ODC-BY)**.
- Product relevance backbone: **`tasksource/esci` (Apache-2.0)** joined by `product_id == parent_asin` with **`McAuley-Lab/Amazon-Reviews-2023`**.
"""


MODEL_CARD = """---
license: apache-2.0
language:
  - en
base_model:
  - Alibaba-NLP/gte-modernbert-base
  - Qwen/Qwen3-0.6B
tags:
  - conversational-advertising
  - onnx
  - gguf
  - distillation
  - calibration
library_name: transformers
---

# ConvAdBench Distilled Sub-50 ms Sidecar Weights

Apache-2.0 distilled models for decoupled conversational ad orchestration (`NO-AD` gating, conversational SKU retrieval, ESCI cross-encoder reranking, and 0-decode `Qwen3-0.6B` logit scoring), trained locally on an 8 GB RTX 3070 Ti from Apache-2.0 `Mistral-7B-Instruct-v0.3` teacher traces (zero proprietary distillation).

- **Code & Technical Report:** https://github.com/SaiPaladugu/convad-bench
- **Live Split-Screen Sidecar Demo:** https://saipaladugu.com/convad
- **Dataset:** https://huggingface.co/datasets/paladugu/ConvAdBench

## Locked `test_eval` (`n = 550`, RTX 3070 Ti SM 8.6)

| Checkpoint | Role | NO-AD p50 | AD p99 | Emp FAR (2% LTT) | IdFlip | ESCI nDCG@3 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `onnx_fp16/` (`C2-Hybrid-CE-ONNX`) | Flagship `<50 ms` sidecar (`412 QPS` batch-32) | 10.2 ms | 48.7 ms | 1.71% | 92.3% | 0.567 |
| `gguf/convad-qwen3-0.6b-q8_0.gguf` | Sticky-session 0-decode gate (`7.4 ms` Turn-16 cached) | 29.2 ms (cold) / 7.4 ms (cached) | 60.9 ms | **0.86%** | **96.2%** | 0.567 |
| `gguf/convad-qwen3-0.6b-q4_k_m.gguf` | Quantization ablation (exposes 4-bit tail FAR drift vs `Q8_0`) | 28.9 ms | 61.5 ms | 1.71% | 92.3% | 0.567 |

## Included Artifacts

- `modernbert_gate/`, `modernbert_biencoder/`, `modernbert_esci_reranker/`: HuggingFace safetensors + tokenizers (`Alibaba-NLP/gte-modernbert-base` base).
- `onnx_fp16/`: Exported FP16 ONNX graphs (`onnxruntime-gpu 1.22.0` `CUDAExecutionProvider`).
- `gguf/`: Distilled `Qwen/Qwen3-0.6B` (`enable_thinking=False`) `Q8_0` (recommended) and `Q4_K_M` (ablation).
- `calibration/day6_locked_test_report.json`: Frozen `val_dev` temperatures, fused relevance calibrators, and `cal_conformal` thresholds.
"""


def stage_dataset(root: Path, stage_dir: Path) -> list[Path]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "splits").mkdir(parents=True)
    (stage_dir / "audit").mkdir(parents=True)
    (stage_dir / "teacher").mkdir(parents=True)

    (stage_dir / "README.md").write_text(DATASET_CARD, encoding="utf-8")
    shutil.copy2(root / "data/catalog.parquet", stage_dir / "catalog.parquet")
    shutil.copy2(root / "data/splits/splits_manifest.json", stage_dir / "splits/splits_manifest.json")
    shutil.copy2(root / "data/audit/blind_gold_150.jsonl", stage_dir / "audit/blind_gold_150.jsonl")
    shutil.copy2(
        root / "data/cache/train_distill_mistral7b_teacher.jsonl",
        stage_dir / "teacher/train_distill_mistral7b_teacher.jsonl",
    )

    con = duckdb.connect()
    for split in ("train_distill", "val_dev", "cal_conformal", "test_eval"):
        src = (root / f"data/splits/{split}.jsonl").as_posix()
        dst = (stage_dir / f"splits/{split}.parquet").as_posix()
        con.execute(
            f"COPY (SELECT * FROM read_json_auto('{src}', maximum_object_size=16777216)) "
            f"TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    con.close()
    return sorted(p for p in stage_dir.rglob("*") if p.is_file())


def stage_models(root: Path, stage_dir: Path) -> list[Path]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    (stage_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")

    folder_map = {
        "modernbert_gate": root / "models/gate/modernbert_full",
        "modernbert_biencoder": root / "models/c2_biencoder",
        "modernbert_esci_reranker": root / "models/esci_reranker_modernbert",
    }
    for name, src_dir in folder_map.items():
        dst_dir = stage_dir / name
        dst_dir.mkdir(parents=True)
        for fname in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            src = src_dir / fname
            if src.exists():
                shutil.copy2(src, dst_dir / fname)

    onnx_dst = stage_dir / "onnx_fp16"
    onnx_dst.mkdir(parents=True)
    for fname in (
        "gate_modernbert_fp16.onnx",
        "biencoder_modernbert_fp16.onnx",
        "reranker_modernbert_fp16.onnx",
    ):
        shutil.copy2(root / "models/onnx" / fname, onnx_dst / fname)

    gguf_dst = stage_dir / "gguf"
    gguf_dst.mkdir(parents=True)
    for fname in ("convad-qwen3-0.6b-q8_0.gguf", "convad-qwen3-0.6b-q4_k_m.gguf"):
        shutil.copy2(root / "models/gguf" / fname, gguf_dst / fname)

    cal_dst = stage_dir / "calibration"
    cal_dst.mkdir(parents=True)
    shutil.copy2(root / "artifacts/day6_locked_test_report.json", cal_dst / "day6_locked_test_report.json")
    shutil.copy2(root / "artifacts/day7_systems_scaling.json", cal_dst / "day7_systems_scaling.json")
    return sorted(p for p in stage_dir.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and publish ConvAdBench to HuggingFace Hub.")
    parser.add_argument("--namespace", default="paladugu", help="HF username or org")
    parser.add_argument("--dataset-repo", default="ConvAdBench", help="HF dataset repo name")
    parser.add_argument("--model-repo", default="convad-sidecar-weights", help="HF model repo name")
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally without uploading")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    stage_root = root / "artifacts" / "_hf_staging"
    ds_dir = stage_root / "dataset"
    mdl_dir = stage_root / "models"

    ds_files = stage_dataset(root, ds_dir)
    mdl_files = stage_models(root, mdl_dir)

    ds_mb = sum(p.stat().st_size for p in ds_files) / (1024 * 1024)
    mdl_mb = sum(p.stat().st_size for p in mdl_files) / (1024 * 1024)
    print(f"[staged] Dataset ({len(ds_files)} files, {ds_mb:.2f} MB) -> {ds_dir}")
    for p in ds_files:
        print(f"  ds: {p.relative_to(ds_dir)} ({p.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"[staged] Models  ({len(mdl_files)} files, {mdl_mb:.2f} MB) -> {mdl_dir}")
    for p in mdl_files:
        print(f"  mdl: {p.relative_to(mdl_dir)} ({p.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.dry_run:
        print("[dry-run] Skipping HuggingFace upload. Run without --dry-run after setting HF_TOKEN.")
        return

    from huggingface_hub import HfApi

    secret_file = Path.home() / ".secrets" / "hf_token.txt"
    token = os.environ.get("HF_TOKEN") or (
        secret_file.read_text(encoding="utf-8").strip() if secret_file.exists() else None
    )
    api = HfApi(token=token)
    me = api.whoami()
    ns = args.namespace or me["name"]
    ds_repo_id = f"{ns}/{args.dataset_repo}"
    mdl_repo_id = f"{ns}/{args.model_repo}"

    api.create_repo(repo_id=ds_repo_id, repo_type="dataset", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(ds_dir),
        repo_id=ds_repo_id,
        repo_type="dataset",
        commit_message="Upload ConvAdBench clean-room Parquet dataset, blind QA pack, and Apache-2.0 teacher logprobs",
    )
    print(f"[published] https://huggingface.co/datasets/{ds_repo_id}")

    api.create_repo(repo_id=mdl_repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        folder_path=str(mdl_dir),
        repo_id=mdl_repo_id,
        repo_type="model",
        commit_message="Upload distilled ModernBERT safetensors/ONNX-FP16 and Qwen3-0.6B Q8_0/Q4_K_M GGUF weights",
    )
    print(f"[published] https://huggingface.co/{mdl_repo_id}")

    shutil.rmtree(stage_root, ignore_errors=True)


if __name__ == "__main__":
    main()
