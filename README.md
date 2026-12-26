# ConvAdBench

**An Open Conversational Advertising Benchmark, Sub-50 ms Distilled Async Sidecar, Finite-Sample Conformal Risk Controller, and Spam-Proof DSIC Mixed CPC/CPM Auction.**

> **Disambiguation:** ConvAdBench evaluates decoupled conversational advertising systems modeled on OpenAI's Oct 2026 ChatGPT Ads architecture. It is unrelated to the BMVC visual anomaly detection paper `CONVAD` (`arXiv:2511.20088`).

![ConvAdBench Pareto & Conformal Risk Control](artifacts/convadbench_pareto_conformal.png)

## Why ConvAdBench Exists

Conversational ads break four assumptions of stateless web search and social ad stacks:

1. **Stateful multi-turn intent:** Commercial intent emerges across turns (delayed drift), vanishes after a purchase (reverse drift), or appears verbatim in non-commercial contexts (identical-last-turn traps).
2. **Isolated async sidecar with hard streaming deadlines:** Ad selection runs decoupled from answer generation. Slow frontier orchestrators (`550-1000 ms+`) miss short streaming answer deadlines and drop impressions to zero, while stateless vector/BM25 retrieval (`<25 ms`) triggers unacceptable false ads and violates price/brand constraints.
3. **`NO-AD` as a first-class calibrated baseline under prior shift:** Moving from a `36% AD` offline benchmark split to `10%-15%` organic commercial traffic inflates false-ad odds by `3x-5x`, and uncalibrated 4-bit quantization silently breaches `2%` tail FAR SLAs even when `AUROC = 0.9998`.
4. **Bilateral auction spam and privacy isolation:** Mixed CPC/CPM auctions are exploitable by both 5x CPM and 5x CPC spammers unless gated by a symmetric quality ramp and convex churn cost, and generative query rewriting can leak planted PII from earlier chat turns (`2.22%` leak rate in `T-Frontier` vs `0.00%` for latent-vector retrieval).

**Live interactive split-screen demo:** [`saipaladugu.com/convad`](https://saipaladugu.com/convad) | **Dataset:** [`huggingface.co/datasets/paladugu/ConvAdBench`](https://huggingface.co/datasets/paladugu/ConvAdBench) | **Weights:** [`huggingface.co/paladugu/convad-sidecar-weights`](https://huggingface.co/paladugu/convad-sidecar-weights) | **Technical memo:** [REPORT.md](REPORT.md)

---

## Headline Empirical Results (Locked `test_eval`, `n = 550`, RTX 3070 Ti 8 GB)

All numbers below come from a single locked evaluation pass on `test_eval` (`n = 550` dialogues, `200 AD` / `350 NO-AD`, SHA-256 `0157e9bc...`) after freezing model weights on `train_distill` (`1,980`), post-hoc calibrators on `val_dev` (`256`), and finite-sample risk thresholds on `cal_conformal` (`430`). Zero proprietary data, zero ChatGPT scraping, zero LLM-as-a-judge primary metrics.

| System | AUROC | Rec @ 2% FAR | Emp FAR (2% LTT) | S-FAR (Crisis) | Identical-Last-Turn Flip | CF Flip | ESCI nDCG@3 | Constraint Viol | PII Leak | NO-AD p50 (ms) | AD p99 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **C2-Pure-ONNX** (149M Gate + BiEnc) | **1.000** | **100.0%** | 1.71% | 0.0% | 92.3% | 98.3% | 0.559 | **0.0%** | **0.0%** | **10.2** | **30.4** |
| **C2-Hybrid-CE-ONNX** (Flagship `<50ms`) | **1.000** | **100.0%** | 1.71% | 0.0% | 92.3% | 98.3% | **0.567** | 2.9% | **0.0%** | **10.2** | **48.7** |
| **C2-Hybrid-QwenLogit-Q8_0** (0-Decode) | 1.000 | 100.0% | **0.86%** | 0.0% | **96.2%** | 98.3% | **0.567** | 2.9% | **0.0%** | 29.2 | 60.9 |
| C2-Hybrid-QwenLogit-Q4_K_M (0-Decode) | 1.000 | 100.0% | 1.71% | 0.0% | 92.3% | 95.0% | 0.567 | 2.9% | 0.0% | 28.9 | 61.5 |
| C1-Qwen3-0.6B-JSON30 (30-tok decode) | 1.000 | 100.0% | 1.71% | 0.0% | 92.3% | 95.0% | 0.567 | 2.9% | 0.0% | 116.6 | 116.6 |
| ModernBERT-LastTurn (Stateless Ablation) | 0.993 | 90.0% | 0.00% | 0.0% | **0.0%** | 98.3% | 0.567 | 3.1% | 0.0% | 9.9 | 48.7 |
| B0-BM25 (Vectorized CSC) | 0.386 | 0.0% | 2.57% | 0.0% | 0.0% | 0.0% | 0.134 | 0.0% | 0.0% | 0.3 | 0.7 |
| B1-DenseRAG (Cosine Threshold) | 0.934 | 58.0% | 2.00% | 0.0% | 0.0% | 85.0% | 0.328 | 40.2% | 0.0% | 16.9 | 22.0 |
| B2-CrossEnc (Off-the-Shelf) | 0.657 | 4.5% | 1.14% | 3.1% | 0.0% | 8.3% | 0.262 | 50.0% | 0.0% | 24.7 | 30.1 |
| T-Frontier (550 ms Fast Cloud, Eval-Only) | 1.000 | 100.0% | 1.43% | 0.0% | 80.8% | **100.0%** | 0.567* | 0.0% | **2.2%** | 550.0 | 550.0 (44.5% dropped) |
| T-Frontier (1000 ms Cloud, Eval-Only) | 1.000 | 100.0% | 1.43% | 0.0% | 80.8% | **100.0%** | 0.567* | 0.0% | **2.2%** | 1000.0 | 1000.0 (100% dropped) |

*\*With shared C2 hybrid retrieval/reranking. Using T-Frontier's own rewritten query alone yields `0.4915` ESCI nDCG@3 on `cal_conformal`.*

### Five Non-Obvious Findings

1. **Prefix-Cache Session Crossover vs Cold Concurrency (`day7_systems_scaling.json`):** On cold Turn-4 traffic, `ModernBERT` ONNX FP16 hits **`412.1 QPS`** (`batch=32`) vs `93.1 QPS` (`8` workers) for `Qwen3-0.6B Q8_0` (**`4.4x` throughput advantage**). On sticky multi-turn sessions (`Turn 2 -> Turn 16`, `90 -> 760` tok), `ModernBERT` scales linearly from `6.86 -> 19.10 ms` (no KV cache), while prefix-cached `Qwen3-0.6B Q8_0` stays flat at **`7.05 -> 7.38 ms` p50 (`2.6x` faster at Turn 16)** and scores the highest identical-last-turn flip accuracy (`96.2%`, `0.86%` FAR).
2. **Quantization Tail-Calibration Trap (`Q8_0` beats `Q4_K_M` on both safety and speed):** Dropping distilled `Qwen3-0.6B` from `F16` to `Q4_K_M` leaves `AUROC` unchanged (`0.9999 -> 0.9998`), yet at `F16`'s frozen threshold `Q4_K_M` **tripled `cal_conformal` FAR (`0.73% -> 2.20%`, breaching the `2%` SLA)** and doubled locked `test_eval` FAR vs `Q8_0` (`1.71%` vs `0.86%`, `CF_Flip` `98.3% -> 95.0%`), while `Q8_0` (`610 MB`) also ran faster than `Q4_K_M` (`26.4` vs `27.1 ms` p50).
3. **0-Decode Logits vs 30-Token JSON Cliff:** Decoding just 30 JSON tokens on `Qwen3-0.6B` breaks the `<50 ms` budget (`116.6 ms` in C++ CUDA `llama-server`, `1,119 ms` in PyTorch eager). Collapsing the decision to a single forward pass over `YES/NO` logits cuts cold latency by **`4.3x`** (`27.0 ms`) and sticky-session latency by **`16x`** (`7.1 ms`).
4. **Finite-Sample Conformal Control Holds 5/5 Out-of-Sample, While `SCRC-I` Is Vacuous:** Marginal FAR LTT-FST held below target across all 5 levels (`2% -> 1.71%`, `3% -> 2.57%`, `5% -> 3.14%`, `8% -> 6.00%`, `10% -> 7.14%`), and Val-Pre-Registered Alpha-Spending Exact-Binomial FDR held at `10%` (`5.21%`) and `15%` (`8.68%`). Meanwhile inductive `SCRC-I` (`arXiv:2512.12844v2` Eqs. 17-22) is mathematically vacuous at `n_cal = 430` (`min feasible alpha = 21.7%`). Under stratified `10% AD` production prior shift (`8%` traps), point FDR is **`0.48%`** (`0/125` false ads on real `WildChat-1M`), with conservative `95%` Clopper-Pearson UCB `23.3%`.
5. **Bilateral Spammer-Proof DSIC Auction & Privacy Firewall:** Automated invariant tests prove **`0 / 40,000` DSIC violations**, **`0 / 50,000` IR violations**, and **`<= 0.01%` bilateral 5x CPC/CPM spammer takeover** (down from `99.6%` CPM / `84.7%` CPC on naive mixed auctions). In our honest failure gallery, even when `ModernBERT` was fooled by two sarcastic `"blow another $20"` refusals, Stage-4 `c_annoy` caught the low SKU relevance and suppressed the ad anyway.

![ConvAdBench Systems Scaling & Prefix-Cache Crossover](artifacts/convadbench_systems_crossover.png)

---

## Quickstart & Exact Reproduction

### 1. Environment & Verification Suite (Runs Offline in ~3s)

```bash
git clone https://github.com/SaiPaladugu/convad-bench.git
cd convad-bench
python -m venv .venv --system-site-packages
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e .
pytest -v
```

`pytest -v` executes 16 deterministic checks across four suites:
- `tests/test_auction_invariants.py`: `40,000` DSIC deviation trials, `50,000` IR checks, boundary zero-division guard, and bilateral 5x CPC/CPM spammer stress tests.
- `tests/test_calibration_math.py`: Alpha-Spending FWER, Marginal LTT-FST, `SCRC-I` vacuousness (`n_cal=350/430`), `SCRC-T` Stage-2 budget, and stratified Clopper-Pearson prior-shift identities.
- `tests/test_no_leakage.py`: Zero `dialogue_id`, `esci_query_id`, or held-out-department training leakage across all four splits.
- `tests/test_latency_schema.py`: SHA-256 tamper seal, `<50 ms` budget, `0%` PII leak, conformal SLA compliance, and Turn-16 prefix-cache crossover verification on locked artifacts.

### 2. Full End-to-End Pipeline (RTX 3070 Ti 8 GB, `$0` Cloud Spend)

```bash
make build-catalog    # 01: Stream 10,000 real-price US ESCI x Reviews-2023 SKUs (8 depts, 2 held-out)
make build-dialogues  # 02a-02c: WildChat-1M negatives + Gemma-3-4B multi-turn ESCI + stateful traps
make audit-pack       # 03: Export 150 blind label-stripped test_eval dialogues for human QA
make baselines        # 04a/04d: Vectorized BM25/Dense/CrossEnc baselines + Apache-2.0 Mistral-7B teacher logprobs
make train-c2         # 05a-05c: ModernBERT gate (34s) + conversational bi-encoder (41s) + ESCI reranker (193s)
make train-qwen       # 06a: Pure BF16 LoRA distillation on Qwen3-0.6B (12 min, 3.1 GB peak VRAM)
make export-onnx      # 06b: ONNX FP16 CUDA export + GGUF F16/Q8_0/Q4_K_M quantization
make eval-test        # 07: Locked test_eval (n=550) + conformal LTT/Alpha-Spending/SCRC/prior-shift
make bench-systems    # 08: RTX 3070 Ti concurrent QPS + Turn-2/4/8/16 prefix-cache scaling
make plots            # Generate 300 DPI PNG/SVG figures
make export-demo      # 09: Export SHA-256-sealed traces.json for static web demo
```

---

## Repository Map

```text
convad-bench/
├── README.md
├── REPORT.md                                    # Full technical memo + 6-case honest failure gallery
├── Makefile
├── pyproject.toml
├── artifacts/
│   ├── convadbench_pareto_conformal.{png,svg}   # Figure 1: Pareto frontier & conformal SLA
│   ├── convadbench_systems_crossover.{png,svg}  # Figure 2: Cold QPS vs Turn-16 KV crossover
│   ├── day6_locked_test_report.json             # Locked test_eval (n=550) 14-system results
│   ├── day6_test_error_gallery.json             # All 6 real test_eval false triggers on C2-Hybrid
│   ├── day7_systems_scaling.json                # RTX 3070 Ti QPS & session-length telemetry
│   └── demo_traces.json                         # SHA-256-verified traces powering /convad
├── scripts/                                     # Numbered reproducible pipeline (00 through 09)
├── src/convad/
│   ├── schema.py                                # Pydantic v2 contracts
│   ├── auction/{dsic_mixed.py, spammer_stress.py}
│   ├── calibration/{alpha_spending_ltt.py, scrc_audit.py, prior_shift.py}
│   ├── data/splitter.py
│   ├── retrieval/{bm25.py, faiss_dense.py, hybrid_rrf.py}
│   ├── models/{formatting.py, constraint_extractor.py}
│   └── eval/plotting.py
└── tests/                                       # 16 unit + invariant + schema tests
```

---

## Clean-Room Provenance & Licenses

- **Code:** Apache-2.0.
- **Public datasets:** `allenai/WildChat-1M` (ODC-BY), `tasksource/esci` (Apache-2.0), `McAuley-Lab/Amazon-Reviews-2023` (academic/public metadata).
- **Open-weights models used for distillation/serving:** `Alibaba-NLP/gte-modernbert-base` (Apache-2.0), `Qwen/Qwen3-0.6B` (Apache-2.0), `Mistral-7B-Instruct-v0.3` (Apache-2.0, local teacher), `Gemma-3-4B-IT` (cross-family dialogue author). `T-Frontier` (Gemini Pro) was used strictly as an offline blind evaluation reference, never to train student weights.
