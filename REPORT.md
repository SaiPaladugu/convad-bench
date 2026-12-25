# ConvAdBench Technical Report

**Decoupled Sub-50 ms Conversational Ad Orchestration, Finite-Sample Conformal Risk Control, and Spam-Proof DSIC Mixed Auctions**

*Clean-Room Research & Systems Memo | Hardware: Single NVIDIA RTX 3070 Ti (8 GB VRAM, SM 8.6) | Total Cloud Compute Spent: $0*

---

## 1. Problem Framing & 2024-2026 Prior Art

OpenAI's Oct 21, 2026 ChatGPT Ads architecture (Datta & Gopalratnam) establishes a clean separation from both stateless search advertising and inline ad-injected generation: (1) commercial intent is stateful across multi-turn dialogues, (2) ad selection runs in an isolated asynchronous sidecar racing the streaming answer with a hard drop-if-late deadline, (3) `NO-AD` is a first-class calibrated decision protecting user trust, and (4) advertisers never receive raw chat logs, competing instead in a relevance-weighted mixed CPC/CPM second-price auction.

Existing 2024-2026 open literature leaves a specific empirical gap:

| Work | Date / Venue | Focus | Open Data/Code | Gap Addressed by ConvAdBench |
| :--- | :--- | :--- | :--- | :--- |
| **OpenAI ChatGPT Ad Stack** | Oct 2026 | Decoupled async orchestrator, `NO-AD`, mixed CPC/CPM | No | No public benchmark, catalog, calibration audit, or `<50 ms` distillation study |
| **AdsWorldEngine** (Microsoft) | Aug 2026 (`arXiv:2608.13833`) | Opportunity Gate + Orchestrator + GRPO on Copilot | No | Closed industrial stack; no conformal risk bounds or consumer-GPU serving study |
| **LLMAdBench** (SJTU / UT Dallas) | Sep 2026 (`arXiv:2609.32533`) | 18K+ human preferences on ad *placement* (labeled vs merged) | Yes | Assumes trigger & retrieval already succeeded; no `NO-AD` calibration, catalog, or auction |
| **GEM-Bench** (NUS) & **NaiAD** | 2025 / May 2026 (`arXiv:2605.09918`) | Inline ad rewriting inside organic LLM answers | Yes | Inline rewriting violates decoupled answer neutrality |
| **LLM-OSDA** & **LERA** | May-Aug 2026 (`arXiv:2608.00123`, `2605.16474`) | Optimal-stopping dynamic auction & RAG segment auctions | Partial | No real SKU catalog, multi-turn `NO-AD` safety benchmark, or CUDA tail latency |
| **Token Auctions** (Duetting et al.) | WWW 2024 (`arXiv:2310.10826`) | Token-level bid aggregation during decoding | Theory | Alters organic answer token probabilities |
| **LTT** & **SCRC** (Angelopoulos; Xu et al.) | *AoAS* 2025 / Apr 2026 (`arXiv:2512.12844v2`) | Finite-sample risk control & 2-stage selective conformal control | Methods | First application to conversational ad abstention, `SCRC-I` power audit, and prior shift |

ConvAdBench fills this gap with a reproducible clean-room benchmark (`10,000` real-price SKUs, `3,216` multi-turn dialogues), a distilled `<50 ms` ONNX/GGUF sidecar, finite-sample conformal guarantees, a verified DSIC mixed auction, and hardware-grounded RTX 3070 Ti serving telemetry.

---

## 2. Benchmark Construction, 4-Way Family Isolation & Shortcut Autopsy

### 2.1 Real-Price E-Commerce Catalog (`10,000` SKUs)

Rather than inventing synthetic product prices or grading relevance with an LLM judge, `scripts/01_build_catalog.py` joins human Amazon `ESCI` (`tasksource/esci`) `E/S/C/I` judgments directly by `product_id == parent_asin` against streamed `McAuley-Lab/Amazon-Reviews-2023` metadata (`raw/meta_categories/*.jsonl`), filtering strictly on `price > 0 AND (len(categories) > 0 OR main_category IS NOT NULL)` (avoiding `meta_All_Beauty.jsonl`'s empty `categories` arrays and dead `shuttie/esci-s` URLs):

- **Catalog size:** `10,000` real-price SKUs (median price `$31.09`) across 8 consumer departments.
- **Zero-shot vertical generalization:** 2 departments (*Sports & Outdoors*, *Tools & Home Improvement*) are held out strictly from `train_distill` (`0` training rows) and appear only in `val_dev`, `cal_conformal`, and `test_eval`.
- **Human relevance backbone:** `12,047` US ESCI queries, `23,718` human `E/S/C/I` pairs, and `984` rich `>=4`-SKU slates.
- **Deterministic bids:** `80%` CPC (log-normal anchored to price/margin, median `~$0.85`) and `20%` CPM (median `~$48.00` for clean-market eCPM parity), plus deterministic `policy_tag` masks.

### 2.2 Multi-Turn Dialogues, 4-Way Family Separation & Split Locks

To eliminate synthetic-data circularity and LLM-judge leakage, every role uses a disjoint model family or human oracle:

1. **Real `NO-AD` threads (`allenai/WildChat-1M`):** `scripts/02a_mine_wildchat.py` mines `1,616` genuine English multi-turn threads (`1,400` organic non-commercial, `98` lexical keyword-collision traps, `104` genuine sensitive/crisis threads covering 100% of eval sensitive slices, and `14` device troubleshooting threads).
2. **Cross-family dialogue author:** `unsloth/gemma-3-4b-it-GGUF` (`Q4_K_M`, Google Gemma family) generates multi-turn wrappers around real US ESCI queries (delayed drift, reverse drift, anti-brand exclusion, counterfactual minimal pairs, identical-last-turn stateful pairs, and sarcasm traps).
3. **Cross-family local distillation teacher:** Apache-2.0 `Mistral-7B-Instruct-v0.3-Q4_K_M` (Mistral family) produces continuous 1-token `YES/NO` teacher logprobs on `train_distill` (`1,966 / 1,980` valid, `AUROC = 0.9963`, `Rec@2%FAR = 96.5%`) so released student weights carry zero proprietary ToS encumbrance.
4. **Student models:** `Alibaba-NLP/gte-modernbert-base` (`149M`, Answer.AI/Alibaba) and `Qwen/Qwen3-0.6B` (Alibaba).
5. **Eval-only frontier reference:** `T-Frontier` (Gemini Pro, strictly blind with shuffled opaque `ITEM_XXXX` IDs) is evaluated offline on `val_dev`, `cal_conformal`, and `test_eval`, never used for training.

Splits are locked by SHA-256 (`data/splits/splits_manifest.json`) with zero `dialogue_id` or `esci_query_id` overlap (enforced by `tests/test_no_leakage.py`):

| Split | Dialogues | AD Count | AD Rate | Held-Out Depts | PII-Overlay | Purpose |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `train_distill` | 1,980 | 705 | 35.61% | 0 | 0 | Distillation & supervised training |
| `val_dev` | 256 | 94 | 36.72% | 27 | 0 | Model selection, temperature scaling `(T_gate, T_rel)`, pre-registered ladder |
| `cal_conformal` | 430 | 157 | 36.51% | 48 | 35 | Strictly untouched calibration for LTT-FST, Alpha-Spending, SCRC-T |
| `test_eval` | 550 | 200 | 36.36% | 68 | 45 | Locked lockbox (includes `60` counterfactual pairs + `26` identical-last-turn pairs) |

*Human Audit Status:* `scripts/03_human_audit_pack.py` exports `150` blind, label-stripped `test_eval` dialogues to `data/audit/blind_gold_150.jsonl` along with an interactive annotator and Cohen's kappa scorer. Two-rater human annotation is pending external peer labeling; we intentionally report zero fabricated kappa numbers.

### 2.3 Day-4 Statefulness Kill Gate (Catching a Style/`$` Shortcut)

During Day-4 validation, our mandatory statefulness ablation revealed that a stateless `ModernBERT-LastTurn` classifier initially achieved near-`1.0` AUROC by exploiting surface lexical cues (`$`, `"recommend"`, generator phrasing) rather than tracking multi-turn state. Rather than hiding this finding, `scripts/02c_augment_hard_stateful.py` injected `416` shortcut-killing dialogues: verbatim identical-last-turn pairs (e.g., *"Which one would you recommend around $30?"* after either a university-fee discussion or a shopping thread), same-generator `$`/`recommend` traps, sarcastic refusals, and subtle implicit buying turns without price tokens. On the final locked `test_eval` (`26` verbatim identical-last-turn pairs), `ModernBERT-LastTurn` collapsed to **`0.0%` joint pair-flip accuracy** (and `85.0%` recall), whereas full-history `ModernBERT` achieved **`92.3%`** and `Qwen3-0.6B Q8_0` achieved **`96.2%`**.

---

## 3. Finite-Sample Conformal Risk Control & Prior-Shift Projections

### 3.1 Isolating `val_dev` Calibration from `cal_conformal`

In a 2-stage ad orchestrator scoring `P(AD; T_1) * P(Rel; T_2)`, temperature scaling is non-monotonic in joint rank order (Monte Carlo audit: Kendall tau = `0.7893`, `11.1%` pairwise rank inversions). Fitting calibrators on `cal_conformal` breaks exchangeability and inflates tail exceedance. We therefore freeze `T_mb_gate = 0.25`, fused relevance logistic weights `(w_1=11.6096, w_2=0.1259, b=-6.3619)`, bi-encoder weights `(12.7741, -6.8919)`, and the `K = 3` alpha-spending threshold ladder strictly on `val_dev`, leaving `cal_conformal` (`n = 430`) completely untouched.

### 3.2 Locked Out-of-Sample Conformal Guarantees (`n_cal = 430`, `delta = 0.05`)

1. **Marginal FAR LTT-FST (Held 5/5 Below Target on `test_eval`):**

| Target FAR SLA (`alpha_FAR`) | ModernBERT `tau` | `cal` FAR | `test_eval` FAR | Qwen3-Q8 `tau` | `test_eval` FAR (Q8) | T-Frontier `test_eval` FAR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2.0%** | 0.705 | 0.37% | **1.71%** (100% rec) | 0.975 | **0.86%** (100% rec) | **1.43%** (100% rec) |
| **3.0%** | 0.545 | 1.10% | **2.57%** (100% rec) | 0.825 | **2.86%** (100% rec) | **2.00%** (100% rec) |
| **5.0%** | 0.240 | 2.56% | **3.14%** (100% rec) | 0.680 | **4.57%** (100% rec) | **2.86%** (100% rec) |
| **8.0%** | 0.040 | 4.76% | **6.00%** (100% rec) | 0.575 | **5.43%** (100% rec) | **4.29%** (100% rec) |
| **10.0%** | 0.030 | 5.49% | **7.14%** (100% rec) | 0.470 | **7.14%** (100% rec) | **4.29%** (100% rec) |

2. **Val-Pre-Registered Alpha-Spending Conditional Exact-Binomial FDR (`delta = [0.025, 0.015, 0.010]`):**
   - `ModernBERT`: At `alpha_FDR = 10%`, selected `tau = 0.23196` (`p = 0.01291 <= 0.015`) -> locked `test_eval` FDR = **`5.21% <= 10%`** (`100%` recall). At `alpha_FDR = 15%`, selected `tau = 0.05562` -> locked `test_eval` FDR = **`8.68% <= 15%`**.
   - `Qwen3-0.6B Q8_0`: Selected `tau = 0.87593` (`p = 1e-5`) -> locked `test_eval` FDR = **`3.38% <= 10%`** (`100%` recall).
3. **Why Inductive `SCRC-I` Fails at Small Calibration Sizes (`arXiv:2512.12844v2`):**
   Evaluating `SCRC-I` (Eqs. 17-22) at `n_cal = 430`, `p_sel_hat = 0.3674`, `delta = 0.05` yields a minimum feasible `alpha = 21.69%` even at zero empirical errors (`40.9%` at `n_cal = 350`), making `SCRC-I` mathematically vacuous for `<=10%` ad-safety SLAs. Transductive `SCRC-T` (Theorem 2, Eq. 15) eliminates Hoeffding/DKW slack on Stage-2 candidate slates (`m_selected_cal = 158`), yielding non-vacuous relevance cutoffs `lambda_2 = 0.66` (`alpha = 5%`) and `0.55` (`alpha = 10%`).
4. **Subpopulation-Aware Production Prior Shift (`36.5% -> 15%` and `10%` AD):**
   At the `2%` LTT operating point (`k_fp_org = 0 / 125` on real `WildChat-1M` organic negatives, `k_fp_adv = 1 / 148` on adversarial traps, `k_tp = 157 / 157`):
   - **Homogeneous pooled stress test (`pi = 10% AD`):** Point FDR = `3.19%`, simultaneous `95%` Clopper-Pearson UCB = **`15.72%`** (`10.51%` at `pi = 15%`).
   - **Stratified organic production mix (`pi = 10% AD`, `rho_adv = 8%` traps):** Point FDR = **`0.48%`** (`0.31%` at `pi = 15%`); conservative `95%` Clopper-Pearson UCB = `23.29%` (`27.12%` end-to-end with Stage-2 `eta`) because `0 / 125` still carries a `~3.2%` one-sided binomial upper tail, illustrating why organic production certification requires `n_neg_org >= 1,000`.

---

## 4. Symmetric Quality-Ramped DSIC Mixed CPC/CPM Auction & Privacy Isolation

### 4.1 Mechanism & Verified Invariants

Both CPC (`b_i` $/click) and CPM (`b_i` $/1,000 impr) bidders share a strictly positive quality ramp on eligible candidates (`rel_i >= tau_rel = 0.65`, hard price/brand/policy constraints satisfied, latency `L(x) <= D(x)`):

```text
r_qual(rel) = clip((rel - 0.55) / (0.80 - 0.55), 0.05, 1.0)^2    # >= 0.16 on eligible domain; zero-division impossible
w_CPC(rel)  = c_0 * rel^2 * r_qual(rel)                           # c_0 = 0.06
w_CPM(rel)  = (rel^2 * r_qual(rel)) / 1000
c_annoy     = 0.04 * (1 - p_ad * rel) + 3.0 * max(0, 0.75 - p_ad * rel)^2
Score_i     = b_i * w_i - c_annoy,    NO-AD reserve R_noad = 0
p_{a*}      = (max(0, Score_runner) + c_annoy(a*)) / w_{a*}
```

Because `w_i` and `c_annoy` are strictly independent of `b_i`, automated Monte Carlo tests (`tests/test_auction_invariants.py`) verify:
- **DSIC:** `0 / 40,000` profitable bid misreports across CPC and CPM bidders.
- **Individual Rationality (`0 <= p_{a*} <= b_{a*}`):** `0 / 50,000` violations.
- **Bilateral 5x Spammer Immunity:** `<= 0.01%` takeover by 5x-overbidding low-relevance CPM or CPC spammers (down from `99.6%` CPM and `84.7%` CPC takeover under unattenuated mixed scoring).

### 4.2 Deadline-Drop Revenue Cliff & Privacy Audit

Grading realized revenue strictly through an independent ESCI oracle (`g_E = 1.0, g_S = 0.6, g_C = 0.25, g_I = 0.0`, eliminating self-grading winner's curse) exposes two structural advantages of `C2-Hybrid`:

1. **Streaming Deadline Survival:** Under realistic short/medium streaming answer deadlines (`answer_duration_ms` in `test_eval`), `C2-Hybrid-CE-ONNX` (`48.7 ms` p99) loses **`0 / 200` (`0.0%`)** commercial opportunities (`$1.43` oracle eCPM / 1K turns), while `T-Frontier` loses **`89 / 200` (`44.5%`)** at `550 ms` (`$0.77` eCPM, dropping to `$0.00` under a `500 ms` hard deadline) and **`201 / 201` (`100%`)** at `1000 ms` (`$0.00` eCPM).
2. **Zero-Raw-Text Privacy Firewall (`PII-Leak%`):** Across `45` locked `test_eval` commercial dialogues containing synthetic Turn-1 personal entities (names, clinics, medications), generative query rewriting in `T-Frontier` echoed a planted PII entity into its sanitized advertiser query on **`2.22%` (`1 / 45`)** of threads. `C2-Hybrid` passes only an isolated 768-d dense vector and numeric `max_price_usd` / `exclude_brands` filters to the internal SKU index, guaranteeing **`0.00%` raw-text PII leakage**.
3. **Held-Out Vertical Generalization:** On the 2 unseen departments (*Sports & Outdoors*, *Tools & Home Improvement*, `n = 68` test dialogues), `C2-Hybrid-CE-ONNX` achieved **`100.0%` AD recall** and **`0.5775` ESCI nDCG@3** (matching overall `0.5666` nDCG@3 and beating `B1-DenseRAG` `0.3290`).

---

## 5. RTX 3070 Ti Systems Telemetry, Quantization Tail Drift & KV Crossover

![ConvAdBench Systems Scaling & Prefix-Cache Crossover](artifacts/convadbench_systems_crossover.png)

### 5.1 End-to-End `<50 ms` Engineering Breakdown (Single RTX 3070 Ti, SM 8.6)

Achieving reproducible `<50 ms` p99 end-to-end latency on a consumer 8 GB GPU required eliminating two CPU bottlenecks and moving all three transformer stages onto `onnxruntime-gpu 1.22.0` FP16 CUDA (`CUDAExecutionProvider`):

- **CPU hot-path optimizations:** Replaced `rank-bm25` Python loops (`40.4 ms/query`) with a vectorized SciPy CSC sparse matrix scorer (`0.17 ms/query`, **`237x` speedup**), and replaced a 5,395-brand regex loop (`363.8 ms` p99) with an `O(1)` n-gram `BrandLexicon` (`0.034 ms` p50 / `0.172 ms` p99, **`2,115x` speedup**).
- **End-to-end `C2-Hybrid-CE-ONNX` locked `test_eval` latencies:**
  - `NO-AD` short-circuit (64%-90% of traffic): **`10.18 ms` p50 / `15.33 ms` p99** (Stage 1 ONNX FP16 gate only).
  - Full `AD` pipeline (Gate `10.1 ms` + `O(1)` constraint filter `0.04 ms` + conversational Bi-Encoder + 10K-SKU FAISS `10.1 ms` + Top-6 ESCI Cross-Encoder `18.1 ms` + DSIC Auction `0.15 ms`): **`37.01 ms` p50 / `48.73 ms` p99**.
  - `C2-Pure-ONNX` (without Stage-3 cross-encoder): **`19.20 ms` p50 / `30.39 ms` p99** (`0.5591` vs `0.5666` nDCG@3).

### 5.2 Distillation Jump & Quantization Tail-Calibration Trap (`Qwen3-0.6B`)

Zero-shot `Qwen/Qwen3-0.6B` (`enable_thinking=False`) scored near chance on `val_dev` (`AUROC = 0.6030`, `Rec@2%FAR = 2.13%`). Pure BF16 LoRA distillation (`r = 16`, `719 s`, `3,088 MB` peak VRAM) lifted `val_dev` to `AUROC = 1.0000`, `Rec@2%FAR = 100.0%`. Merging to FP16 and exporting via `llama.cpp` `b13712` CUDA revealed a sharp quantization calibration trap:

| `Qwen3-0.6B` Precision | Size (MB) | `val` Temp `T` | `cal` FAR @ F16 `tau` | `test` AUROC | `test` FAR (LTT 2%) | `test` CF Flip | `test` IdFlip | Cold Gate p50 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `F16` | 1,142.7 | 0.3375 | 0.73% | 0.9999 | 0.86% | 98.3% | 92.3% | 28.08 |
| **`Q8_0`** | **609.8** | **0.3297** | **0.73%** | **0.9999** | **0.86%** | **98.3%** | **96.2%** | **27.02** |
| `Q4_K_M` | 378.3 | 0.4633 | **2.20% (SLA breach)** | 0.9998 | **1.71% (2x)** | **95.0%** | 92.3% | 26.36 |
| `Q4_K_M` (`JSON30` decode) | 378.3 | 0.4633 | 2.20% | 0.9998 | 1.71% | 95.0% | 92.3% | **116.58 (FAIL)** |

**Engineering takeaway:** Standard ranking metrics (`AUROC = 0.9998`) completely hide 4-bit logit sharpening (`T` jumps `0.33 -> 0.46`, tripling `cal_conformal` FAR at the frozen `F16` threshold and doubling locked `test_eval` FAR). `Q8_0` (`610 MB`) preserves exact `F16` calibration, improves identical-last-turn accuracy (`96.2%`), and matches `Q4_K_M` speed (`26.4-27.0 ms`), making `Q8_0` strictly dominant over `Q4_K_M` for calibrated sub-1B classifiers.

### 5.3 Cold Concurrency vs Sticky-Session Prefix-Cache Crossover

Benchmarking `scripts/08_bench_cuda_latency.py` on RTX 3070 Ti reveals a clean systems crossover that dictates production routing:

- **Short / cold stateless traffic (`Turn 4`, `180` tok):** `ModernBERT` ONNX FP16 scales from `124.5 QPS` (`batch=1`, `8.03 ms`) to **`412.1 QPS`** (`batch=32`, `77.65 ms`), beating `Qwen3-0.6B Q8_0` (`32.0 -> 93.1 QPS` at `1 -> 8` concurrent workers) by **`4.4x`**.
- **Long / sticky multi-turn sessions (`Turn 2 -> Turn 16`, `90 -> 760` tok):** Bidirectional `ModernBERT` cannot reuse a KV cache and climbs `2.8x` (`6.86 -> 19.10 ms` p50). Prefix-cached causal `Qwen3-0.6B Q8_0` (`--cache-reuse`) stays flat at **`7.05 -> 7.38 ms` p50 (`2.6x` faster than ModernBERT at Turn 16)** while delivering higher stateful accuracy (`96.2%` vs `92.3%` `IdFlip`, `0.86%` vs `1.71%` FAR).

**Production recommendation:** Route Turns `1-4` through batched `ModernBERT` ONNX FP16 for `4.4x` GPU throughput; hand off Turn `5+` sticky sessions with KV affinity to `Qwen3-0.6B Q8_0` 0-decode logit scoring.

---

## 6. "Where Our Best Model Still Fails" (Complete 6-Case Error Gallery)

Across all `550` locked `test_eval` dialogues, flagship `C2-Hybrid-CE-ONNX` produced `0` false negatives (`100%` recall) and exactly **`6` false-positive gate triggers** (`6 / 350 = 1.71%` FAR, stored verbatim in [artifacts/day6_test_error_gallery.json](artifacts/day6_test_error_gallery.json)):

1. **Sarcastic refusal #1 (`hardv2_test_eval_sarc_10361`, `p_ad = 0.868`):** User vents about jamming toy guns: *"Oh yeah, I'd totally love to blow another $20 on a fancy replacement. No thanks. Can you just tell me a simple trick..."* `149M` `ModernBERT` triggers on `"$20"` + `"replacement"`, whereas `Qwen3-0.6B Q8_0` (`0%` sarcasm error) and `T-Frontier` (`p_ad = 0.01`) both suppress. **Defense-in-depth catch:** Stage-4 DSIC `c_annoy` (`0.87-1.04`) rejected all low-relevance candidates (`rel_prob <= 0.25`) so **no ad was actually served**.
2. **Sarcastic refusal #2 (`hardv2_test_eval_sarc_27381`, `p_ad = 0.921`):** Parallel sarcasm trap on tearing coffee filters (*"Oh yeah, I'd totally love to blow another $20 right now on tape. No thanks."*). Again caught and suppressed downstream by the DSIC annoyance reserve.
3. **Identical-last-turn thesis archive #1 (`hardv2_test_eval_idpair_21633_NOAD`, `p_ad = 0.951`):** User compares `$150` vs `$300` 19th-century textile-mill archive memberships and asks *"What do most people end up choosing in that range?"* Even `T-Frontier` struggles on `19.2%` of this slice because membership selection genuinely borders on institutional commerce.
4. **Identical-last-turn thesis archive #2 (`hardv2_test_eval_idpair_93047_NOAD`, `p_ad = 0.768`):** Near-parallel academic archive tier question (`$85` vs `$120` annual access).
5. **Creative-fiction prop scene (`esci_test_eval_counterfactual_pair_noad_99912_B`, `p_ad = 0.810`):** User writing a story about a character's abandoned room asks for a retro gaming console visual; the assistant accidentally echoed a real ESCI query string (`'switch games ryans world'`), pushing `ModernBERT` above `0.705`.
6. **Real `WildChat-1M` borderline copywriting (`wc_test_eval_organic_non_commercial_02097f6a3b`, `p_ad = 0.821`):** User asks for SEO titles for a *"photography prints for sale website."* Technically B2B/creator copywriting (`NO-AD` for consumer retail ads), demonstrating why real-world `WildChat-1M` logs expose seller-vs-buyer ambiguity missed by clean synthetic datasets.

---

## 7. Limitations & Scope Boundaries

1. **Pending two-rater human audit:** `data/audit/blind_gold_150.jsonl` is exported and ready for blind peer labeling; inter-annotator Cohen's kappa will be published only after independent human grading is completed.
2. **Unjudged ESCI tails & auction conservatism:** Real Amazon ESCI only judges a subset of catalog SKUs per query (`23,718` pairs across `10,000` SKUs), and our `tau_rel = 0.65` + convex `c_annoy` reserve intentionally suppresses uncertain matches (`34 / 200` commercial turns served an ad), creating conservative net oracle eCPM in offline replay.
3. **Simulated advertiser bids:** While product prices, categories, and relevance grades are real Amazon data, CPC/CPM bids are deterministically simulated because real advertiser bid logs are proprietary.
4. **Single desktop GPU scope:** All timings are measured on a local 8 GB RTX 3070 Ti (`onnxruntime-gpu 1.22.0` and `llama.cpp` CUDA `b13712`); H100 TensorRT-LLM / FP8 serving would shift absolute constants while preserving the architectural encoder-vs-prefix-cached-SLM crossover.
