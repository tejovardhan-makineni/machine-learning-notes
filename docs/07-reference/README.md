# Part VII: Engineering Quick Reference, System Design & Companion Lab Map

Parts I through VI develop machine learning, deep representation learning, large language models, autonomous agent architectures, multimodal/spatiotemporal generation, and production MLOps from first principles.
**Part VII** consolidates those foundations into rapid-lookup engineering tools built for **architecture design reviews**, **cluster capacity & unit-economics sizing**, **production incident triage**, and **hands-on laboratory execution**.

```mermaid
flowchart LR
    Core["Parts I-VI: Mathematical & Systems Chapters"] --> R71["Reference 7.1: Math, Gradients, Big-O & GPU VRAM Sizing"]
    Core --> R72["Reference 7.2: End-to-End Production System Design Playbooks"]
    Core --> R73["Reference 7.3: A-Z Technical Glossary & 48 Landmark Papers"]
    Core --> Labs["58 Offline Companion Jupyter Notebooks (01-53 + 5 b-Lessons)"]
```

---

## 1. Part VII Reference Documents & When to Use Each

| Reference Document | Core Engineering Contents | Primary Engineering Workflow |
| :--- | :--- | :--- |
| **[Reference 7.1 — Math, Big-O & VRAM Cheat Sheet](./math-and-complexity-cheatsheet.md)** | Exact loss gradients, KL/calibration identities, algorithm Big-O table, $16\Psi$ / ZeRO / QLoRA / KV-cache / Roofline decode equations + Python 3.12 calculator | Pretraining & serving capacity planning, optimizer/precision debugging, complexity trade-offs |
| **[Reference 7.2 — Production System Design Playbooks](./system-design-playbooks.md)** | Four end-to-end blueprints: Sub-`45 ms` Fraud Detection, Two-Stage `50M`-Item Recommender, Zero-Bleed Hybrid RAG, and Fail-Closed Sandboxed Agent Platform | Staff/Principal ML & GenAI architecture reviews, millisecond SLO budgeting, security threat modeling |
| **[Reference 7.3 — Technical Glossary & Landmark Papers](./glossary-and-reading-list.md)** | Standardized **52-term A–Z glossary** ($L$ sequence length, $N_{\mathrm{layers}}$ depth, $B$ batch size, $M$ bins/trees) + **48 annotated primary papers** | Cross-team terminology alignment, literature deep dives, onboarding reading tracks |

1. **[Reference 7.1 — Math, Loss Functions & Systems Complexity Cheatsheet](./math-and-complexity-cheatsheet.md)**
   Compiles canonical objectives and analytical gradients (MSE, Huber, stable BCE/CE, Brier/ECE, forward/reverse KL, InfoNCE, VAE ELBO, Conditional Flow Matching, Bradley-Terry, DPO, and token-level GRPO/DAPO with distinct $\epsilon_{\mathrm{std}}$ vs. $\varepsilon_{\mathrm{clip}}$),
   a unified **Time & Space Big-O Complexity Master Table**, and **GPU VRAM, FLOPs, KV-Cache & `TP`-Scoped Decode Bandwidth Ceilings** cross-linked directly to `[§1.1]`–`[§6.2]`.
2. **[Reference 7.2 — End-to-End ML & GenAI System Design Playbooks](./system-design-playbooks.md)**
   Walks through four production reference architectures complete with Mermaid topologies, cold-start-safe `ASOF LEFT JOIN` feature SQL, $\ln Q(i)$ & position-bias ranking corrections, two-tier `< 900 ms TTFT` fast reranker abstention + sentence-streaming NLI verification, and fail-closed Dual-LLM taint gates.
3. **[Reference 7.3 — Technical Glossary & Landmark Research Reading List](./glossary-and-reading-list.md)**
   Pairs concise one-paragraph definitions of 52 high-signal statistical, optimization, inference, and security concepts with 48 foundational and late-2026 frontier research citations (`arXiv` and `DOI` links).

---

## 2. Complete 58-Notebook Companion Lab Curriculum Map

Every mathematical derivation and reference implementation in this handbook pairs directly with an interactive, zero-API-dependency lab in [**`github.com/tejovardhan-makineni/mlearning/tree/main/notebooks`**](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks).

The curriculum consists of **58 reproducible offline `.ipynb` Jupyter notebooks**:
- **53 core numbered notebooks** (`01` through `53`), **plus**
- **5 deep-dive companion `b`-lessons** (`02b`, `03b`, `12b`, `27b`, and `29b`) $= \mathbf{58\text{ total notebooks}}$.

### Parts I – III: Foundations, Classical Machine Learning & Deep Learning (`26` Notebooks)

| Part | Notebook IDs | Labs | Laboratory Scope, Algorithms & Engineering Deliverables | Canonical Chapter |
| :--- | :--- | :---: | :--- | :--- |
| **I** | **`01`** | $1$ | Vectorized linear algebra, QR/Cholesky/SVD solvers, $\kappa(A)$ conditioning, Log-Sum-Exp & numerical VJP checks | [Chapter 1.1](../01-foundations/01-linear-algebra-and-calculus.md) |
| **I** | **`02`, `02b`** | $2$ | Parametric distributions, MLE vs. MAP & forward/reverse KL (`02`); Shannon entropy, MI & causal/CUPED variance reduction (`02b`) | [Chapter 1.2](../01-foundations/02-probability-information-theory-and-statistics.md) |
| **I** | **`03`** | $1$ | Frequentist MDE power sizing, non-parametric bootstrap CIs, BH/BY FDR control & sequential A/B peeking/SRM diagnostics | [Chapter 1.2](../01-foundations/02-probability-information-theory-and-statistics.md) |
| **I** | **`03b`** | $1$ | Exploratory data diagnostics, MCAR/MAR/MNAR imputation, schema contracts, leakage taxonomy & causal split topologies | [Chapter 1.3](../01-foundations/03-data-centric-ml-eda-and-problem-framing.md) |
| **II** | **`04`–`07`** | $4$ | Orthogonal OLS (`04`), Ridge/Lasso/Elastic-Net paths (`05`), Logistic/Softmax GLMs (`06`), L-BFGS, FISTA & damped IRLS (`07`) | [Chapter 2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md) |
| **II** | **`08`–`10`** | $3$ | CART splitting & cost-complexity pruning (`08`), Bagging & Random Forest variance floors (`09`), Permutation & TreeSHAP (`10`) | [Chapter 2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md) |
| **II** | **`11`, `12`, `12b`** | $3$ | Second-order XGBoost (`11`), LightGBM histograms & CatBoost ordered target stats (`12`), OOF Stacking & `TabPFN-v2`/`TabM` (`12b`) | [Chapter 2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md) |
| **II** | **`13`–`16`** | $4$ | $k$-NN & log-space Naive Bayes (`13`), Primal/Dual & Kernel SVMs (`14`), $k$-Means++, GMM/EM & HDBSCAN (`15`), PCA, UMAP, Isolation Forest & ALS (`16`) | [Chapter 2.3](../02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md) |
| **II** | **`17`** | $1$ | Tie-aware Platt/Isotonic calibration, Split Conformal/CQR, Purged Walk-Forward Time Series, `TPE`/`ASHA` HPO & Fairness audits | [Chapter 2.4](../02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) |
| **III** | **`18`–`19`** | $2$ | Reverse-mode micro-autograd VJP engine (`18`); Xavier/Kaiming init, Adam vs. AdamW, `Muon` Newton-Schulz, $\mu\text{P}$ & `WSD` (`19`) | [Chapter 3.1](../03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md) |
| **III** | **`20`** | $1$ | BatchNorm/LayerNorm/RMSNorm, Pre-Norm & `QK-Norm`, `BF16`/`FP8` dynamic ranges, global $L_2$ clipping & `NaN` triage drills | [Chapter 3.2](../03-deep-learning/02-normalization-regularization-and-training-stability.md) |
| **III** | **`21`–`23`** | $3$ | Depthwise CNNs, ResNet & ConvNeXt (`21`); RNN/LSTM BPTT & `Mamba-2` SSD scan (`22`); `InfoNCE`/`SigLIP`, `VAE` ELBO & MPNN GNNs (`23`) | [Chapter 3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md) |

### Parts IV – VI: Transformers, LLMs, Agentic AI, Multimodal & Production MLOps (`32` Notebooks)

| Part | Notebook IDs | Labs | Laboratory Scope, Architectures & Production Harnesses | Canonical Chapter |
| :--- | :--- | :---: | :--- | :--- |
| **IV** | **`24`–`25`** | $2$ | Scaled dot-product, `GQA` & `MLA` KV compression (`24`); `RoPE`/`YaRN` context extension, `SwiGLU` & Sparse `MoE` routing (`25`) | [Chapter 4.1](../04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md) |
| **IV** | **`26`, `27`, `27b`, `28`** | $4$ | Byte-level BPE & fertility (`26`); packed causal pretraining (`27`); `FlashAttention` SRAM tiling & `ZeRO`/`FSDP` (`27b`); MinHash & Chinchilla scaling (`28`) | [Chapter 4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md) |
| **IV** | **`39`–`41`** | $3$ | Assistant-masked SFT & `LoRA`/`QLoRA` `NF4` (`39`); Bradley-Terry RM & closed-form `DPO` (`40`); `GRPO`/`DAPO` RLVR & PRM test-time search (`41`) | [Chapter 4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md) |
| **IV** | **`29`, `29b`, `30`** | $3$ | Bi-encoders & Matryoshka (`MRL`) (`29`); `HNSW`/`IVF-PQ` ANN & `ColBERT` `MaxSim` (`29b`); Hybrid `BM25` + Dense `RRF`, Cross-Encoder & ACLs (`30`) | [Chapter 4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md) |
| **IV** | **`37`, `38`, `42`** | $3$ | GPU Roofline & `PagedAttention`/`RadixAttention` (`37`); `FP8`/`SmoothQuant`/`GPTQ`/`AWQ`/`GGUF` (`38`); speculative decoding & continuous batching (`42`) | [Chapter 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md) |
| **V** | **`31`–`34`** | $4$ | CFG/FSM constrained decoding & ACI (`31`); bounded ReAct & circuit breakers (`32`); Plan-and-Execute, Reflexion & LATS (`33`); 4-tier memory & prefix caching (`34`) | [Chapter 5.1](../05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md) |
| **V** | **`35`–`36`, `43`–`44`** | $4$ | Multi-agent fan-out (`35`); evaluator-optimizer & state graphs (`36`); MCP JSON-RPC 2.0, lazy hydration, `CodeAct` & `A2A` (`43`); Git worktree coding agents (`44`) | [Chapter 5.2](../05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md) |
| **V** | **`52`–`53`** | $2$ | 3-layer eval pyramid, unbiased `pass@k` vs. hypergeometric `pass^k` & Cohen's $\kappa$ (`52`); indirect prompt injection, fail-closed taint gates & microVMs (`53`) | [Chapter 5.3](../05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md) |
| **VI** | **`45`–`46`** | $2$ | DDPM/SDE score matching & DDIM ODEs (`45`); Optimal-Transport Flow Matching, `Reflow` straightening, `MM-DiT` `adaLN-Zero` & 3D Video `DiT` CFG (`46`) | [Chapter 6.1](../06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md) |
| **VI** | **`47`–`48`** | $2$ | Dynamic `NaViT`/`SigLIP` VLMs, active visual `<think>`, `RVQ` full-duplex speech & GUI grounding (`47`); $\pi_0$-style flow-matching `VLA` heads & `JEPA` world models (`48`) | [Chapter 6.2](../06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md) |
| **VI** | **`49`–`51`** | $3$ | Dual-plane Feature Stores, `AS OF` joins & Shadow/Canary/Interleaving (`49`); tie-safe `PSI`, `KS` & permutation `MMD` (`50`); OTel LLMOps tracing & governance (`51`) | [Chapter 6.3](../06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md) |
| **All** | **`01`–`53` + `5` `b`-Labs** | **$58$** | **$26$ Foundations/Classical/DL Labs $+$ $32$ LLM/Agentic/Multimodal/MLOps Labs $= 58$ Reproducible Offline Notebooks** | **[Handbook Index](../index.md)** |

---

## 3. Companion `b`-Lesson Index & System Design Lab Pairings

Five standalone **`b`-lessons** provide extended mathematical and empirical deep dives inserted without renumbering the canonical `01`–`53` sequence:

1. **Notebook `02b`** — Information-theoretic divergences, mutual information estimation, and causal/CUPED experimental variance reduction ([Chapter 1.2](../01-foundations/02-probability-information-theory-and-statistics.md)).
2. **Notebook `03b`** — Automated data-quality contracts, MCAR/MAR/MNAR missingness simulations, and causal/group/purged split leak detection ([Chapter 1.3](../01-foundations/03-data-centric-ml-eda-and-problem-framing.md)).
3. **Notebook `12b`** — Out-of-fold (`OOF`) multi-model stacking and zero-shot tabular foundation model (`TabPFN-v2` / `TabM`) vs. GBDT benchmarks ([Chapter 2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md)).
4. **Notebook `27b`** — SRAM-tiled `FlashAttention` online-softmax numerics and `ZeRO-1/2/3` / `FSDP` memory-sharding profilers ([Chapter 4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md)).
5. **Notebook `29b`** — Proximity-graph `HNSW` vs. `IVF-PQ` recall-latency curves and `ColBERT` token-level `MaxSim` late interaction ([Chapter 4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md)).

### Pairing System Design Playbooks (`Reference 7.2`) with Executable Labs

| System Design Blueprint ([Reference 7.2](./system-design-playbooks.md)) | Primary Companion Notebooks to Execute | Key Production Invariant Verified |
| :--- | :--- | :--- |
| **Playbook 1: Sub-`45 ms` Fraud Detection** | `03b`, `11`–`12`, `17`, `49`–`50` | Cold-start-safe `ASOF LEFT JOIN` feature parity & Isotonic `ECE < 0.01` |
| **Playbook 2: Two-Stage `50M`-Item Recommender** | `16`, `23`, `29`–`29b`, `49` | $\ln Q(i)$ popularity correction, position debiasing & `Recall@1000` ceiling |
| **Playbook 3: Enterprise Citation-Grounded RAG** | `29`–`30`, `37`, `51` | `0.00%` pre-retrieval ACL bleed & `< 900 ms TTFT` fast abstention + streaming NLI |
| **Playbook 4: Sandboxed Multi-Tool Agent Platform** | `31`–`32`, `37`, `43`–`44`, `52`–`53` | Unbiased hypergeometric `pass^5 >= 85%` & fail-closed Dual-LLM taint isolation |

---

**Previous:** [Chapter 6.3: MLOps, LLMOps, Drift Monitoring & Governance](../06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md) | **Part Index:** [Handbook Home](../index.md) | **Next:** [Reference 7.1: Math, Loss Functions & Systems Complexity Cheatsheet](./math-and-complexity-cheatsheet.md)
