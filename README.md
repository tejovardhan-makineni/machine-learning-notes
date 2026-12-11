<div align="center">

<img src="assets/banner.svg" alt="The Machine Learning, LLM & Agentic AI Field Guide" width="100%">

# The Machine Learning, LLM & Agentic AI Field Guide

**Open-source mathematical derivations, architecture internals, production engineering playbooks, and failure-mode diagnostics — from linear algebra, causal inference, and gradient boosting to modern Transformers, alignment, multi-agent systems, multimodal world models, and GPU inference.**

[![Validate & Build](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/ci.yml)
[![Deploy Handbook](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/deploy-docs.yml/badge.svg)](https://tejovardhan-makineni.github.io/machine-learning-notes/)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Docs_License-CC_BY_4.0-2563eb.svg)](LICENSE-DOCS)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-eab308.svg)](LICENSE)
[![Chapters](https://img.shields.io/badge/Chapters_%26_References-25-10b981.svg)](docs/index.md)
[![Companion Notebooks](https://img.shields.io/badge/Companion_Labs-58_Notebooks-8b5cf6.svg)](https://github.com/tejovardhan-makineni/mlearning)

[**Read the Web Handbook**](https://tejovardhan-makineni.github.io/machine-learning-notes/) · [**Browse `docs/`**](docs/index.md) · [**System Design Playbooks**](docs/07-reference/system-design-playbooks.md) · [**Math & VRAM Cheat Sheet**](docs/07-reference/math-and-complexity-cheatsheet.md) · [**Companion 58-Notebook Course**](https://github.com/tejovardhan-makineni/mlearning)

</div>

---

## Why This Field Guide Exists

Modern AI engineering requires fluency across three layers that are rarely taught together:
1. **Mathematical Foundations**: Why $\sqrt{d_k}$ prevents softmax Jacobian saturation, why forward vs. reverse KL divergence produces mean-seeking vs. mode-seeking behavior, how Doubly-Robust AIPW separates causal uplift from risk correlation, and why second-order Taylor expansions power GBDT split gains.
2. **Modern Architecture Internals**: How Grouped-Query Attention (GQA), Multi-Head Latent Attention (MLA), and Hybrid Linear-Attention/SSM stacks (`Gated DeltaNet`, `Mamba-2`) compress KV caches; how `Dr. GRPO`/`DAPO` stabilizes verifiable-reward RL; and how Rectified Flow Matching & `Reflow` straighten generative ODEs.
3. **Production Systems & Failure Modes**: Guaranteeing finite-sample uncertainty intervals with Conformal Prediction, sizing GPU VRAM and HBM bandwidth across Disaggregated Prefill-Decode clusters, evaluating stochastic multi-agent workflows with unbiased hypergeometric $\widehat{\mathrm{pass}^k}$, and enforcing fail-closed security against indirect prompt injection.

Every chapter pairs **intuition -> exact equations -> complexity/trade-off matrices -> minimal Python/NumPy/PyTorch reference code -> real-world production failure checklists**.

> **Hands-On Companion Repository:** Each part cross-links directly to [**`tejovardhan-makineni/mlearning`**](https://github.com/tejovardhan-makineni/mlearning), a companion open-source curriculum of **58 reproducible offline Jupyter notebooks** (`01`–`53` plus 5 companion `b`-lessons) with local datasets, exercises, and graded homework.
>
> **Full 22-Chapter Book Edition (`book/`):** In addition to the concise open-source reference notes in `docs/`, [`book/`](book/README.md) contains the complete long-form book manuscript — ***Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents*** ([`BOOK_READING_EDITION.md`](book/BOOK_READING_EDITION.md) and the typeset 7×10-inch [`PDF proof`](book/dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf)), including 8 quantitative vector plots, 66 exercises, and all 66 worked solutions.

---

## Complete Table of Contents

```mermaid
flowchart LR
    A["I. Foundations"] --> B["II. Classical ML"]
    B --> C["III. Deep Learning"]
    C --> D["IV. Transformers & LLMs"]
    D --> E["V. Agentic AI Systems"]
    E --> F["VI. Multimodal & MLOps"]
    F --> G["VII. System Design & Reference"]
```

### [Part I — Mathematical & Data Foundations](docs/01-foundations/README.md)
- **[1.1 Linear Algebra, Matrix Decompositions & Matrix Calculus](docs/01-foundations/01-linear-algebra-and-calculus.md)** — Norms, projections, PSD matrices, SVD & Eckart-Young theorem, condition numbers, Jacobians/Hessians, floating-point stability & `Log-Sum-Exp`.
- **[1.2 Probability, Information Theory, Statistics & Causal Inference](docs/01-foundations/02-probability-information-theory-and-statistics.md)** — Core distributions, MLE vs. MAP priors, softmax Jacobian, forward/reverse KL asymmetry, BH/BY FDR, A/B testing (`CUPED`, peeking, Simpson's paradox), and Causal Inference (`do`-calculus, collider bias, Doubly-Robust AIPW & Uplift/CATE).
- **[1.3 Data-Centric ML, Evaluation Foundations & Problem Framing](docs/01-foundations/03-data-centric-ml-eda-and-problem-framing.md)** — Translating KPIs to proxy losses, `PR-AUC` vs. `ROC-AUC`, Bayes cost thresholds, baseline hierarchies, taxonomy of data leakage, MCAR/MAR/MNAR missingness, and schema contracts.

### [Part II — Classical Machine Learning](docs/02-classical-ml/README.md)
- **[2.1 Linear Models, Convex Optimization & Regularization](docs/02-classical-ml/01-linear-models-optimization-and-regularization.md)** — OLS vs. QR/SVD/LSQR solvers, Ridge/Lasso/Elastic Net geometry, GLMs, Lipschitz smoothness, SGD, Nesterov acceleration, FISTA, and L-BFGS.
- **[2.2 Decision Trees, Gradient Boosting & Tabular Foundation Models](docs/02-classical-ml/02-trees-ensembles-and-gradient-boosting.md)** — CART pruning, bagging variance bounds, 2nd-order Taylor GBDT derivations, XGBoost vs. LightGBM vs. CatBoost, and the 2026 tabular boundary (`TabPFN-v2` / `TabM` vs. GBDTs).
- **[2.3 Kernels, Probabilistic Models & Unsupervised Learning](docs/02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md)** — Curse of dimensionality, Naive Bayes, SVM duals & Mercer kernels, Gaussian Processes, K-Means++, GMM/EM, HDBSCAN, SVD-PCA, t-SNE/UMAP pitfalls, Isolation Forest, and Biased ALS Matrix Factorization.
- **[2.4 Calibration, Conformal Prediction, Fairness & Time Series](docs/02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md)** — Tie-aware PAVA Isotonic & Platt calibration, **Split Conformal / CQR / APS**, survival analysis, purged walk-forward CV, Time-Series Foundation Models (`Chronos-2`/`TimesFM`), Bayesian HPO (`TPE`/`ASHA`), and Chouldechova-Kleinberg fairness impossibility.

### [Part III — Deep Learning & Representation Learning](docs/03-deep-learning/README.md)
- **[3.1 Automatic Differentiation, Optimizers & $\mu\text{P}$ Scaling](docs/03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md)** — JVP vs. VJP graphs, activation geometry, Xavier/Kaiming derivations, decoupled `AdamW` vs. $L_2$ proof, `Muon` Newton-Schulz preconditioning, $\mu\text{P}$ hyperparameter transfer, and `WSD` schedules.
- **[3.2 Normalization, Mixed Precision & `torch.compile` Stability](docs/03-deep-learning/02-normalization-regularization-and-training-stability.md)** — Residual identity highways, `BatchNorm`/`LayerNorm`/`RMSNorm`, tight `QK-Norm` bounds, `FP16`/`BF16`/`FP8` dynamic ranges, `torch.compile` Triton SRAM kernel fusion, and NaN triage.
- **[3.3 CNNs, `Mamba-2` State-Space Models, SSL & VAEs](docs/03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md)** — Receptive fields, depthwise-separable convolutions, LSTM gating, ZOH discretization & `Mamba-2` SSD, `InfoNCE`/`SigLIP`/`DINOv2`/`I-JEPA`, and `VAE` ELBO derivations.
- **[3.4 Graph Neural Networks & Geometric Deep Learning](docs/03-deep-learning/04-graph-neural-networks-and-geometric-dl.md)** — Permutation equivariance, MPNNs, `GCN`, `GraphSAGE`, `GATv2`, 1-WL expressivity, $E(3)$-equivariant message passing (`EGNN`), Dirichlet-energy over-smoothing, and curvature over-squashing.

### [Part IV — Transformers & Large Language Models](docs/04-transformers-and-llms/README.md)
- **[4.1 Attention, Hybrid Linear/SSM Stacks, `RoPE` & Sparse `MoE`](docs/04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md)** — Scaled dot-product variance proof, `MHA`/`MQA`/`GQA`/`MLA` (prefill vs. decode absorption), Hybrid `Gated DeltaNet`/`Mamba-2` + Global Attention, `RoPE` + `YaRN`, `SwiGLU`, and auxiliary-loss-free `MoE`.
- **[4.2 Tokenization, Pretraining, Scaling Laws & 5D Parallelism](docs/04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md)** — Byte-level BPE, Multi-Token Prediction (`MTP`), MinHash deduplication, Chinchilla vs. inference-optimal scaling, `FlashAttention-2/3`, Native `FP8` pretraining, and 5D (`DP/ZeRO`, `TP`, `PP`, `CP`, `EP`) parallelism.
- **[4.3 Post-Training: `PEFT`, `RLHF`, `DPO`, `RLVR` & Test-Time Compute](docs/04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)** — Instruction masking, `LoRA`/`QLoRA`/`DoRA`, Bradley-Terry RMs, `PPO` vs. `DPO`, `GRPO`/`Dr. GRPO`/`DAPO`/`GSPO` verifiable-reward RL, Multi-Turn Agentic RL, `PRM`s, and reasoning test-time compute.
- **[4.4 Embeddings, `GraphRAG`, `ColPali` & Hybrid Retrieval](docs/04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md)** — Bi-encoders, Matryoshka embeddings, `SPLADE`, `ColBERT` & `ColPali` visual patch retrieval, `HNSW` vs. `IVF-PQ`, `BM25` + Dense `RRF`, `GraphRAG` vs. Iterative Agentic Search, and `NDCG@k`/faithfulness evals.
- **[4.5 Inference Roofline, KV-Cache Systems, Disaggregated `P/D` & Quantization](docs/04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)** — GPU Roofline analysis, exact KV-cache sizing, `PagedAttention`, `RadixAttention`, Disaggregated Prefill-Decode (`P/D`), `EAGLE-3`/`MTP` speculative decoding, and `FP8`/`SmoothQuant`/`GPTQ`/`AWQ`/`NVFP4`.

### [Part V — Agentic AI & Autonomous Systems](docs/05-agentic-ai-systems/README.md)
- **[5.1 Tool Use, `ReAct`, Planning, Memory & Prompt-Caching Economics](docs/05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md)** — CFG constrained decoding, `ACI` tool contracts, `ReAct`/`Reflexion`/`LATS` (UCT/PUCT), 4-tier agent memory, and quadratic multi-turn prompt-caching cost models.
- **[5.2 Multi-Agent Orchestration, `CodeAct`, `MCP` & `A2A`](docs/05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md)** — Exact Markov retry reliability series, context-isolated Orchestrator-Workers, `CodeAct` programmatic tool composition, vertical `MCP` JSON-RPC primitives, and horizontal `A2A` delegation.
- **[5.3 Agent Evaluations, 2026 Benchmark Forensics & Fail-Closed Security](docs/05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md)** — Unbiased `pass@k` vs. hypergeometric $\widehat{\mathrm{pass}^k}$, LLM-as-a-Judge calibration, 2026 benchmarks (`SWE-bench Pro`, `FrontierMath`, `HLE`, `ARC-AGI-3`, $\tau$-bench), indirect prompt injection, and fail-closed capability firewalls.

### [Part VI — Multimodal Frontiers & Production MLOps/LLMOps](docs/06-genai-production-and-frontiers/README.md)
- **[6.1 Diffusion, Flow Matching, `Reflow` & Spatiotemporal Video `DiT`s](docs/06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md)** — `DDPM`/`DDIM`, Flow Matching, Mini-Batch OT & `Reflow` marginal straightening, `DiT`/`MM-DiT`, `CFG`/ControlNet, and 3D Causal Video VAEs + Video `DiT`s.
- **[6.2 Multimodal Foundation Models: VLMs, Full-Duplex Speech, `VLA` & World Models](docs/06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md)** — Late- vs. Early-Fusion Omni VLMs, Active Visual Reasoning ("Thinking with Images"), Full-Duplex `RVQ` Speech-Language streams, Flow-Matching `VLA` robotics policies ($\pi_0$), and `JEPA` World Models.
- **[6.3 MLOps, LLMOps, Drift Detection & AI Governance](docs/06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md)** — Point-in-time feature stores, shadow/canary rollouts, tie-safe `PSI` / KS / permutation `MMD` drift tests, OpenTelemetry LLM tracing, Model Cards, and red-teaming governance.

### [Part VII — Quick Reference & System Design Playbooks](docs/07-reference/README.md)
- **[7.1 Consolidated Math, Big-O & GPU VRAM Cheat Sheet](docs/07-reference/math-and-complexity-cheatsheet.md)**
- **[7.2 End-to-End Production System Design Playbooks](docs/07-reference/system-design-playbooks.md)** *(Real-Time Fraud, Two-Stage Recommender, Enterprise Hybrid RAG, Sandboxed Agent Platform)*
- **[7.3 A–Z Technical Glossary & 48+ Landmark Research Papers](docs/07-reference/glossary-and-reading-list.md)**

---

## Reading Online or Running Locally

1. **Interactive Web Handbook**: [**`https://tejovardhan-makineni.github.io/machine-learning-notes/`**](https://tejovardhan-makineni.github.io/machine-learning-notes/) (full-text search, MathJax equations, Mermaid diagrams, dark/light theme).
2. **Directly on GitHub**: Start at [`docs/index.md`](docs/index.md) or any chapter above.
3. **Local MkDocs Server**:
   ```bash
   git clone https://github.com/tejovardhan-makineni/machine-learning-notes.git
   cd machine-learning-notes
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-docs.txt
   mkdocs serve
   ```

---

## Automated Quality Gate

Run the zero-dependency verification suite locally at any time:

```bash
python3 scripts/validate_notes.py
```

Verifies all relative file/anchor links, Python 3.12 AST syntax across every code block, balanced inline (`$`) and display (`$$`) LaTeX delimiters, and GitHub-safe Mermaid syntax.

---

## Contributing, Citation & Dual Open-Source License

Contributions are welcome — see [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

```bibtex
@book{makineni2026mlfieldguide,
  author    = {Makineni, Tejo Vardhan},
  title     = {The Machine Learning, LLM \& Agentic AI Field Guide: Mathematical Foundations, Architecture Internals, and Production Systems Notes},
  year      = {2026},
  version   = {1.1.0},
  url       = {https://github.com/tejovardhan-makineni/machine-learning-notes}
}
```

- **Open-Source Reference Notes (`docs/` & `README.md`)**: **[Creative Commons Attribution 4.0 International (`CC BY 4.0`)](LICENSE-DOCS)** — free to share and adapt with attribution to **Tejo Vardhan Makineni**.
- **Reference Code Snippets, Listings, Scripts & Configuration**: **[MIT License](LICENSE)**.
- **Expanded Book Manuscript (`book/`)**: Commercial print, ebook, and translation rights reserved by the author under [`book/COPYRIGHT-NOTICE.md`](book/COPYRIGHT-NOTICE.md) (code listings inside `book/` remain reusable under MIT).
