<div align="center">

<img src="assets/banner.svg" alt="The Machine Learning, LLM & Agentic AI Field Guide" width="100%">

# The Machine Learning, LLM & Agentic AI Field Guide

**Open-source mathematical derivations, architecture internals, production engineering playbooks, and failure-mode diagnostics — from linear algebra and gradient boosting to modern Transformers, alignment, multi-agent systems, and GPU inference.**

[![Validate & Build](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/ci.yml/badge.svg)](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/ci.yml)
[![Deploy Handbook](https://github.com/tejovardhan-makineni/machine-learning-notes/actions/workflows/deploy-docs.yml/badge.svg)](https://tejovardhan-makineni.github.io/machine-learning-notes/)
[![Docs License: CC BY 4.0](https://img.shields.io/badge/Docs_License-CC_BY_4.0-2563eb.svg)](LICENSE-DOCS)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-eab308.svg)](LICENSE)
[![Chapters](https://img.shields.io/badge/Technical_Chapters-28-10b981.svg)](docs/index.md)
[![Companion Notebooks](https://img.shields.io/badge/Companion_Labs-58_Notebooks-8b5cf6.svg)](https://github.com/tejovardhan-makineni/mlearning)

[**Read the Handbook**](docs/index.md) · [**System Design Playbooks**](docs/07-reference/system-design-playbooks.md) · [**Math & VRAM Cheat Sheet**](docs/07-reference/math-and-complexity-cheatsheet.md) · [**Companion 58-Notebook Course**](https://github.com/tejovardhan-makineni/mlearning) · [**Cite (`CITATION.cff`)**](CITATION.cff)

</div>

---

## Why This Field Guide Exists

Modern AI engineering requires fluency across three layers that are rarely taught together:
1. **Mathematical Foundations**: Why $\sqrt{d_k}$ prevents softmax Jacobian saturation, why forward vs. reverse KL divergence produces mean-seeking vs. mode-seeking behavior, and why second-order Taylor expansions power XGBoost split gains.
2. **Modern Architecture Internals**: How Grouped-Query Attention (GQA) and Multi-Head Latent Attention (MLA) compress KV caches, how RoPE enables relative position decay, how GRPO eliminates the PPO critic on verifiable rewards, and how Flow Matching straightens diffusion trajectories.
3. **Production Systems & Failure Modes**: Detecting silent target leakage, calibrating probabilities under 0.1% class imbalance, sizing GPU VRAM and HBM bandwidth along the Roofline curve, evaluating stochastic multi-agent workflows with `pass^k`, and defending against indirect prompt injection.

Every chapter in this open-source reference pairs **intuition -> exact equations -> complexity/trade-off matrices -> minimal Python/NumPy/PyTorch reference code -> real-world production failure checklists**.

> **Hands-On Companion Repository:** Looking for interactive, 100%-offline executable labs? Each part of this handbook cross-links directly to [**`tejovardhan-makineni/mlearning`**](https://github.com/tejovardhan-makineni/mlearning), a companion open-source curriculum of **58 reproducible Jupyter notebooks** with local datasets, exercises, and graded homework.

---

## Complete Table of Contents

```mermaid
flowchart LR
    A["I. Foundations"] --> B["II. Classical ML"]
    B --> C["III. Deep Learning"]
    C --> D["IV. Transformers & LLMs"]
    D --> E["V. Agentic AI Systems"]
    E --> F["VI. Production & Multimodal"]
    F --> G["VII. System Design & Reference"]
```

### [Part I — Mathematical & Data Foundations](docs/01-foundations/README.md)
- **[1.1 Linear Algebra, Matrix Decompositions & Matrix Calculus](docs/01-foundations/01-linear-algebra-and-calculus.md)** — Norms, projections, PSD matrices, SVD & Eckart-Young theorem, condition numbers, Jacobians/Hessians, floating-point stability & Log-Sum-Exp.
- **[1.2 Probability, Information Theory & Experimental Statistics](docs/01-foundations/02-probability-information-theory-and-statistics.md)** — Core distributions, MLE vs. MAP priors, Shannon entropy, cross-entropy, forward/reverse KL asymmetry, statistical power, FDR, and online A/B testing pitfalls (CUPED, peeking, Simpson's paradox).
- **[1.3 Data-Centric ML, EDA & Problem Framing](docs/01-foundations/03-data-centric-ml-eda-and-problem-framing.md)** — Translating KPIs to proxy losses, baseline hierarchies, taxonomy of data leakage, MCAR/MAR/MNAR missingness, and schema contracts.

### [Part II — Classical Machine Learning](docs/02-classical-ml/README.md)
- **[2.1 Linear Models, Convex Optimization & Regularization](docs/02-classical-ml/01-linear-models-optimization-and-regularization.md)** — OLS vs. QR/SVD solvers, Ridge/Lasso/Elastic Net geometry, GLMs, Lipschitz smoothness, SGD, momentum, and L-BFGS.
- **[2.2 Decision Trees, Random Forests & Gradient Boosting](docs/02-classical-ml/02-trees-ensembles-and-gradient-boosting.md)** — CART pruning, bagging variance bounds, second-order Taylor GBDT derivations, XGBoost vs. LightGBM (GOSS/EFB) vs. CatBoost (ordered boosting), and why GBDTs dominate tabular benchmarks.
- **[2.3 Kernels, Probabilistic Models & Unsupervised Learning](docs/02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md)** — Curse of dimensionality, Naive Bayes in log-space, SVM duals & Mercer kernels, K-Means++, DBSCAN/HDBSCAN, SVD-PCA, t-SNE/UMAP pitfalls, Isolation Forest, and Matrix Factorization.
- **[2.4 Evaluation, Calibration, Fairness & Time-Series Forecasting](docs/02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md)** — PR-AUC vs. ROC-AUC, cost-sensitive thresholds, Brier/ECE calibration (Platt vs. Isotonic), purged walk-forward CV, lag feature engineering, and the Chouldechova-Kleinberg fairness impossibility theorem.

### [Part III — Deep Learning & Representation Learning](docs/03-deep-learning/README.md)
- **[3.1 Automatic Differentiation, Backpropagation & Optimization Dynamics](docs/03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md)** — JVP vs. VJP computational graphs, activation geometry, Xavier/Kaiming variance derivations, decoupled AdamW vs. $L_2$ proof, second-order preconditioners, and warmup/cosine/WSD schedules.
- **[3.2 Normalization, Regularization & Training Stability](docs/03-deep-learning/02-normalization-regularization-and-training-stability.md)** — Residual identity highways, BatchNorm vs. LayerNorm vs. RMSNorm, Pre-Norm vs. Post-Norm & QK-Norm, `FP16` vs. `BF16` vs. `FP8` dynamic ranges, and a systematic NaN debugging playbook.
- **[3.3 CNNs, Sequence Models & Latent Generative Models](docs/03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md)** — Receptive fields, depthwise-separable convolutions, LSTM gating, linear State-Space Models (SSM/Mamba), contrastive InfoNCE/CLIP, and Variational Autoencoder ELBO derivations.

### [Part IV — Transformers & Large Language Models](docs/04-transformers-and-llms/README.md)
- **[4.1 Attention Mechanisms & Modern Transformer Architectures](docs/04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md)** — Scaled dot-product attention, MHA vs. MQA vs. GQA vs. MLA KV compression, RoPE & YaRN/NTK context extension, SwiGLU, Sparse Mixture-of-Experts (MoE), and a full PyTorch decoder block.
- **[4.2 Tokenization, Pretraining Pipelines & Neural Scaling Laws](docs/04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md)** — Byte-level BPE & fertility, MinHash deduplication, Chinchilla compute-optimal ($C \approx 6ND$) vs. inference-optimal scaling, FlashAttention SRAM tiling, and 4D distributed parallelism (ZeRO/FSDP, TP, PP, CP).
- **[4.3 Embeddings, Vector Indexing & Hybrid RAG](docs/04-transformers-and-llms/03-rag-embeddings-and-hybrid-retrieval.md)** — Bi-encoders, ColBERT late interaction, HNSW vs. IVF-PQ, BM25 + Dense Reciprocal Rank Fusion (RRF), Cross-Encoder reranking, Contextual Retrieval, and `Recall@k`/`NDCG@k`/faithfulness evaluation.
- **[4.4 Post-Training: PEFT, RLHF, DPO, GRPO & Test-Time Compute](docs/04-transformers-and-llms/04-post-training-peft-rlhf-dpo-and-test-time-compute.md)** — Instruction masking, LoRA/QLoRA (`NF4`), Bradley-Terry reward modeling, PPO vs. DPO closed-form derivations, GRPO verifiable-reward RL, Process Reward Models, and reasoning test-time compute scaling.

### [Part V — Agentic AI & Autonomous Systems](docs/05-agentic-ai-systems/README.md)
- **[5.1 Tool Use, ReAct, Planning & Agent Memory Architectures](docs/05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md)** — CFG constrained decoding, Agent-Computer Interface (ACI) design, ReAct/Plan-and-Execute/Reflexion loops, and 4-tier working/episodic/semantic/procedural memory.
- **[5.2 Multi-Agent Orchestration & Model Context Protocol (MCP)](docs/05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md)** — Compounding step-error mathematics ($p^k$), context-isolated Orchestrator-Workers, verification gates, and MCP Host-Client-Server JSON-RPC primitives (`Tools`, `Resources`, `Prompts`).
- **[5.3 Agent Evaluation Harnesses, Guardrails & Security](docs/05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md)** — Outcome vs. trajectory assertions, `pass@k` discovery vs. `pass^k` production consistency, LLM-as-a-Judge bias mitigation, indirect prompt injection, the Lethal Trifecta, and capability sandboxing.

### [Part VI — GenAI Production Systems & Multimodal Frontiers](docs/06-genai-production-and-frontiers/README.md)
- **[6.1 Inference Optimization, KV-Cache Math & Quantization](docs/06-genai-production-and-frontiers/01-inference-optimization-kv-cache-and-quantization.md)** — GPU Roofline analysis (prefill vs. decode), exact KV-cache sizing, PagedAttention, continuous batching, speculative decoding, FP8/SmoothQuant/GPTQ/AWQ/GGUF internals, and `vLLM`/`SGLang`/`TensorRT-LLM`/`llama.cpp` trade-offs.
- **[6.2 Diffusion, Flow Matching, Multimodal VLMs & World Models](docs/06-genai-production-and-frontiers/02-diffusion-flow-matching-multimodal-and-world-models.md)** — DDPM/DDIM, Rectified Flows & optimal-transport velocity matching, Diffusion Transformers (DiT), Classifier-Free Guidance, late- vs. early-fusion VLMs, audio tokenization, and action-conditioned world models.
- **[6.3 MLOps, LLMOps, Drift Detection & AI Governance](docs/06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md)** — Point-in-time feature stores, shadow/canary rollouts, PSI/KS/MMD drift detection, OpenTelemetry LLM span tracing (`TTFT`/`TPOT`), regression gates, Model Cards, and red-teaming protocols.

### Part VII — Quick Reference & System Design Playbooks
- **[Consolidated Math, Big-O & GPU VRAM Cheat Sheet](docs/07-reference/math-and-complexity-cheatsheet.md)**
- **[End-to-End Production System Design Playbooks](docs/07-reference/system-design-playbooks.md)** *(Real-Time Fraud, Two-Stage Recommender, Enterprise Hybrid RAG, Sandboxed Agent Platform)*
- **[A–Z Technical Glossary & Landmark Research Papers](docs/07-reference/glossary-and-reading-list.md)**

---

## Reading Online, Locally, or Offline

1. **Directly on GitHub**: Start at [`docs/index.md`](docs/index.md) or any chapter above — all LaTeX equations, Mermaid diagrams, tables, and relative navigation links render natively on GitHub.
2. **Interactive Web Site (MkDocs Material)**: Published automatically via GitHub Pages (`.github/workflows/deploy-docs.yml`) with instant full-text search, dark/light themes, and copyable code blocks.
3. **Local Web Server**:
   ```bash
   git clone https://github.com/tejovardhan-makineni/machine-learning-notes.git
   cd machine-learning-notes
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-docs.txt
   mkdocs serve
   ```
   Open `http://127.0.0.1:8000` in your browser.

---

## Quality Assurance

Every pull request runs an automated validation gate (`scripts/validate_notes.py` + `mkdocs build --strict`) checking:
- Zero broken internal relative links across all 28+ documents
- Syntactic validity (`ast.parse`) of every fenced Python/NumPy/PyTorch snippet
- Balanced display-math (`$$`) delimiters and closed diagram/code fences

Run locally at any time with zero external packages:

```bash
python3 scripts/validate_notes.py
```

---

## Contributing

Contributions — from fixing mathematical errata and tightening derivations to documenting real-world production failure modes — are warmly welcomed! Please review [`CONTRIBUTING.md`](CONTRIBUTING.md) and our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

---

## Citation & Dual Open-Source License

If this field guide supports your research, engineering systems, curriculum, or publications, please cite it (GitHub's **"Cite this repository"** button exports BibTeX and APA directly from [`CITATION.cff`](CITATION.cff)):

```bibtex
@book{makineni2026mlfieldguide,
  author    = {Makineni, Tejo Vardhan},
  title     = {The Machine Learning, LLM \& Agentic AI Field Guide: Mathematical Foundations, Architecture Internals, and Production Systems Notes},
  year      = {2026},
  version   = {1.0.0},
  url       = {https://github.com/tejovardhan-makineni/machine-learning-notes}
}
```

- **Written Notes, Mathematical Derivations, Tables & Diagrams**: Licensed under **[Creative Commons Attribution 4.0 International (`CC BY 4.0`)](LICENSE-DOCS)** — free to share and adapt for any purpose with attribution to **Tejo Vardhan Makineni**.
- **Reference Code Snippets, Scripts & Configuration**: Licensed under the **[MIT License](LICENSE)**.
