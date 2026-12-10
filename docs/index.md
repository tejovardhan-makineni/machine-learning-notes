# The Machine Learning, LLM & Agentic AI Field Guide

**Open-source mathematical foundations, architecture internals, production engineering playbooks, and failure-mode diagnostics — from linear algebra and gradient boosting to modern Transformers, alignment, multi-agent systems, and GPU inference optimization.**

---

## Design Philosophy

Most machine learning resources fall into one of two extremes: abstract textbook proofs disconnected from hardware realities, or shallow API tutorials that break the moment distributions shift or latency budgets tighten.

This handbook bridges both worlds. Every chapter follows a strict four-layer progression:

1. **Geometric & Information-Theoretic Intuition** — *Why* an algorithm or architecture exists and what failure mode it resolves.
2. **Exact Mathematical Formulation** — Clean derivations, asymptotics, memory/FLOP budgets, and explicit assumptions.
3. **Minimal Reference Implementation** — Idiomatic, dependency-light Python / NumPy / PyTorch code showing the mechanics without framework magic.
4. **Production Failure Modes & Diagnostics** — What silently degrades or crashes in real deployments (data leakage, calibration drift, mixed-precision underflow, KV-cache exhaustion, RAG permission leakage, indirect prompt injection) and how to mitigate it.

> **Companion Hands-On Lab Curriculum:** Pair these reference notes with [**`tejovardhan-makineni/mlearning`**](https://github.com/tejovardhan-makineni/mlearning) — **58 offline-ready Jupyter notebooks** with local synthetic/real-style datasets, visual intuition roadmaps, graded homework, and executable evaluation harnesses.

---

## Architecture of the Handbook

```mermaid
flowchart LR
    P1["Part I: Foundations"] --> P2["Part II: Classical ML"]
    P2 --> P3["Part III: Deep Learning"]
    P3 --> P4["Part IV: Transformers & LLMs"]
    P4 --> P5["Part V: Agentic AI Systems"]
    P5 --> P6["Part VI: Production & Multimodal"]
    P6 --> P7["Part VII: System Design & Cheat Sheets"]
```

| Part | Focus Area | Chapters |
| :--- | :--- | :--- |
| **[I. Foundations](./01-foundations/README.md)** | Linear algebra, SVD, matrix calculus, numerical stability, probability, KL asymmetry, hypothesis/A/B testing, data leakage taxonomy | [1.1 Linear Algebra & Calculus](./01-foundations/01-linear-algebra-and-calculus.md) · [1.2 Probability, Info Theory & Stats](./01-foundations/02-probability-information-theory-and-statistics.md) · [1.3 Data-Centric ML & Framing](./01-foundations/03-data-centric-ml-eda-and-problem-framing.md) |
| **[II. Classical ML](./02-classical-ml/README.md)** | Linear models, convex optimization, Ridge/Lasso, CART, Random Forests, GBDTs (XGBoost/LightGBM/CatBoost), SVMs, PCA, calibration, fairness, time series | [2.1 Linear & Convex Opt](./02-classical-ml/01-linear-models-optimization-and-regularization.md) · [2.2 Trees & GBDTs](./02-classical-ml/02-trees-ensembles-and-gradient-boosting.md) · [2.3 Kernels & Unsupervised](./02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md) · [2.4 Eval, Calibration, Fairness & TS](./02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) |
| **[III. Deep Learning](./03-deep-learning/README.md)** | Reverse-mode autodiff (VJP), Xavier/Kaiming init, AdamW dynamics, residual highways, RMSNorm/LayerNorm, BF16/FP8 stability, CNNs, SSMs, InfoNCE, VAEs | [3.1 Autodiff & Optimizers](./03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md) · [3.2 Normalization & Stability](./03-deep-learning/02-normalization-regularization-and-training-stability.md) · [3.3 CNNs, Sequences & Latent Gen](./03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md) |
| **[IV. Transformers & LLMs](./04-transformers-and-llms/README.md)** | MHA/MQA/GQA/MLA attention, RoPE, SwiGLU, Sparse MoE, BPE tokenization, Chinchilla & inference scaling, FlashAttention, 4D parallelism, Hybrid RAG, LoRA/QLoRA, PPO, DPO, GRPO, Test-Time Compute | [4.1 Attention, GQA, MLA & MoE](./04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md) · [4.2 Pretraining & Scaling](./04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md) · [4.3 Embeddings & Hybrid RAG](./04-transformers-and-llms/03-rag-embeddings-and-hybrid-retrieval.md) · [4.4 PEFT, RLHF, DPO & TTC](./04-transformers-and-llms/04-post-training-peft-rlhf-dpo-and-test-time-compute.md) |
| **[V. Agentic AI Systems](./05-agentic-ai-systems/README.md)** | Constrained decoding, ACI tool schemas, ReAct/Reflexion, 4-tier agent memory, multi-agent topologies, compounding error math, Model Context Protocol (MCP), `pass@k` vs. `pass^k`, prompt-injection defense | [5.1 Tools, ReAct & Memory](./05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md) · [5.2 Multi-Agent & MCP](./05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md) · [5.3 Agent Evals & Security](./05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md) |
| **[VI. Production & Multimodal](./06-genai-production-and-frontiers/README.md)** | GPU roofline model, KV-cache sizing, PagedAttention, speculative decoding, FP8/AWQ/GPTQ quantization, DDPM, Flow Matching, DiT, VLMs, world models, PSI drift, LLMOps governance | [6.1 Inference, KV-Cache & Quant](./06-genai-production-and-frontiers/01-inference-optimization-kv-cache-and-quantization.md) · [6.2 Diffusion, Flow & Multimodal](./06-genai-production-and-frontiers/02-diffusion-flow-matching-multimodal-and-world-models.md) · [6.3 MLOps, LLMOps & Governance](./06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md) |
| **VII. Quick Reference** | Consolidated equations, Big-O & VRAM calculators, 4 end-to-end production ML/LLM system design blueprints, A–Z glossary, 35+ landmark papers | [Math & VRAM Cheat Sheet](./07-reference/math-and-complexity-cheatsheet.md) · [System Design Playbooks](./07-reference/system-design-playbooks.md) · [Glossary & Reading List](./07-reference/glossary-and-reading-list.md) |

---

## Curated Study Tracks

Depending on your role and immediate goals, follow one of four targeted paths:

- **First-Principles ML Engineer (Full Sequential Path)**: Start at [Part I: Foundations](./01-foundations/README.md) -> [Part II: Classical ML](./02-classical-ml/README.md) -> [Part III: Deep Learning](./03-deep-learning/README.md) -> [Part IV: Transformers & LLMs](./04-transformers-and-llms/README.md).
- **LLM & Applied AI Engineer**: Jump straight to [3.2 Normalization & BF16 Stability](./03-deep-learning/02-normalization-regularization-and-training-stability.md) -> [Part IV: Transformers & LLMs](./04-transformers-and-llms/README.md) -> [6.1 Inference, KV-Cache & Quantization](./06-genai-production-and-frontiers/01-inference-optimization-kv-cache-and-quantization.md).
- **Agentic Systems Architect**: Read [4.3 Hybrid RAG](./04-transformers-and-llms/03-rag-embeddings-and-hybrid-retrieval.md) -> [4.4 Post-Training & Test-Time Compute](./04-transformers-and-llms/04-post-training-peft-rlhf-dpo-and-test-time-compute.md) -> [Part V: Agentic AI Systems](./05-agentic-ai-systems/README.md) -> [6.3 LLMOps & Observability](./06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md).
- **Staff / Principal System Design & Sizing Review**: Review [1.3 Data-Centric ML & Leakage](./01-foundations/03-data-centric-ml-eda-and-problem-framing.md) -> [2.4 Calibration, Fairness & Time Series](./02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) -> [Math, Big-O & VRAM Cheat Sheet](./07-reference/math-and-complexity-cheatsheet.md) -> [Production System Design Playbooks](./07-reference/system-design-playbooks.md).

---

## Attribution & Open-Source Licensing

Authored and maintained by **Tejo Vardhan Makineni** ([@tejovardhan-makineni](https://github.com/tejovardhan-makineni)):
- **Prose, Mathematical Derivations, Tables & Diagrams**: Licensed under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**.
- **Code Snippets & Tooling**: Licensed under the **MIT License**.
