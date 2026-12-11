# The Machine Learning, LLM & Agentic AI Field Guide

**Open-source mathematical foundations, architecture internals, production engineering playbooks, and failure-mode diagnostics — from linear algebra, causal inference, and gradient boosting to modern Transformers, alignment, multi-agent systems, multimodal world models, and GPU inference optimization.**

---

## Design Philosophy

Most machine learning resources fall into one of two extremes: abstract textbook proofs disconnected from hardware realities, or shallow API tutorials that break the moment distributions shift or latency budgets tighten.

This handbook bridges both worlds. Every chapter follows a strict four-layer progression:

1. **Geometric & Information-Theoretic Intuition** — *Why* an algorithm or architecture exists and what failure mode it resolves.
2. **Exact Mathematical Formulation** — Clean derivations, asymptotics, memory/FLOP budgets, and explicit regularity assumptions.
3. **Minimal Reference Implementation** — Idiomatic, dependency-light Python / NumPy / PyTorch code showing the mechanics without framework magic.
4. **Production Failure Modes & Diagnostics** — What silently degrades or crashes in real deployments (data leakage, calibration drift, mixed-precision underflow, KV-cache exhaustion, RAG permission leakage, indirect prompt injection) and how to mitigate it.

> **Companion Hands-On Lab Curriculum:** Pair these reference notes with [**`tejovardhan-makineni/mlearning`**](https://github.com/tejovardhan-makineni/mlearning) — **58 offline-ready Jupyter notebooks** (`01`–`53` plus 5 companion `b`-lessons) with local datasets, visual intuition roadmaps, graded homework, and executable evaluation harnesses.

---

## Architecture of the Handbook

```mermaid
flowchart LR
    P1["Part I: Foundations"] --> P2["Part II: Classical ML"]
    P2 --> P3["Part III: Deep Learning"]
    P3 --> P4["Part IV: Transformers & LLMs"]
    P4 --> P5["Part V: Agentic AI Systems"]
    P5 --> P6["Part VI: Multimodal & MLOps"]
    P6 --> P7["Part VII: System Design & Reference"]
```

| Part | Focus Area | Chapters |
| :--- | :--- | :--- |
| **[I. Foundations](./01-foundations/README.md)** | Linear algebra, SVD, matrix calculus, numerical stability, probability, softmax Jacobian, KL asymmetry, A/B testing (`CUPED`), causal inference (`do`-calculus, AIPW, uplift), metrics & data leakage firewalls | [1.1 Linear Algebra & Calculus](./01-foundations/01-linear-algebra-and-calculus.md) · [1.2 Probability, Info Theory, Stats & Causality](./01-foundations/02-probability-information-theory-and-statistics.md) · [1.3 Data-Centric ML, Metrics & Framing](./01-foundations/03-data-centric-ml-eda-and-problem-framing.md) |
| **[II. Classical ML](./02-classical-ml/README.md)** | Linear models, convex optimization, Ridge/Lasso, CART, Random Forests, GBDTs vs. `TabPFN-v2`/`TabM`, SVMs, GMM/EM, GPs, PCA, calibration, Conformal Prediction, survival/time series, Bayesian HPO, fairness | [2.1 Linear & Convex Opt](./02-classical-ml/01-linear-models-optimization-and-regularization.md) · [2.2 Trees, GBDTs & TabPFN](./02-classical-ml/02-trees-ensembles-and-gradient-boosting.md) · [2.3 Kernels, GMM/GPs & Unsupervised](./02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md) · [2.4 Calibration, Conformal, Fairness & TS](./02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) |
| **[III. Deep Learning](./03-deep-learning/README.md)** | Reverse-mode autodiff (`VJP`), Xavier/Kaiming init, `AdamW`/`Muon` & `\mu P` scaling, residual highways, `RMSNorm`, `BF16`/`FP8` & `torch.compile`, CNNs, `Mamba-2` SSD, `SigLIP`/`JEPA`, VAEs, Graph Neural Networks (`MPNN`/`EGNN`) | [3.1 Autodiff, Optimizers & muP](./03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md) · [3.2 Normalization, Precision & Compile](./03-deep-learning/02-normalization-regularization-and-training-stability.md) · [3.3 CNNs, SSMs, SSL & VAEs](./03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md) · [3.4 Graph Neural Networks & Geometric DL](./03-deep-learning/04-graph-neural-networks-and-geometric-dl.md) |
| **[IV. Transformers & LLMs](./04-transformers-and-llms/README.md)** | `MHA`/`GQA`/`MLA` & Hybrid Linear/SSM stacks, `RoPE`, `SwiGLU`, `MoE`, BPE, `MTP`, `FP8`, Chinchilla & 5D (`EP`) scaling, `FlashAttention-3`, `LoRA`/`QLoRA`, `PPO`/`DPO`/`Dr. GRPO` & Agentic RL, `GraphRAG`/`ColPali` Hybrid RAG, Roofline, `PagedAttention`, Disaggregated `P/D`, `EAGLE-3` & Quantization | [4.1 Attention, Hybrid SSMs & MoE](./04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md) · [4.2 Pretraining, MTP & 5D Scaling](./04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md) · [4.3 PEFT, DPO, RLVR & TTC](./04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md) · [4.4 Embeddings, GraphRAG & Hybrid RAG](./04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md) · [4.5 Roofline, KV-Cache, P/D & Quant](./04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md) |
| **[V. Agentic AI Systems](./05-agentic-ai-systems/README.md)** | Constrained decoding, `ACI` tool schemas, `ReAct`/`Reflexion`/`LATS`, 4-tier memory & prompt-caching unit economics, exact Markov retry math, `CodeAct`, `MCP` & `A2A`, unbiased `pass^k`, 2026 benchmark forensics, fail-closed security | [5.1 Tools, ReAct, Memory & Cache Econ](./05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md) · [5.2 Multi-Agent, CodeAct, MCP & A2A](./05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md) · [5.3 Agent Evals, Benchmarks & Security](./05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md) |
| **[VI. Multimodal & MLOps](./06-genai-production-and-frontiers/README.md)** | `DDPM`/`DDIM`, Flow Matching, `Reflow` & 3D Video `DiT`s; `SigLIP`/Omni VLMs, Active Visual Reasoning, Full-Duplex RVQ Speech, Flow-Matching `VLA` Robotics & `JEPA` World Models; Feature Stores, `PSI`/KS/MMD drift & `LLMOps` | [6.1 Diffusion, Flow Matching & Video DiTs](./06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md) · [6.2 VLMs, Full-Duplex Speech, VLA & World Models](./06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md) · [6.3 MLOps, LLMOps, Drift & Governance](./06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md) |
| **[VII. Quick Reference](./07-reference/README.md)** | 58-notebook lab map, consolidated equations, Big-O & VRAM calculators, 4 end-to-end production ML/LLM/Agent system design blueprints, A–Z glossary, 48+ landmark papers | [Math & VRAM Cheat Sheet](./07-reference/math-and-complexity-cheatsheet.md) · [System Design Playbooks](./07-reference/system-design-playbooks.md) · [Glossary & Reading List](./07-reference/glossary-and-reading-list.md) |

---

## Curated Study Tracks

Depending on your role and immediate goals, follow one of four self-contained prerequisite paths:

- **First-Principles ML Engineer (Full Sequential Path)**: Start at [Part I: Foundations](./01-foundations/README.md) -> [Part II: Classical ML](./02-classical-ml/README.md) -> [Part III: Deep Learning](./03-deep-learning/README.md) -> [Part IV: Transformers & LLMs](./04-transformers-and-llms/README.md).
- **LLM & Applied AI Engineer**: Read [1.2 KL Asymmetry & Softmax Jacobian](./01-foundations/02-probability-information-theory-and-statistics.md) -> [3.1 SwiGLU, AdamW/Muon & muP](./03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md) -> [3.2 RMSNorm, BF16/FP8 & torch.compile](./03-deep-learning/02-normalization-regularization-and-training-stability.md) -> [Part IV: Transformers & LLMs (Ch 4.1–4.5)](./04-transformers-and-llms/README.md).
- **Agentic Systems Architect**: Read [4.3 Post-Training, RLVR & Test-Time Compute](./04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md) -> [4.4 Hybrid & Agentic RAG](./04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md) -> [4.5 KV-Cache & Prefix Caching](./04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md) -> [Part V: Agentic AI Systems](./05-agentic-ai-systems/README.md) -> [6.3 LLMOps & Observability](./06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md).
- **Staff / Principal System Design & Sizing Review**: Review [1.3 Framing, Metrics & Leakage](./01-foundations/03-data-centric-ml-eda-and-problem-framing.md) -> [2.4 Calibration, Conformal, Fairness & TS](./02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) -> [Math, Big-O & VRAM Cheat Sheet](./07-reference/math-and-complexity-cheatsheet.md) -> [Production System Design Playbooks](./07-reference/system-design-playbooks.md).

---

## Attribution & Open-Source Licensing

Authored and maintained by **Tejo Vardhan Makineni** ([@tejovardhan-makineni](https://github.com/tejovardhan-makineni)):
- **Prose, Mathematical Derivations, Tables & Diagrams**: Licensed under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**.
- **Code Snippets & Tooling**: Licensed under the **MIT License**.
