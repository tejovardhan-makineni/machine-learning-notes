# Changelog

All notable changes to **The Machine Learning, LLM & Agentic AI Field Guide** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-11

### Added
- **Complete 22-Chapter Book Edition (`book/`)**: Authored ***Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents*** (`144,092` words across 33 modular manuscript files, compiled into [`book/BOOK_READING_EDITION.md`](book/BOOK_READING_EDITION.md) and a typeset **266-page 7×10-inch print-ready PDF** in [`book/dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf`](book/dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf)), including:
  - 8 original quantitative `Matplotlib` vector SVG figures (`book/figures/*.svg`) and 32 architectural diagrams.
  - 66 end-of-chapter mathematical, numerical, and system-design problems (`Exercises 1.1–22.3`) with 100% complete worked solutions (`Appendix B`, `1,039` lines).
  - Annotated 66-paper bibliography (`Appendix C`), 68-term section-indexed Glossary (`book/manuscript/99-back-matter/glossary-and-index.md`), and complete commercial/university-press submission package (`book/publishing/01..04`).
- **New & Expanded Field-Guide Chapters (`docs/`)**:
  - `docs/03-deep-learning/04-graph-neural-networks-and-geometric-dl.md`: Permutation equivariance, MPNNs, `GCN`, `GraphSAGE`, `GATv2`, 1-WL limits, $E(3)$-equivariant `EGNN`, and Dirichlet-energy over-smoothing vs. curvature over-squashing.
  - `docs/06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md`: Dynamic `NaViT`, `SigLIP`, Omni VLMs, Active Visual Reasoning, Full-Duplex `RVQ` Speech-Language models, Flow-Matching `VLA` robotics policies, and `JEPA` World Models.
  - `docs/07-reference/README.md`: Complete 58-notebook companion lab mapping table across Parts I–VII.
  - Added Causal Inference (`do`-calculus, Doubly-Robust `AIPW`, Uplift/CATE), Conformal Prediction (`Split`/`CQR`/`APS`), `TabPFN-v2`/`TabM` vs. GBDTs, $\mu\text{P}$ scaling, `torch.compile` SRAM kernel fusion, Hybrid Linear-Attention/SSM + Global Attention (`NSA`/`MoBA`/`DSA`), 5D Expert Parallelism (`EP`), `Dr. GRPO`/`DAPO`/`GSPO` & Multi-Turn Agentic RL, `GraphRAG`/`ColPali`, Disaggregated Prefill-Decode (`P/D`), `CodeAct`/`A2A`, and 2026 benchmark forensics (`SWE-bench Pro`, `FrontierMath`, `HLE`, `ARC-AGI-3`, $\tau$-bench).
- **Independent Peer-Review & Acquisitions Audit Logs (`reviews/`)**: Archived line-by-line technical notes review (`reviews/01-independent-notes-technical-review.md`) and acquisitions/print-production review (`reviews/02-independent-book-acquisitions-and-technical-review.md`).

### Changed & Fixed
- Reordered Part IV so Post-Training (`4.3`) precedes Hybrid RAG (`4.4`) and Inference/KV-Cache/Quantization (`4.5`) completes the single-model LLM stack prior to Part V (`Agentic AI Systems`).
- Fixed 50+ mathematical, statistical, SQL, and PyTorch edge cases surfaced across two independent zero-context audit passes (unbiased hypergeometric $\widehat{\mathrm{pass}^k} = \binom{c}{k}/\binom{n}{k}$, exact Markov retry series, tight `RoPE`-invariant `QK-Norm` bounds, `BF16`-preserving `RMSNorm`, pre-`exp` masked `GRPO`, out-of-loop `RVQ` Straight-Through Estimator, intra-chunk `VLA` action attention, tie-aware weighted `PAVA`, binary-safe `PSI`, and cold-start-preserving `ASOF LEFT JOIN` SQL).

## [1.0.0] - 2026-12-10

### Added
- **Part I — Mathematical & Data Foundations** (`docs/01-foundations/`): Linear algebra, SVD, matrix calculus, numerical stability, probability distributions, information theory (entropy, KL divergence asymmetry), frequentist/Bayesian statistical inference, A/B testing pitfalls, and data-centric ML leakage taxonomy.
- **Part II — Classical Machine Learning** (`docs/02-classical-ml/`): Linear models, convex optimization, Ridge/Lasso/Elastic Net geometry, CART, Random Forests, second-order Gradient Boosted Decision Trees (XGBoost/LightGBM/CatBoost), SVMs & Mercer kernels, unsupervised clustering & manifold learning, probability calibration, purged time-series cross-validation, and algorithmic fairness impossibility theorems.
- **Part III — Deep Learning** (`docs/03-deep-learning/`): Forward/reverse-mode automatic differentiation, Xavier/Kaiming initialization derivations, AdamW decoupled weight decay dynamics, residual highways, BatchNorm/LayerNorm/RMSNorm stability, mixed-precision (`fp16`/`bf16`) diagnostics, CNNs, RNNs/SSMs, contrastive InfoNCE, and Variational Autoencoders (ELBO).
- **Part IV — Transformers & Large Language Models** (`docs/04-transformers-and-llms/`): Scaled dot-product attention, MHA/MQA/GQA/MLA KV-cache trade-offs, RoPE & context extension, SwiGLU, Sparse Mixture-of-Experts (MoE), byte-level BPE tokenization, Chinchilla & inference-optimal scaling laws, ZeRO/FSDP/TP/PP distributed training, FlashAttention IO complexity, BM25 + Dense + RRF hybrid RAG, LoRA/QLoRA, RLHF/PPO, DPO, GRPO, and test-time compute scaling.
- **Part V — Agentic AI & Autonomous Systems** (`docs/05-agentic-ai-systems/`): Constrained decoding, ergonomic tool contracts, ReAct/Plan-and-Execute/Reflexion control loops, multi-tier memory architectures, multi-agent orchestration topologies, compounding error math, Model Context Protocol (MCP) internals, `pass@k` vs. `pass^k` evaluation harnesses, LLM-as-a-Judge calibration, and indirect prompt-injection defense-in-depth.
- **Part VI — GenAI Production Systems & Multimodal Frontiers** (`docs/06-genai-production-and-frontiers/`): GPU roofline analysis (compute-bound prefill vs. bandwidth-bound decode), KV-cache memory formulas, PagedAttention, speculative decoding, FP8/AWQ/GPTQ/GGUF quantization, DDPM/DDIM diffusion, Flow Matching & DiT, multimodal VLMs & world models, PSI/embedding drift detection, and LLMOps governance.
- **Part VII — Quick Reference & System Design Playbooks** (`docs/07-reference/`): Consolidated Big-O & VRAM estimation cheat sheet, four end-to-end production ML/LLM/Agent system design blueprints, A-to-Z technical glossary, and curated foundational paper reading list.
- **Open-Source Infrastructure**: Dual MIT (`LICENSE`) + CC BY 4.0 (`LICENSE-DOCS`) licensing, `CITATION.cff`, `.zenodo.json` DOI metadata, MkDocs Material configuration (`mkdocs.yml`), automated link/math/AST validator (`scripts/validate_notes.py`), and GitHub Actions CI + GitHub Pages deployment workflows.
