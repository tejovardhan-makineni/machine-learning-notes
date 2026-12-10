# Changelog

All notable changes to **The Machine Learning, LLM & Agentic AI Field Guide** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
