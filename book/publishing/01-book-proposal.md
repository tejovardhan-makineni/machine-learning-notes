# Book Proposal — *Foundations to Frontiers*

## Title, Subtitle & Author

**Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents**  
*Mathematical Principles, Architecture Internals, and Production Systems*

**Author:** Tejo Vardhan Makineni

---

## Executive Pitch (One Sentence)

A mathematically rigorous yet hardware-grounded practitioner's volume that unifies classical machine learning, modern Transformer and hybrid state-space internals, verifiable-reward alignment, multi-agent systems, multimodal flow-matching models, and GPU inference physics into a single cohesive engineering discipline.

---

## Manuscript & Package Status (December 2026)

- **Complete 22-Chapter Manuscript + 4 Appendices (~140,000 words — ~300 pages in compact single-spaced 7×10-inch evaluation proof; ~420–460 pages in standard commercial 7×10 trade print layout)** assembled across **Six Parts**:
  - Single-volume portable reading manuscript: [`BOOK_READING_EDITION.md`](../BOOK_READING_EDITION.md)
  - Modular source chapters: [`manuscript/`](../manuscript/) (`00-front-matter.md`, 6 Part Openers, `ch01`–`ch22`, `Appendix A`–`C`, `Glossary & Index`)
  - Typeset **7×10-inch print-ready evaluation PDF**: [`dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf`](../dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf)
- **Pedagogical & Reference Apparatus Included**:
  - **66 End-of-Chapter Mathematical, Implementation & System Design Exercises** (3 per chapter across Chapters 1–22) with **100% Complete Worked Solutions in Appendix B** (passing the technical buyer & university instructor adoption test).
  - **22+ Dependency-Light Python / NumPy / PyTorch Reference Listings** verified via automated AST parsing.
  - **8 Quantitative `Matplotlib` Vector SVG Plots + 32 Architecture & Decision Diagrams** and **66 Landmark Papers Across 57 Annotated Entries (1951–2025)** with verified arXiv IDs and DOIs.
  - **Companion Open-Source Lab Ecosystem**: Paired directly with [`github.com/tejovardhan-makineni/mlearning`](https://github.com/tejovardhan-makineni/mlearning) (**58 offline-ready Jupyter notebooks** with local synthetic/tabular/text datasets and automated CI), giving university courses and self-learners an instant zero-API-cost laboratory companion.

---

## The Market Gap & Why Readers Need This Book Now

Between 2023 and late 2026, day-to-day AI engineering fractured into two incompatible bookshelves:

1. **Mathematical & Classical Textbooks** (*Bishop's Deep Learning: Foundations and Concepts*, *Murphy's Probabilistic Machine Learning*, *Deisenroth's Mathematics for Machine Learning*): Exceptional on probability, SVMs, and early neural networks, **but silent on the systems and architectures that dominate 2026 production** — Multi-Head Latent Attention (`MLA`), Hybrid Linear-Attention / `Mamba-2` stacks, `Dr. GRPO` / verifiable-reward RL, Roofline-bounded `PagedAttention` and Prefill-Decode (`P/D`) disaggregation, `NVFP4`/`AWQ` quantization, Model Context Protocol (`MCP`), unbiased $\widehat{\mathrm{pass}^k}$ agent evaluation, and fail-closed prompt-injection firewalls.
2. **High-Level Applied LLM & Agent Books** (*Huyen's AI Engineering*, *Géron's Hands-On Machine Learning*, framework cookbooks): Excellent on product workflows and system topology, **but intentionally skip the underlying derivations and numerical failure mechanics** — why `BF16 * FP32` inside `RMSNorm` crashes `FlashAttention`, why plug-in `(c/n)^k` overestimates agent reliability by $3.5\times$, why outer `WHERE` filters on `ASOF JOIN` feature stores drop 100% of cold-start fraudsters, why unmasked padding logits trigger IEEE-754 `inf * 0.0 = NaN` explosions in `GRPO`, and how Conformal Prediction guarantees finite-sample coverage when softmax probabilities miscalibrate.

**Foundations to Frontiers** occupies the exact high-value intersection between Bishop/Murphy and Kleppmann/Huyen: **first-principles mathematics tightly coupled to hardware physics and production postmortems.**

---

## Competitive Comparison Matrix

| Comparable Title (Publisher, Year) | Strengths | What It Leaves Out | How *Foundations to Frontiers* Differentiates |
| :--- | :--- | :--- | :--- |
| **Chip Huyen**, *AI Engineering* (O'Reilly, 2025) | Clear product-centric LLM/RAG/eval workflows and vendor-neutral systems advice | Minimal mathematical derivations; does not cover linear algebra, convex/GBDT tabular ML, GNNs, or code-level kernel/attention internals | Provides exact derivations, PyTorch/NumPy implementations from scratch, classical + tabular foundation ML (`TabPFN-v2`), and late-2026 RLVR/Disaggregated-P/D/VLA frontiers |
| **Christopher M. Bishop & Hugh Bishop**, *Deep Learning: Foundations and Concepts* (Springer, 2024) | Gold-standard mathematical exposition of probability, backprop, VAEs, and diffusion | Stops at 2022–2023 dense Transformers; no GQA/MLA, MoE/EP, KV-cache Roofline math, RAG, RLVR/GRPO, MCP agents, or LLMOps | Bridges rigorous derivations directly into GPU HBM bandwidth budgets, quantization, hybrid RAG, multi-agent reliability math, and production drift/security |
| **Sebastian Raschka**, *Build a Large Language Model (From Scratch)* (Manning, 2024) | Accessible step-by-step PyTorch tutorial building a GPT-2-style model | Narrowly scoped to basic dense pretraining + SFT; omits classical ML, causal/conformal stats, MoE, 5D parallelism, RAG, agents, multimodal flow matching, and serving | Covers the full ML + LLM + Agentic + Multimodal stack at Staff/graduate depth with 66 worked design/derivation problems and 58 companion lab notebooks |
| **Kevin P. Murphy**, *Probabilistic Machine Learning* Vols. 1–2 (MIT Press, 2022–2023) | Encyclopedic probabilistic reference | Academic survey format; predates modern reasoning LLMs, RLVR, MCP/A2A agent protocols, PagedAttention, and Rectified Flow/DiT video & VLA models | Opinionated practitioner synthesis (~420–460 standard trade print pages) built around production decision matrices, hardware sizing formulas, and failure-mode postmortems |
| **Aurélien Géron**, *Hands-On Machine Learning* 3e (O'Reilly, 2022) | Huge commercial bestseller across classical `scikit-learn` + introductory DL | Tied heavily to legacy TensorFlow/Keras APIs; predates modern post-training, agentic systems, KV-cache serving, and tabular foundation models | Framework-minimal PyTorch/NumPy core mechanics that age cleanly, updated through late-2026 architectures and benchmarks |

---

## Target Readership

1. **Primary Practitioner Audience:** Machine learning engineers, applied AI engineers, backend/systems engineers transitioning into LLM and agent infrastructure, data scientists, and technical leads who want to move beyond prompt-wrapper APIs to full-stack architectural mastery.
2. **Graduate & Upper-Division University Courses:** Ideal single-volume textbook for modern *Machine Learning Systems*, *Foundation Models & Agentic AI*, or *Applied Deep Learning* sequences (supported out-of-the-box by 66 worked end-of-chapter problems and 58 zero-cost offline Jupyter labs).
3. **Staff / Principal Interview & Architecture Preparation:** Complete mathematical and systems sizing reference for senior ML system design (`TTFT`/`TPOT`, `16B/param` ZeROVRAM, `KV` GiB budgets, `ASOF JOIN` feature stores, `RRF` + `ColPali` RAG, fail-closed agent sandboxes).

**Prerequisites:** Working fluency in Python and undergraduate calculus/linear algebra (refreshed from an engineering perspective in Part I).

---

## Annotated 22-Chapter Table of Contents

### Front Matter
- Preface · Who This Book Is For · Four Reader Routes · Mathematical Notation & Conventions

### Part I — Mathematical, Statistical, and Data Foundations
- **Chapter 1: The Geometry of Data and Floating-Point Reality** — Vector norms, orthogonal projections, PSD matrices, SVD & Eckart-Young low-rank optimality, condition numbers $\kappa(\mathbf{A})$, matrix calculus & reverse-mode VJPs on DAGs, IEEE-754 floating-point catastrophic cancellation, and the `Log-Sum-Exp` invariant.
- **Chapter 2: Uncertainty, Information, Experimentation, and Causal Uplift** — Core ML distributions, MLE-to-MAP regularization duality, discrete vs. differential entropy, the Softmax Jacobian, Forward vs. Reverse KL mode-seeking asymmetry, multiple-testing FDR (BH vs. BY), online A/B testing (`CUPED`, peeking, SRM, Simpson's paradox), and observational Causal Inference (`do`-calculus, collider bias, Doubly-Robust AIPW, and Uplift/CATE).
- **Chapter 3: Framing Machine Learning Problems and Defeating Data Leakage** — North-star KPIs vs. differentiable proxy losses, selective-label IPW, `PR-AUC` vs. `ROC-AUC` under rare base rates, Bayes cost-optimal thresholds, 4-tier baseline hierarchies, the four-part taxonomy of data leakage, Rubin's MCAR/MAR/MNAR missingness, and fold-safe pipeline contracts.

### Part II — Classical Machine Learning and Tabular Systems
- **Chapter 4: Linear Models, Sparsity Geometry, and Convex Optimization** — OLS normal equations vs. QR/SVD/LSQR solvers, Gauss-Markov theorem, Ridge/Lasso/Elastic Net constraint geometry, proximal soft-thresholding (`FISTA`), GLM convexity, Lipschitz step-size bounds, Nesterov acceleration vs. Heavy-Ball, and damped Newton-IRLS / L-BFGS.
- **Chapter 5: Decision Trees, Gradient Boosting Machines, and Tabular Foundation Models** — CART pruning, bagging variance floors, MDI bias vs. permutation/TreeSHAP, 2nd-order Taylor GBDT derivations, XGBoost vs. LightGBM (`GOSS`/`EFB`) vs. CatBoost (oblivious `$2^D$` tables & ordered target stats), and the 2026 tabular decision boundary (`TabPFN-v2` / `TabM` vs. GBDTs).
- **Chapter 6: Kernel Methods, Probabilistic Clustering, and Manifold Geometry** — High-dimensional distance concentration, log-space Naive Bayes, Soft-Margin SVM duals & Mercer kernels, Gaussian Processes, K-Means++, GMMs & Expectation-Maximization, HDBSCAN, Thin-SVD PCA, t-SNE/UMAP distortion traps, Isolation Forest, and Biased ALS Matrix Factorization.
- **Chapter 7: Calibration, Conformal Uncertainty, Time Series, and Algorithmic Fairness** — Proper scoring rules, tie-aware weighted PAVA Isotonic & Platt scaling, finite-sample **Conformal Prediction (`Split`, `CQR`, `APS`)**, right-censored survival analysis, purged walk-forward CV, Time-Series Foundation Models (`Chronos-2`/`TimesFM`), Bayesian HPO (`TPE` & `ASHA`), and Chouldechova-Kleinberg fairness impossibility.

### Part III — Deep Learning and Geometric Representations
- **Chapter 8: Automatic Differentiation, Adaptive Preconditioners, and $\mu\text{P}$ Scaling** — Forward JVP vs. $O(1)$ reverse-mode VJP, `GELU`/`SiLU`/`SwiGLU` activation geometry, Xavier & Kaiming proofs, decoupled `AdamW` vs. $L_2$ proof, Newton-Schulz orthogonalized momentum (`Muon`), Maximal Update Parameterization ($\mu\text{P}$), and `WSD` schedules.
- **Chapter 9: Residual Highways, Normalization, Low-Precision Arithmetic, and Kernel Fusion** — Descending Jacobian products, residual identity highways, `BatchNorm`/`LayerNorm`/`RMSNorm`, exact `QK-Norm` bounds, `FP16`/`BF16`/`FP8` (`E4M3`/`E5M2`) dynamic ranges, `torch.compile` Triton SRAM kernel fusion, and a systematic `NaN` debugging playbook.
- **Chapter 10: Inductive Biases — Convolutions, State-Space Duality, Contrastive SSL, and VAEs** — Translation equivariance, depthwise-separable FLOP bounds, `ConvNeXt`, BPTT & LSTM gating, ZOH discretization & `Mamba-2` State-Space Duality (`SSD`), `InfoNCE`/`SigLIP`/`DINOv2`/`I-JEPA`, and full `VAE` ELBO derivations.
- **Chapter 11: Graph Neural Networks and Geometric Equivariance** — Permutation invariance vs. equivariance, Message-Passing Neural Networks (`GCN`, `GraphSAGE`, `GATv2`), 1-Weisfeiler-Leman limits, $E(3)$-equivariant geometric networks (`EGNN`), Dirichlet-energy over-smoothing, and negative-curvature over-squashing.

### Part IV — Transformers and Large Language Models
- **Chapter 12: Inside the Modern Transformer — GQA, MLA, Hybrid SSMs, RoPE, and Sparse MoE** — Scaled dot-product variance proof, `MHA`/`MQA`/`GQA`/`MLA` (prefill uncompressed vs. decode absorbed MQA), 7:1 Hybrid `Gated DeltaNet`/`Mamba-2` + Global Attention stacks, `RoPE` & `YaRN`, `SwiGLU`, and auxiliary-loss-free Sparse `MoE`.
- **Chapter 13: Tokenization, Pretraining Data Engines, Scaling Laws, and 5D Parallelism** — Byte-level BPE & multilingual fertility, Multi-Token Prediction (`MTP`), MinHash+LSH curation, Chinchilla vs. inference-optimal scaling, `FlashAttention-2/3`, Native `FP8` pretraining, and 5D (`DP/ZeRO`, `TP`, `PP`, `CP`, `EP`) parallelism.
- **Chapter 14: Post-Training Alignment — PEFT, DPO, Verifiable-Reward RL, and Test-Time Compute** — Assistant-turn loss masking, idempotent `LoRA`/`QLoRA`/`DoRA`, Bradley-Terry RMs, `PPO` vs. closed-form `DPO`, critic-free `GRPO` & stabilized `Dr. GRPO`/`DAPO`/`GSPO`, Multi-Turn Agentic RL, `PRM`s, and test-time compute scaling.
- **Chapter 15: Retrieval-Augmented Generation — Dense Indexing, Hybrid Fusion, ColPali, and Agentic Search** — RAG vs. Long-Context vs. Fine-Tuning, Matryoshka embeddings, `SPLADE`, `ColBERT` & `ColPali` visual patch retrieval, `HNSW` vs. `IVF-PQ`, `BM25` + Dense `RRF`, `GraphRAG` vs. Iterative Agentic Search, and ACL-safe evaluation.
- **Chapter 16: The Physics of LLM Inference — Roofline Bounds, PagedAttention, P/D Disaggregation, and Quantization** — Compute-bound prefill vs. HBM-bound decode, exact KV-cache sizing, `PagedAttention`, `RadixAttention`, Disaggregated Prefill-Decode (`P/D`), `EAGLE-3`/`MTP` speculative decoding, and `FP8`/`SmoothQuant`/`GPTQ`/`AWQ`/`NVFP4`.

### Part V — Agentic AI and Autonomous Systems
- **Chapter 17: Agent-Computer Interfaces, Constrained Decoding, Planning Loops, and Multi-Tier Memory** — CFG/FSM constrained decoding, poka-yoke `ACI` tool contracts, `ReAct`/Plan-and-Execute/`Reflexion`/`LATS` (UCT/PUCT), 4-tier agent memory, and quadratic multi-turn prompt-caching unit economics.
- **Chapter 18: Multi-Agent Orchestration, Compounding Reliability Math, CodeAct, MCP, and A2A** — Exact Markov retry reliability series, context-isolated Orchestrator-Workers, `CodeAct` programmatic tool composition, vertical `MCP` JSON-RPC primitives & lazy tool hydration, and horizontal `A2A` cross-org delegation.
- **Chapter 19: Evaluating, Benchmarking, and Securing Autonomous Agents** — 3-tier eval pyramid, unbiased `pass@k` vs. hypergeometric $\widehat{\mathrm{pass}^k}$, calibrated LLM-as-a-Judge ($\kappa$ & Rogan-Gladen), 2026 benchmark forensics (`SWE-bench Pro`, `FrontierMath`, `HLE`, `ARC-AGI-3`, $\tau$-bench), indirect prompt injection, the Lethal Trifecta, and fail-closed security gates.

### Part VI — Multimodal Frontiers and Production Engineering
- **Chapter 20: Score Diffusion, Rectified Flow Matching, and Spatiotemporal Video Transformers** — `DDPM`/`DDIM`, Flow Matching, Mini-Batch OT & `Reflow` marginal straightening, `DiT`/`MM-DiT`, `CFG`/ControlNet, and 3D Causal Video VAEs + Video `DiT`s.
- **Chapter 21: Omni-Modal Foundation Models, Full-Duplex Speech, VLA Robotics, and World Models** — Late- vs. Early-Fusion VLMs, Active Visual Reasoning ("Thinking with Images"), Full-Duplex `RVQ` Speech-Language streams, Flow-Matching `VLA` robotics policies ($\pi_0$), Computer-Use GUI agents, and `JEPA` World Models.
- **Chapter 22: Production MLOps, LLMOps Observability, Drift Detection, and End-to-End System Design** — Dual-plane feature stores & cold-start-safe `ASOF JOIN`s, shadow/canary rollouts, tie-safe `PSI`/KS/permutation `MMD`, OpenTelemetry LLM tracing, governance, and 4 complete production architecture blueprints.

### Back Matter
- **Appendix A:** Consolidated Mathematical Equations, Complexity Bounds, and Hardware Sizing Reference
- **Appendix B:** Complete Worked Solutions to All 66 Chapter Exercises (Chapters 1–22)
- **Appendix C:** Annotated Bibliography of 50 Foundational and Frontier Papers
- **Glossary and Subject Index**

---

## Author Biography & Platform *(Author Action Slot Prior to Submission)*

> **Tejo Vardhan Makineni:** `[Insert 4–5 factual sentences summarizing engineering leadership/research background, academic degrees, production ML/AI systems shipped, open-source adoption metrics across tejovardhan-makineni/mlearning and tejovardhan-makineni/machine-learning-notes, and speaking/community reach.]`
