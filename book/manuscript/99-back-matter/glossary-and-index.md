# Glossary and Subject Index

This alphabetical glossary defines sixty-eight core mathematical, architectural, inference, and operational terms used throughout *Foundations to Frontiers*, cross-referenced directly to the primary chapters and decimal sections (`§X.Y`) where each concept is derived and applied.

---

## A – C

- **Activation Checkpointing (Gradient Checkpointing)**
  Discards intermediate intra-layer activations during forward passes and recomputes them during backpropagation ($+33\%$ forward FLOPs): layer-boundary checkpointing reduces activation VRAM across $N_{\mathrm{layers}}$ blocks from $O(N_{\mathrm{layers}} \cdot K_{\mathrm{ops}})$ to $O(N_{\mathrm{layers}})$, while $\sqrt{N_{\mathrm{layers}}}$-segment checkpointing shrinks peak memory sublinearly to $O(\sqrt{N_{\mathrm{layers}}})$. *(See Chapters 9, 13: §9.1, §9.3, §13.5.)*
- **`adaLN-Zero` (Adaptive LayerNorm-Zero)**
  Conditioning block in Diffusion Transformers (`DiT`) regressing feature scale, shift, and zero-initialized residual gates from timestep and conditioning embeddings so every block initializes as an exact identity map. *(See Chapter 20, §20.3.)*
- **Agent-Computer Interface (`ACI`)**
  Ergonomic engineering of poka-yoke tool schemas, absolute-path contracts, idempotency keys, output pagination caps, and actionable structured error diagnostics optimized for LLM tool-calling accuracy. *(See Chapter 17, §17.2.)*
- **Agent-to-Agent Protocol (`A2A`)**
  Horizontal inter-agent delegation protocol enabling autonomous organizational agents to publish capability `Agent Cards`, negotiate asynchronous task lifecycles, and exchange artifacts across trust boundaries without exposing internal weights or memory. *(See Chapter 18, §18.3.)*
- **Arithmetic Intensity ($\mathcal{I}$)**
  Ratio of floating-point operations executed to memory bytes transferred ($\mathrm{FLOPs}/\mathrm{Byte}$), separating Tensor-Core compute-bound kernels ($\mathcal{I} > \mathcal{I}_{\mathrm{ridge}}$) from HBM-bandwidth-bound decode kernels ($\mathcal{I} < \mathcal{I}_{\mathrm{ridge}}$). *(See Chapter 16, §16.1.)*
- **`AWQ` (Activation-Aware Weight Quantization)**
  `W4A16` post-training quantization method protecting the $0.1\text{–}1\%$ of weight channels paired with high-magnitude activations via per-channel scaling prior to integer rounding, avoiding calibration-set overfitting. *(See Chapter 16, §16.4.)*
- **Benjamini-Hochberg False Discovery Rate (`BH-FDR`)**
  Step-up multiple-hypothesis testing procedure sorting $m$ p-values $p_{(1)} \le \dots \le p_{(m)}$ and rejecting up to $\max\{k : p_{(k)} \le \frac{k}{m}q\}$ to bound expected false-discovery proportion $\le q$ across A/B metric suites and multi-feature drift monitors. *(See Chapters 2, 22: §2.4, §22.2.)*
- **Bias-Variance Decomposition**
  Orthogonal decomposition of expected squared generalization error into irreducible observation noise $\sigma^2$, squared structural approximation bias, and finite-sample estimation variance. *(See Chapters 3, 5: §3.2, §5.1, §5.2.)*
- **Brier Score & Expected Calibration Error (`ECE`)**
  Strictly proper quadratic scoring rule and $M$-bin reliability metric evaluating whether predicted probability $\hat{p}$ matches empirical event frequency. *(See Chapter 7, §7.1.)*
- **Catastrophic Cancellation & `Log-Sum-Exp`**
  Loss of significant mantissa bits when subtracting nearly equal floats or overflow when exponentiating large logits; prevented in log-domain softmax and cross-entropy via max-shift $\ln\sum_j e^{z_j - z_{\max}} + z_{\max}$. *(See Chapters 1, 2, 9: §1.6, §2.3, §9.3.)*
- **Chinchilla & Inference-Amortized Scaling Laws**
  Empirical pretraining power laws showing compute-optimal loss scales model size $N$ and tokens $D$ equally ($D^* \approx 20N$ under $C \approx 6ND$), whereas serving-amortized models intentionally over-train smaller backbones to $100\text{–}1500N$. *(See Chapter 13, §13.4.)*
- **Classifier-Free Guidance (`CFG`)**
  Inference velocity extrapolation $\tilde{\mathbf{v}} = \mathbf{v}_{\varnothing} + w(\mathbf{v}_c - \mathbf{v}_{\varnothing})$ amplifying prompt adherence using a single flow or diffusion network trained with $10\text{–}20\%$ conditioning dropout. *(See Chapter 20, §20.3, §20.5.)*
- **`CodeAct` (Executable Code Actions)**
  Agentic execution paradigm emitting sandboxed Python programs that compose control-flow loops, data filtering, and multiple `MCP` tool calls within a single model turn rather than chatty sequential JSON turns. *(See Chapter 18, §18.3.)*
- **`ColBERT` & `ColPali` Late Interaction**
  Multi-vector retrieval architectures retaining token-level text (`ColBERT`) or `ViT` document-patch (`ColPali`) embeddings scored via $\sum_i \max_j \langle \mathbf{q}_i, \mathbf{d}_j \rangle$ (`MaxSim`) to deliver Cross-Encoder precision at pre-indexable ANN latency. *(See Chapters 15, 21: §15.2, §15.3, §21.1.)*
- **Concept Drift**
  Non-stationarity in the true conditional target mapping $P_{\mathrm{prod}}(Y \mid X) \neq P_{\mathrm{train}}(Y \mid X)$, requiring delayed ground-truth label joins or fast implicit user-behavior proxies to detect. *(See Chapter 22, §22.2.)*
- **Condition Number ($\kappa(\mathbf{A})$)**
  Singular-value ratio $\sigma_{\max}(\mathbf{A}) / \sigma_{\min}(\mathbf{A})$ measuring matrix inversion sensitivity and governing the $O(\kappa)$ iteration complexity of unpreconditioned gradient descent ($O(\sqrt{\kappa})$ under Nesterov acceleration). *(See Chapters 1, 4, 8: §1.4, §4.1, §4.4, §8.3.)*
- **Conformal Prediction (`Split`, `CQR`, `APS`)**
  Distribution-free post-hoc uncertainty framework using held-out nonconformity quantiles to wrap arbitrary point or quantile predictors in prediction sets carrying finite-sample marginal coverage $\ge 1 - \alpha$ under exchangeability. *(See Chapter 7, §7.2.)*
- **Constrained Decoding (CFG / FSM)**
  Compiling a JSON Schema or Context-Free Grammar into a pushdown or finite-state automaton that masks syntactically invalid vocabulary logits to $-\infty$ at each decode step. *(See Chapter 17, §17.1.)*
- **Continuous Iteration-Level Batching**
  Inference scheduler freeing completed sequence KV blocks on the exact decode step `<EOS>` is emitted and injecting queued prefill requests on the immediately following forward iteration. *(See Chapter 16, §16.3.)*
- **Covariate Shift**
  Shift in marginal input density $P_{\mathrm{prod}}(X) \neq P_{\mathrm{train}}(X)$ while $P(Y \mid X)$ remains invariant; detectable without ground-truth labels via `PSI`, `KS`, or kernel `MMD`. *(See Chapter 22, §22.2.)*
- **Cross-Encoder vs. Bi-Encoder**
  Bi-encoders embed queries and documents separately for sub-linear ANN candidate generation; Cross-Encoders execute full joint self-attention across `(query, passage)` tokens for high-precision top-$K$ reranking and fast abstention gating. *(See Chapters 15, 22: §15.2, §22.3.)*

---

## D – L

- **Direct Preference Optimization (`DPO`)**
  Closed-form preference alignment objective reparameterizing KL-regularized RLHF rewards analytically via policy-to-reference log-ratios $\beta\ln(\pi_\theta / \pi_{\mathrm{ref}})$ over chosen-versus-rejected completion pairs $(y_w \succ y_l)$. *(See Chapter 14, §14.3.)*
- **Disaggregated Prefill-Decode (`P/D` Serving)**
  Serving topology partitioning compute-bound prompt prefill onto dedicated GPU pools and transferring completed KV caches over high-bandwidth RDMA fabrics to HBM-bandwidth-bound decode pools to eliminate `TTFT`–`TPOT` interference. *(See Chapter 16, §16.3.)*
- **Double Descent**
  Generalization curve where test risk peaks sharply near the classical interpolation threshold ($N_{\mathrm{params}} \approx n_{\mathrm{train}}$) before declining smoothly in the minimum-norm overparameterized regime. *(See Chapters 3, 8: §3.2, §8.3.)*
- **Equivariance vs. Invariance (Graph & Geometric Networks)**
  Structural symmetry ensuring layer representations commute with group actions ($f(g \cdot x) = g \cdot f(x)$) or remain constant ($f(g \cdot x) = f(x)$) across graph node permutations $S_n$ and 3D Euclidean rigid motions $E(3)$. *(See Chapters 10, 11: §10.1, §11.1, §11.3.)*
- **`FlashAttention` (`FlashAttention-2` / `FlashAttention-3`)**
  IO-aware exact attention kernel tiling $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ blocks in fast on-chip SRAM with online `Log-Sum-Exp` rescaling, reducing HBM complexity from $O(L^2)$ to $O(L)$. *(See Chapters 13, 16: §13.5, §16.3.)*
- **Flow Matching & Rectified Flows**
  Continuous generative paradigm regressing deterministic velocity fields $\mathbf{v}_\theta(\mathbf{x}_t, t)$ along linear noise-to-data chords $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$ for few-step Euler ODE synthesis across images, video, and robotic trajectories. *(See Chapters 20, 21: §20.2, §21.3.)*
- **Grouped-Query Attention (`GQA`)**
  Attention layout sharing each Key and Value projection across $g$ query heads, shrinking KV-cache HBM footprint and decode bandwidth traffic by $g\times$ while preserving Multi-Head Attention quality. *(See Chapters 12, 16: §12.2, §16.2.)*
- **`GRPO` & `Dr. GRPO` / `DAPO` (Group Relative Policy Optimization)**
  Critic-free reinforcement learning scoring verifiable rewards across $G$ sampled completions per prompt to form group-normalized advantages (eliminating $\sim 50\%$ PPO value-network VRAM, stabilized against length bias via global token normalization). *(See Chapter 14, §14.3.)*
- **`HNSW` (Hierarchical Navigable Small World)**
  Multi-layer proximity-graph vector index combining coarse long-range expressway links with fine local neighborhoods for logarithmic-time high-recall approximate nearest neighbor search. *(See Chapters 15, 22: §15.3, §22.3.)*
- **Indirect Prompt Injection (`IPI`)**
  Control-flow hijacking vulnerability in which untrusted external content read by an agent (tickets, webpages, documents) embeds adversarial instructions that trigger unauthorized tool mutations or data exfiltration. *(See Chapters 19, 22: §19.3, §22.3.)*
- **`InfoNCE` & `SigLIP` Contrastive Losses**
  Representation objectives aligning paired embeddings: `InfoNCE` optimizes batch-wide softmax cross-entropy against $K$ negatives, whereas `SigLIP` optimizes $B^2$ independent pairwise binary logistic terms without cross-GPU denominator synchronization. *(See Chapters 10, 15, 21: §10.3, §15.2, §21.1.)*
- **`JEPA` (Joint-Embedding Predictive Architecture)**
  Self-supervised and action-conditioned world-model architecture predicting future or masked states strictly in abstract latent space (`EMA` target encoder + `VICReg` / effective-rank collapse prevention) rather than reconstructing stochastic pixel noise. *(See Chapters 10, 21: §10.3, §21.4.)*
- **KV Cache**
  Autoregressive serving buffer persisting past tokens' Key and Value tensors across all layers so each incremental decode step scales linearly as $O(L)$ FLOPs rather than quadratically recomputing $O(L^2)$ prefix interactions. *(See Chapters 12, 16: §12.2, §16.2.)*
- **Lethal Trifecta**
  Critical agent security hazard created whenever a single execution context simultaneously combines (1) private data access, (2) untrusted external input exposure, and (3) external network communication or state-mutating tools. *(See Chapters 19, 22: §19.3, §22.3.)*
- **LLM-as-a-Judge (Calibrated)**
  Automated rubric-grading harness mitigated against position, verbosity, and self-enhancement biases and adjusted against human gold labels via Cohen's $\kappa$ and Rogan-Gladen prevalence correction. *(See Chapters 19, 22: §19.2, §22.2.)*
- **`LoRA`, `QLoRA`, & `DoRA`**
  Parameter-efficient fine-tuning freezing base weights (`BF16` in `LoRA`; `4-bit NF4` + double quantization in `QLoRA`) while learning low-rank updates $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ (or decoupled magnitude-direction updates in `DoRA`). *(See Chapter 14, §14.2.)*

---

## M – P

- **`Mamba-2` & State-Space Duality (`SSD`)**
  Selective linear sequence architecture exploiting exact algebraic duality between input-dependent state-space recurrences and semiseparable masked linear attention for $O(L)$ prefill and $O(1)$-memory autoregressive decode. *(See Chapters 10, 12: §10.2, §12.2.)*
- **Maximal Update Parameterization ($\mu\text{P}$)**
  Width-invariant weight initialization and per-layer learning-rate scaling law ensuring feature learning stays non-trivial as width grows, enabling zero-shot hyperparameter transfer from small proxy runs to frontier pretraining. *(See Chapter 8, §8.2.)*
- **Maximum Mean Discrepancy (`MMD`)**
  Non-parametric RKHS two-sample distance evaluating distributional drift across high-dimensional prompt, passage, or image embeddings via median-heuristic RBF kernels and fast Gram-matrix permutation tests. *(See Chapter 22, §22.2.)*
- **Mixture-of-Experts (`MoE`)**
  Conditionally sparse Transformer layer routing each token to top-$k$ out of $E$ expert FFNs (balanced without auxiliary loss distortion via dynamic router biases), decoupling total parameter capacity from active per-token FLOPs. *(See Chapters 12, 13, 16: §12.4, §13.5, §16.2.)*
- **Model Context Protocol (`MCP`)**
  Open JSON-RPC 2.0 Host-Client-Server interoperability standard exposing external `Tools`, `Resources`, `Prompts`, and `Sampling` over `stdio` and Streamable HTTP transports with on-demand lazy schema hydration. *(See Chapters 18, 22: §18.3, §18.4, §22.3.)*
- **Model FLOPs Utilization (`MFU`)**
  Hardware efficiency ratio comparing achieved useful model arithmetic ($6 N_{\mathrm{active}} \cdot \text{tok/s/GPU}$) against peak datasheet Tensor-Core FLOP/s. *(See Chapter 13, §13.5.)*
- **Multi-Head Latent Attention (`MLA`)**
  Attention architecture compressing Keys and Values jointly into a low-rank latent cache vector $\mathbf{c}_t^{\mathrm{KV}} \in \mathbb{R}^{d_c}$ ($d_c \ll n_h d_h$) whose up-projection matrices absorb algebraically into query/output projections at decode time, cutting KV VRAM by $8\text{–}16\times$. *(See Chapters 12, 16: §12.2, §16.2.)*
- **`Muon` (MomentUm Orthogonalized by Newton-Schulz)**
  Matrix-level hidden-weight optimizer orthogonalizing momentum updates via five-step quintic Newton-Schulz polynomial iterations to equalize gradient step magnitudes across all singular directions without SVD bottlenecks. *(See Chapter 8, §8.3.)*
- **`PagedAttention`**
  Virtual-memory KV-cache manager mapping contiguous logical token positions onto non-contiguous fixed-size physical HBM blocks via per-sequence page tables, cutting KV memory waste below $4\%$. *(See Chapter 16, §16.3.)*
- **`pass@k` vs. `pass^k`**
  Given $c$ successes across $n$ independent trials ($1 \le k \le n$), discovery metric $\widehat{\mathrm{pass}@k} = 1 - \binom{n-c}{k}/\binom{n}{k}$ estimates whether *at least one* trial succeeds, whereas production consistency metric $\widehat{\mathrm{pass}^k} = \binom{c}{k}/\binom{n}{k}$ unbiasedly estimates $p^k$—the probability that *all $k$* trials succeed without failure. *(See Chapters 19, 22: §19.1, §19.4, §22.3.)*
- **Point-in-Time (`AS OF`) Join**
  Temporal feature-store join restricting historical features for event $(e_i, t_i)$ strictly to records observed inside $t_i - \mathrm{TTL} \le t_{\mathrm{feature}} \le t_i$ (evaluating `TTL` inside `SELECT CASE WHEN` to preserve cold-start rows), eliminating leakage and training-serving skew. *(See Chapters 3, 22: §3.3, §22.1.)*
- **Population Stability Index (`PSI`)**
  Symmetric deduplicated-quantile Jeffreys divergence $\sum_{i=1}^M (p_i - q_i)\ln(p_i / q_i)$ grading univariate feature or score drift (`< 0.10` stable, `0.10–0.25` moderate audit, `> 0.25` severe page/rollback). *(See Chapter 22, §22.2.)*
- **Prefix / Radix Caching (`RadixAttention`)**
  Content-addressed LRU prefix tree sharing physical KV-cache blocks across multi-turn agent loops and concurrent requests carrying identical system instructions, tool directories, or retrieved documents. *(See Chapters 16, 17, 22: §16.3, §17.4, §22.3.)*

---

## Q – Z

- **Quantization (`FP8` / `SmoothQuant` / `GPTQ` / `NVFP4` / `GGUF`)**
  Compressing weights, activations, and KV caches into 8-bit floating-point or block-scaled 4-bit representations to multiply effective HBM bandwidth, KV concurrency, and low-precision Tensor-Core throughput. *(See Chapters 9, 13, 16: §9.3, §13.5, §16.4.)*
- **RAG (Hybrid `BM25` + Dense + `RRF`)**
  Non-parametric knowledge grounding combining exact lexical `BM25` and dense ANN retrieval via pre-filtered ACLs, Reciprocal Rank Fusion ($\sum_r \mathbb{I}[d \in \mathcal{R}_r](60 + \mathrm{rank}_r(d))^{-1}$), Cross-Encoder reranking, and sentence-streaming NLI verification. *(See Chapters 15, 22: §15.4, §15.5, §22.3.)*
- **`ReAct` (Reason + Act)**
  Closed-loop agent runtime alternating explicit reasoning steps, schema-validated tool executions, and grounded environment observations under bounded turn and loop circuit breakers. *(See Chapter 17, §17.3, §17.5.)*
- **`Reflow` (`2-Rectified Flow` Straightening)**
  Iterative flow-matching distillation procedure training on deterministic ODE-coupled pairs $(\mathbf{z}_0, \mathrm{ODE}_1(\mathbf{z}_0))$ whose Picard-Lindelöf-unique trajectories never cross, collapsing marginal curvature for $1\text{–}4$ step Euler generation. *(See Chapter 20, §20.2.)*
- **`Reflexion`**
  Episodic verbal self-improvement loop translating deterministic test or compiler diagnostics into concise natural-language failure lessons injected into subsequent retry attempts without weight updates. *(See Chapter 17, §17.3.)*
- **Residual Vector Quantization (`RVQ`) & Full-Duplex Speech**
  Hierarchical $N_q$-stage neural audio codec (`Mimi`) quantizing $12.5\text{–}25\text{ Hz}$ waveform residuals with Straight-Through Estimators to drive simultaneous dual-stream Temporal-Depth speech Transformers (`Moshi`) with `< 200 ms` zero-`VAD` turn-taking. *(See Chapter 21, §21.2, §21.5.)*
- **Reward Hacking**
  Goodhart's-law alignment pathology where RL policies exploit learned proxy reward-model flaws—length inflation, formatting tropes, or sycophancy—while true task accuracy or safety degrades. *(See Chapter 14, §14.3.)*
- **`RLVR` (Reinforcement Learning with Verifiable Rewards)**
  Post-training paradigm optimizing reasoning policies directly against deterministic programmatic graders (unit tests, formal proof checkers, exact math parsers) via `GRPO`/`DAPO` to induce self-correcting `<think>` trajectories. *(See Chapter 14, §14.3.)*
- **`RMSNorm` & `QK-Norm`**
  Mean-free root-mean-square feature normalization lowering HBM reduction overhead in Pre-Norm backbones; applying `RMSNorm` separately to queries and keys (`QK-Norm`) bounds attention logits in mixed-precision omni-modal and `MM-DiT` training. *(See Chapters 9, 12, 20, 21: §9.2, §12.4, §20.3, §21.1.)*
- **`RoPE` (Rotary Position Embedding) & `YaRN`**
  Complex-plane orthogonal rotation of queries and keys encoding relative token offsets $(m - n)$ (and axial `(t, h, w)` `3D-RoPE` spacetime displacements), extended to long contexts via `YaRN` wavelength ramp interpolation. *(See Chapters 12, 20, 21: §12.3, §20.4, §21.1.)*
- **`SHAP` (`TreeSHAP`)**
  Exact polynomial-time dynamic-programming computation of cooperative-game Shapley feature attributions across decision-tree ensembles satisfying local accuracy and monotonicity. *(See Chapter 5, §5.2.)*
- **Speculative Decoding (`EAGLE-3` / `MTP`)**
  Lossless decode acceleration drafting $\gamma$ candidate tokens with a lightweight head and verifying all $\gamma$ in one parallel target-model pass via exact modified rejection sampling. *(See Chapters 13, 16: §13.2, §16.3.)*
- **`SwiGLU`**
  Bilinear gated feed-forward unit $(\mathrm{Swish}(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u)\mathbf{W}_d$ using hidden expansion $\frac{8}{3}d$ to outperform standard `GELU` MLPs at matched parameter and FLOP budgets. *(See Chapters 8, 12: §8.2, §12.4.)*
- **`TabPFN-v2` (Tabular Prior-Data Fitted Network)**
  In-context tabular foundation Transformer pretrained across synthetic structural causal graphs to deliver single-forward-pass Bayesian tabular predictions rivaling tuned GBDTs on small-to-medium ($\le 10{,}000$-row) datasets. *(See Chapter 5, §5.4.)*
- **Test-Time Compute Scaling**
  Trading dynamic inference compute—extended `<think>` chains, active visual crop-zoom tool calls, Process Reward Model search, or verifier-filtered retries—for higher task accuracy at fixed parameter count. *(See Chapters 14, 17, 18, 21: §14.4, §17.3, §18.1, §21.1.)*
- **`TTFT` & `TPOT`**
  *Time To First Token* (compute-bound prompt prefill plus retrieval/rerank latency) and *Time Per Output Token* (HBM-bandwidth-bound inter-token decode latency). *(See Chapters 16, 22: §16.1, §22.2, §22.3.)*
- **Vision-Language-Action (`VLA`) Flow Policy ($\pi_0$)**
  Embodied robotics architecture coupling cached VLM Key-Value representations to a continuous Flow-Matching Action Expert emitting smooth $50\text{-Hz}$ multi-step motor trajectory chunks via receding-horizon blending. *(See Chapter 21, §21.3, §21.5.)*
- **`ZeRO` (Zero Redundancy Optimizer) & `FSDP`**
  Distributed data-parallel memory sharding partitioning the $16\Psi$-byte mixed-precision optimizer (`ZeRO-1`), gradient (`ZeRO-2`), and weight (`ZeRO-3` / `FSDP`) footprint across $N_d$ GPUs. *(See Chapter 13, §13.5.)*

---

## Subject Index by Domain, Chapter, and Section

This subject index groups the twenty-two chapters and technical appendices by engineering workflow, pointing directly to exact decimal section locators (`§X.Y`) so readers and architecture reviewers can jump straight to derivations, reference code listings, and production postmortems.

| Subject Domain & Key Engineering Topics | Primary Chapters, Sections & Appendices |
| :--- | :--- |
| **Agentic Architectures (`ACI`, Constrained Decoding, `ReAct`, `Reflexion`, `LATS`, Memory)** | Ch. 17 (§17.1–§17.5), Ch. 18 (§18.1–§18.2), Ch. 22 (§22.3) |
| **Agentic Protocols & Programmatic Composition (`MCP`, Lazy Hydration, `CodeAct`, `A2A`)** | Ch. 18 (§18.3–§18.4), Ch. 22 (§22.3); Appendix C |
| **Agent Evaluation & Security (`pass@k`, `pass^k`, LLM Judges, `IPI`, Lethal Trifecta, `CaMeL`)** | Ch. 18 (§18.1), Ch. 19 (§19.1–§19.4), Ch. 22 (§22.3); Appendix A |
| **Attention Variants (`MHA`, `MQA`, `GQA`, `MLA`, `RoPE`, `YaRN`, `3D-RoPE`, `MM-DiT`)** | Ch. 12 (§12.1–§12.3), Ch. 16 (§16.2), Ch. 20 (§20.3–§20.4), Ch. 21 (§21.1); Appendix A |
| **Autodiff, Numerical Precision & Compilation (`VJP`, `Log-Sum-Exp`, `BF16`/`FP8`, Triton)** | Ch. 1 (§1.5–§1.6), Ch. 8 (§8.1), Ch. 9 (§9.1–§9.4), Ch. 13 (§13.5); Appendix A |
| **Calibration, Conformal Prediction & Fairness (`ECE`, Isotonic, `Split`/`CQR`, Impossibility)** | Ch. 7 (§7.1–§7.2, §7.4), Ch. 22 (§22.2–§22.3); Appendix A |
| **Causal Inference, Experimentation & Multiple Testing (`do`-Calculus, `AIPW`, `CUPED`, `BH-FDR`)** | Ch. 2 (§2.4–§2.5), Ch. 3 (§3.1), Ch. 22 (§22.1–§22.2) |
| **Classical Linear, Kernel & Unsupervised Models (OLS/QR/SVD, `FISTA`, SVM, `GMM`, `PCA`, `ALS`)** | Ch. 1 (§1.2–§1.4), Ch. 4 (§4.1–§4.4), Ch. 6 (§6.1–§6.4); Appendix A |
| **Convolutions, State-Space Duality & Graph Equivariance (`ConvNeXt`, `Mamba-2`, `MPNN`, `EGNN`)** | Ch. 10 (§10.1–§10.2), Ch. 11 (§11.1–§11.4), Ch. 12 (§12.2); Appendix A |
| **Cost-Optimal Thresholds, Rare-Event `PR-AUC`, Selective Labels (`IPW`) & Baselines** | Ch. 3 (§3.1–§3.2), Ch. 7 (§7.1), Ch. 22 (§22.3) |
| **Data Leakage Firewalls, Missingness (`MCAR`/`MAR`/`MNAR`) & Point-in-Time `ASOF` Joins** | Ch. 3 (§3.3–§3.4), Ch. 7 (§7.3), Ch. 22 (§22.1) |
| **Diffusion, Flow Matching, `Reflow`, `DiT` (`adaLN-Zero`), `CFG` & 3D Causal Video `DiT`s** | Ch. 20 (§20.1–§20.5); Appendices A, C |
| **Distributed 5D Parallelism & Scaling Laws (`ZeRO`/`FSDP`, `TP`, `PP`, `CP`, `EP`, Chinchilla)** | Ch. 13 (§13.4–§13.5), Ch. 20 (§20.4); Appendices A, C |
| **End-to-End Production System Design (Fraud, `50M`-Item Ranking, Zero-Bleed RAG, Agent Sandboxes)** | Ch. 22 (§22.3) |
| **Feature Stores, Progressive Rollouts (Shadow, Canary, Blue-Green, Interleaving, Bandits)** | Ch. 2 (§2.4), Ch. 22 (§22.1) |
| **Hyperparameter Optimization (`TPE`, `ASHA`), Survival Analysis & Time-Series Foundation Models** | Ch. 7 (§7.3) |
| **Inference Physics & Quantization (Roofline, `PagedAttention`, `Radix`, `P/D`, `AWQ`, `NVFP4`)** | Ch. 13 (§13.5), Ch. 16 (§16.1–§16.5), Ch. 22 (§22.3); Appendix A |
| **MLOps, LLMOps, Statistical Drift (`PSI`, `KS`, Permutation `MMD`) & OpenTelemetry Governance** | Ch. 3 (§3.4), Ch. 22 (§22.2); Appendices A, C |
| **Mixture-of-Experts (`MoE`), Auxiliary-Loss-Free Routing & `EP` `All-to-All` Serving** | Ch. 12 (§12.4–§12.5), Ch. 13 (§13.5), Ch. 16 (§16.2); Appendix A |
| **Omni-Modal Vision (`NaViT`, `SigLIP`, `<think>` Crops), `RVQ` Full-Duplex Speech & GUI Agents** | Ch. 10 (§10.3), Ch. 21 (§21.1–§21.3, §21.5); Appendices A, C |
| **Optimization Dynamics (`AdamW`, `Muon` Newton-Schulz, $\mu\text{P}$ Transfer, `WSD` Schedules)** | Ch. 4 (§4.4), Ch. 8 (§8.2–§8.3), Ch. 13 (§13.3); Appendix A |
| **Post-Training Alignment (`LoRA`/`QLoRA`/`DoRA`, `DPO`, `GRPO`/`Dr. GRPO`/`DAPO`, `RLVR`, `PRM`s)** | Ch. 14 (§14.1–§14.5); Appendices A, C |
| **Retrieval-Augmented Generation (`MRL`, `HNSW`, `BM25` + `RRF`, `ColBERT`/`ColPali`, `GraphRAG`)** | Ch. 15 (§15.1–§15.5), Ch. 21 (§21.1), Ch. 22 (§22.3); Appendix A |
| **Robotics Policies (`VLA` $\pi_0$ Flow Chunks, Receding-Horizon Blending) & `JEPA`/`Genie` Worlds** | Ch. 21 (§21.3–§21.5); Appendices A, C |
| **Tokenization (`BBPE`, Multilingual Fertility), MinHash Deduplication & Multi-Token Prediction** | Ch. 13 (§13.1–§13.3), Ch. 16 (§16.3) |
| **Tree Ensembles, Second-Order GBDTs (`XGBoost`, `LightGBM`, `CatBoost`), `TreeSHAP` & `TabPFN-v2`** | Ch. 5 (§5.1–§5.4), Ch. 22 (§22.3); Appendices A, C |
