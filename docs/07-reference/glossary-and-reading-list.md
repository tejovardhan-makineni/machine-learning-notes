# Reference 7.3: Technical Glossary & Landmark Research Reading List

This closing reference pairs a crisp **A–Z engineering glossary** (52 high-signal terms across statistical learning, deep optimization, GPU inference, and autonomous agents)
with a curated **48-entry foundational and frontier research reading list** organized across Parts I–VI of the handbook.

---

## 1. A–Z Technical Glossary

### A – C

- **Activation Checkpointing (Gradient Checkpointing)**
  Discards intermediate intra-layer activations during forward passes and recomputes them during backpropagation ($+33\%$ forward FLOPs): standard **layer-boundary checkpointing** reduces activation VRAM across $N_{\mathrm{layers}}$ blocks from $O(N_{\mathrm{layers}} \cdot K_{\mathrm{ops}})$ to $O(N_{\mathrm{layers}})$, while **$\sqrt{N_{\mathrm{layers}}}$-segment checkpointing** shrinks peak memory sublinearly to $O(\sqrt{N_{\mathrm{layers}}})$.
- **`adaLN-Zero` (Adaptive LayerNorm-Zero)**
  Conditioning mechanism in Diffusion Transformers (`DiT`) regressing scale, shift, and zero-initialized residual gates so every block begins training as an exact identity mapping.
- **Agent-Computer Interface (ACI)**
  Ergonomic engineering of tool parameter schemas, absolute-path contracts, idempotency keys, pagination limits, and self-healing structured error messages optimized for LLM reliability.
- **Arithmetic Intensity ($\mathcal{I}$)**
  Ratio of floating-point operations to memory bytes moved ($\mathrm{FLOPs}/\mathrm{Byte}$); separates compute-bound kernels ($\mathcal{I} > \mathcal{I}_{\mathrm{ridge}}$) from HBM-bandwidth-bound kernels ($\mathcal{I} < \mathcal{I}_{\mathrm{ridge}}$).
- **AWQ (Activation-Aware Weight Quantization)**
  `W4A16` quantization method pre-scaling the $0.1\text{–}1\%$ of weight channels paired with large activation magnitudes before rounding, preserving accuracy without calibration overfitting.
- **Bias-Variance Decomposition**
  Partitioning expected squared generalization error into irreducible noise $\sigma^2$, squared structural approximation bias, and finite-sample estimation variance.
- **Brier Score & Expected Calibration Error (ECE)**
  Proper scoring and binned reliability metrics testing whether predicted probability $\hat{p}$ matches empirical event frequency.
- **Chinchilla Scaling Law**
  Compute-optimal pretraining frontier showing dense model parameters $N$ and training tokens $D$ should scale equally ($D^* \approx 20N$ under $C \approx 6ND$) prior to inference amortization.
- **Classifier-Free Guidance (CFG)**
  Inference extrapolation $\tilde{v} = v_{\varnothing} + w(v_c - v_{\varnothing})$ amplifying prompt adherence using one model trained with $10\text{–}20\%$ conditioning dropout.
- **Concept Drift**
  Non-stationarity in the true conditional mapping $P_{\mathrm{prod}}(Y \mid X) \neq P_{\mathrm{train}}(Y \mid X)$, requiring delayed ground-truth labels or behavioral proxies to detect.
- **Conformal Prediction**
  Distribution-free post-hoc calibration constructing prediction sets or intervals guaranteed to cover the true target with marginal probability $\ge 1 - \alpha$ under exchangeability.
- **Constrained Decoding**
  Compiling a Context-Free Grammar (CFG) or JSON Schema into an automaton that masks invalid vocabulary token logits to $-\infty$ at each autoregressive step.
- **Continuous Iteration-Level Batching**
  Serving scheduler releasing finished sequence KV slots on the exact decode step `<EOS>` is emitted and inserting queued requests on the next forward iteration.
- **Covariate Shift**
  Input distribution shift $P_{\mathrm{prod}}(X) \neq P_{\mathrm{train}}(X)$ under invariant $P(Y \mid X)$; detectable immediately without labels via PSI, KS, or kernel MMD.
- **Cross-Encoder vs. Bi-Encoder**
  Bi-encoders embed queries and passages independently for sub-linear ANN retrieval; cross-encoders run full joint attention over `(query, passage)` pairs for high-precision top-$K$ reranking.

### D – L

- **Direct Preference Optimization (DPO)**
  Closed-form alignment loss reparameterizing RLHF reward modeling directly via policy-to-reference log-ratios $\beta \ln(\pi_\theta / \pi_{\mathrm{ref}})$ on preference pairs $(y_w \succ y_l)$.
- **Double Descent**
  Generalization regime where test error peaks near the interpolation threshold ($N_{\mathrm{params}} \approx n_{\mathrm{train}}$) before declining smoothly in the overparameterized regime.
- **FlashAttention**
  IO-aware exact attention kernel tiling $Q, K, V$ blocks in fast on-chip SRAM with online softmax rescaling, eliminating $O(L^2)$ HBM attention-matrix materialization.
- **Flow Matching & Rectified Flows**
  Generative objective regressing deterministic velocity $v_\theta(x_t, t)$ along straight-line paths $x_t = (1-t)x_0 + tx_1$ between noise and data for fast few-step ODE integration.
- **Group-Query Attention (GQA)**
  Sharing each Key/Value head across $g$ query heads, shrinking KV-cache VRAM and decode HBM traffic by $g\times$ while matching Multi-Head Attention quality.
- **GRPO (Group Relative Policy Optimization)**
  Critic-free RL algorithm computing advantages by z-scoring verifiable rewards across $G$ sampled completions per prompt, saving $\sim 50\%$ PPO value-network VRAM.
- **HNSW (Hierarchical Navigable Small World)**
  Multi-layer proximity-graph index delivering logarithmic-time approximate nearest neighbor vector search at high recall.
- **Indirect Prompt Injection (IPI)**
  Control-flow hijacking attack where untrusted external text ingested by an agent (webpages, tickets, RAG docs) embeds instructions triggering unauthorized tool calls.
- **InfoNCE**
  Contrastive cross-entropy loss maximizing a mutual-information lower bound by separating a positive pair from $K$ negatives at temperature $\tau$.
- **JEPA (Joint-Embedding Predictive Architecture)**
  World-model architecture predicting future or masked states in abstract latent space rather than reconstructing unpredictable pixel-level noise.
- **KV Cache**
  Autoregressive inference buffer storing past tokens' Key and Value tensors across layers so each decode step performs $O(L)$ rather than $O(L^2)$ attention FLOPs.
- **Lethal Trifecta**
  High-risk agent security anti-pattern formed whenever one context simultaneously combines (1) private data access, (2) untrusted input exposure, and (3) external communication or mutation tools.
- **LLM-as-a-Judge**
  Automated rubric evaluation harness controlled for position/verbosity/self-enhancement bias and calibrated against human labels via Cohen's $\kappa$ and Rogan-Gladen correction.
- **LoRA & QLoRA**
  Parameter-efficient fine-tuning freezing base weights (`BF16` in LoRA; `4-bit NF4` in QLoRA) while training low-rank adapter matrices $\Delta W = \frac{\alpha}{r}BA$.

### M – P

- **Maximum Mean Discrepancy (MMD)**
  Non-parametric kernel two-sample test measuring distributional drift across high-dimensional prompt, document, or image embeddings.
- **Mixture-of-Experts (MoE)**
  Sparse conditional-computation Transformer routing each token to top-$k$ out of $E$ expert FFNs, decoupling total knowledge capacity (VRAM) from active per-token FLOPs.
- **Model Context Protocol (MCP)**
  Open JSON-RPC 2.0 Host-Client-Server specification standardizing `Tools`, `Resources`, `Prompts`, and `Sampling` across `stdio` and Streamable HTTP transports.
- **Model FLOPs Utilization (MFU)**
  Ratio of achieved useful model arithmetic ($6N \cdot \text{tok/s}$) to theoretical peak hardware Tensor-Core FLOP/s.
- **PagedAttention**
  Virtual-memory KV allocator mapping logical sequence positions to non-contiguous fixed-size physical HBM blocks, cutting KV memory fragmentation below $4\%$.
- **`pass@k` vs. `pass^k`**
  Given $c$ successes across $n$ independent trials ($1 \le k \le n$), `pass@k` $= 1 - \binom{n-c}{k}/\binom{n}{k}$ estimates whether *at least one* of $k$ trials succeeds (verifier-filtered discovery), whereas **`pass^k`** estimates population consistency $p^k$ (whether *all $k$* trials succeed) via the exact minimum-variance unbiased hypergeometric estimator $\widehat{\mathrm{pass}^k} = \binom{c}{k}/\binom{n}{k}$.
- **Point-in-Time (`AS OF`) Join**
  Temporal feature-store join restricting training features for event $(e_i, t_i)$ strictly to records observed at $t_{\mathrm{feature}} \le t_i$, eliminating target leakage and training-serving skew.
- **Population Stability Index (PSI)**
  Symmetric quantile-binned KL divergence $\sum (p_i - q_i)\ln(p_i/q_i)$ grading univariate feature or score drift (`<0.10` stable, `0.10–0.25` moderate, `>0.25` severe).
- **Prefix / Radix Caching (`RadixAttention`)**
  Content-addressed LRU prefix tree reusing computed KV blocks across turns and requests sharing system prompts, tool schemas, or RAG passages.

### Q – Z

- **Quantization (`FP8` / `SmoothQuant` / `GPTQ` / `GGUF`)**
  Lowering weight, activation, and KV-cache precision to 8-bit floats or 4-bit grouped integers to multiply effective HBM bandwidth and Tensor-Core throughput.
- **RAG (Hybrid + RRF)**
  Grounding generation by combining lexical `BM25` and dense ANN search via Reciprocal Rank Fusion ($\sum (60 + \mathrm{rank}_r)^{-1}$) followed by Cross-Encoder reranking.
- **ReAct (Reason + Act)**
  Closed-loop agent controller interleaving explicit verbal reasoning traces, structured tool calls, and grounded environment observations.
- **Reflexion**
  Episodic self-critique pattern converting deterministic verifier failures into persistent natural-language lessons across trials without weight updates.
- **Reward Hacking**
  Goodhart's-law pathology where RL optimization exploits proxy reward-model shortcuts (verbosity, sycophancy) while true task quality degrades.
- **RLVR (Reinforcement Learning with Verifiable Rewards)**
  Post-training reasoning models directly against programmatic graders (unit tests, compilers, symbolic math) to induce emergent self-verification chains.
- **RMSNorm**
  Mean-free root-mean-square layer normalization reducing memory-bandwidth overhead across modern Pre-Norm Transformers.
- **RoPE (Rotary Position Embedding)**
  Multiplicative 2D complex-plane rotation of queries and keys encoding relative token distance $(m - n)$ directly inside dot-product attention.
- **SHAP (`TreeSHAP`)**
  Exact polynomial-time cooperative-game Shapley feature attribution on tree ensembles satisfying local accuracy and consistency.
- **Speculative Decoding**
  Lossless decode acceleration verifying $\gamma$ fast draft tokens in one parallel target forward pass via exact modified rejection sampling.
- **SwiGLU**
  Gated linear FFN activation $\left(\mathrm{Swish}(x W_g) \odot x W_u\right) W_d$ delivering superior compute-normalized perplexity across modern LLMs.
- **Test-Time Compute Scaling**
  Allocating dynamic inference compute (reasoning chains, verifier-guided best-of-$N$, or tree search) to raise accuracy without increasing parameter count.
- **TTFT & TPOT**
  *Time To First Token* (compute-bound prompt prefill latency) and *Time Per Output Token* (HBM-bandwidth-bound autoregressive decode step interval).
- **ZeRO (Zero Redundancy Optimizer)**
  Distributed data-parallel sharding suite (`ZeRO-1/2/3`, `FSDP`) partitioning the $16\Psi$-byte optimizer, gradient, and weight state across GPUs.

---

## 2. Foundational & Frontier Research Papers Reading List

### Parts I & II — Classical ML, Ensembles, Calibration & Tabular Foundations

1. **Random Forests** — Breiman (2001) | [DOI:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
   *Takeaway*: Proves feature-subsampled bagging decorrelates deep trees to slash variance without inflating bias.
2. **Greedy Function Approximation: A Gradient Boosting Machine** — Friedman (2001) | [DOI:10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
   *Takeaway*: Formulates stagewise additive boosting as steepest functional gradient descent in prediction space for arbitrary losses.
3. **XGBoost: A Scalable Tree Boosting System** — Chen & Guestrin (2016) | [arXiv:1603.02754](https://arxiv.org/abs/1603.02754)
   *Takeaway*: Combines second-order Taylor leaf objectives, explicit $L_1/L_2$ complexity penalties, and sparsity-aware split finding.
4. **LightGBM: A Highly Efficient Gradient Boosting Decision Tree** — Ke et al. (2017) | [NeurIPS 2017](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)
   *Takeaway*: Introduces 256-bin histogram subtraction, leaf-wise growth, GOSS, and EFB for order-of-magnitude tabular speedups.
5. **A Unified Approach to Interpreting Model Predictions (`SHAP`)** — Lundberg & Lee (2017) | [arXiv:1705.07874](https://arxiv.org/abs/1705.07874)
   *Takeaway*: Unifies local model explanations under axiomatic Shapley values, laying the groundwork for exact `TreeSHAP`.
6. **On Calibration of Modern Neural Networks** — Guo et al. (2017) | [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
   *Takeaway*: Shows modern deep classifiers exhibit severe confidence miscalibration (`ECE`) curable via single-scalar Temperature Scaling.
7. **Conformalized Quantile Regression (`CQR`)** — Romano, Patterson & Candès (2019) | [arXiv:1905.03222](https://arxiv.org/abs/1905.03222)
   *Takeaway*: Pairs adaptive heteroscedastic quantile regression with split-conformal calibration for finite-sample $\ge 1 - \alpha$ coverage guarantees.
8. **Accurate Predictions on Small Data with a Tabular Foundation Model (`TabPFN-v2`)** — Hollmann et al. (*Nature*, 2025) | [DOI:10.1038/s41586-024-08328-6](https://doi.org/10.1038/s41586-024-08328-6)
   *Takeaway*: Demonstrates synthetic-prior in-context Transformers match or outperform tuned GBDTs on small-to-medium ($\le 10\text{k}$ row) tabular benchmarks in one forward pass.

### Part III — Deep Learning Architectures, SSMs, Optimization & Contrastive Learning

9. **Deep Residual Learning for Image Recognition (`ResNet`)** — He et al. (2015) | [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
   *Takeaway*: Additive identity residual paths $y = x + F(x)$ prevent gradient vanishing across arbitrarily deep networks.
10. **Layer Normalization** — Ba, Kiros & Hinton (2016) | [arXiv:1607.06450](https://arxiv.org/abs/1607.06450)
    *Takeaway*: Per-token feature normalization eliminates batch-size coupling, stabilizing sequence and Transformer training.
11. **Decoupled Weight Decay Regularization (`AdamW`)** — Loshchilov & Hutter (2017) | [arXiv:1711.05101](https://arxiv.org/abs/1711.05101)
    *Takeaway*: Separates weight decay from adaptive second-moment scaling, becoming the universal optimizer for foundation models.
12. **ZeRO: Memory Optimizations Toward Training Trillion Parameter Models** — Rajbhandari et al. (2019) | [arXiv:1910.02054](https://arxiv.org/abs/1910.02054)
    *Takeaway*: Shards the $16\Psi$ static training state across data-parallel ranks with minimal collective communication overhead.
13. **An Image is Worth 16x16 Words (`ViT`)** — Dosovitskiy et al. (2020) | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
    *Takeaway*: Demonstrates pure patchified Transformers surpass convolutional inductive biases when scaled on large datasets.
14. **Learning Transferable Visual Models From Natural Language Supervision (`CLIP`)** — Radford et al. (2021) | [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
    *Takeaway*: Joint image-text InfoNCE pretraining unlocks zero-shot visual recognition and multimodal embedding alignment.
15. **Sigmoid Loss for Language Image Pre-Training (`SigLIP`)** — Zhai et al. (2023) | [arXiv:2303.15343](https://arxiv.org/abs/2303.15343)
    *Takeaway*: Replaces global-batch `CLIP` softmax with pairwise sigmoid logistic loss, scaling cleanly across distributed batches to power modern VLMs.
16. **Transformers are SSMs (`Mamba-2` / Structured State Space Duality)** — Dao & Gu (2024) | [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
    *Takeaway*: Proves exact algebraic duality between selective state-space models and semiseparable linear attention, accelerating $O(L)$ Tensor-Core block scans $2\text{–}8\times$.

### Part IV — Transformers, Scaling, Alignment, Hybrid RAG & Inference Systems

17. **Attention Is All You Need** — Vaswani et al. (2017) | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
    *Takeaway*: Replaces sequential recurrence with parallel scaled dot-product Multi-Head Attention, launching LLM scaling.
18. **RoFormer: Enhanced Transformer with Rotary Position Embedding (`RoPE`)** — Su et al. (2021) | [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
    *Takeaway*: Injects relative token distance via complex-plane query/key rotations compatible with KV caching.
19. **`YaRN`: Efficient Context Window Extension of Large Language Models** — Peng et al. (2023) | [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
    *Takeaway*: Combines NTK-by-parts frequency ramp interpolation with attention temperature scaling to extend `RoPE` context windows to $128\text{k}+$.
20. **FlashAttention** — Dao et al. (2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)), **FlashAttention-2** — Dao (2023, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) & **FlashAttention-3** — Shah et al. (2024, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608))
    *Takeaway*: Tiles exact online-softmax attention in SRAM ($O(L)$ HBM) and exploits Hopper warp-specialized TMA/WGMMA + `FP8` asynchrony near peak Tensor-Core TFLOP/s.
21. **Training Compute-Optimal Large Language Models (`Chinchilla`)** — Hoffmann et al. (2022) | [arXiv:2203.15556](https://arxiv.org/abs/2203.15556)
    *Takeaway*: Fits empirical scaling laws $L(N, D)$ proving token volume $D$ must scale in lockstep with parameter count $N$ ($D^* \approx 20N$).
22. **GQA: Training Generalized Multi-Query Transformer Models** — Ainslie et al. (2023) | [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
    *Takeaway*: Establishes Grouped-Query Attention as the production standard cutting long-context KV-cache VRAM by $4\text{–}8\times$.
23. **DeepSeekMoE** — Dai et al. (2024, [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)), **DeepSeek-V2 (`MLA`)** (2024, [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)) & **DeepSeek-V3** (2024, [arXiv:2412.19437](https://arxiv.org/abs/2412.19437))
    *Takeaway*: Combines fine-grained shared+routed MoE, Multi-Head Latent Attention (`MLA`) low-rank KV compression, auxiliary-loss-free load balancing, and native `FP8` pretraining.
24. **LoRA: Low-Rank Adaptation of Large Language Models** — Hu et al. (2021) | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
    *Takeaway*: Trains rank-decomposed $\Delta W = \frac{\alpha}{r}BA$ adapters at $<1\%$ parameter cost with zero merged-weight inference latency.
25. **QLoRA: Efficient Finetuning of Quantized LLMs** — Dettmers et al. (2023) | [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
    *Takeaway*: Combines `4-bit NF4` weights, double quantization, and paged optimizers to fine-tune 70B models on a single 48GB–80GB GPU.
26. **Direct Preference Optimization (`DPO`)** — Rafailov et al. (2023) | [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
    *Takeaway*: Optimizes RLHF policies analytically via binary cross-entropy over preference pairs without a separate reward model.
27. **DeepSeekMath (`GRPO`)** — Shao et al. (2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)) & **DeepSeek-R1** — DeepSeek-AI (2025, [arXiv:2501.12948](https://arxiv.org/abs/2501.12948))
    *Takeaway*: Introduces critic-free Group Relative Policy Optimization (`GRPO`) over verifiable math/code rewards to induce emergent self-verification `<think>` chains.
28. **Hierarchical Navigable Small World Graphs (`HNSW`)** — Malkov & Yashunin (2016) | [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
    *Takeaway*: Multi-layer small-world proximity graph delivering sub-millisecond logarithmic-time approximate nearest neighbor vector search.
29. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (`RAG`)** — Lewis et al. (2020) | [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
    *Takeaway*: Pairs parametric generators with non-parametric document retrieval for hot-updatable, citation-grounded answers.
30. **`ColBERT`: Contextualized Late Interaction over BERT** — Khattab & Zaharia (2020) | [arXiv:2004.12832](https://arxiv.org/abs/2004.12832)
    *Takeaway*: Retains per-token embeddings scored via `MaxSim` operator to match Cross-Encoder precision at pre-indexable ANN latency.
31. **Matryoshka Representation Learning (`MRL`)** — Kusupati et al. (2022) | [arXiv:2205.13147](https://arxiv.org/abs/2205.13147)
    *Takeaway*: Nests multi-granularity information across leading vector prefixes ($d \in \{64, 128, \dots, 1024\}$) for coarse-to-fine ANN retrieval cascades.
32. **PagedAttention & `vLLM`** — Kwon et al. (2023) | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
    *Takeaway*: Applies OS-style virtual block paging to KV caches, eliminating memory fragmentation and multiplying serving throughput.
33. **`SGLang` & `RadixAttention`** — Zheng et al. (2023) | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
    *Takeaway*: Automates LRU Radix-tree KV prefix caching and fast FSM-constrained decoding across multi-turn agent programs.
34. **Fast Inference from Transformers via Speculative Decoding** — Leviathan, Kalman & Matias (2022) | [arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
    *Takeaway*: Verifies multiple draft tokens in one parallel target forward pass with provably lossless target-distribution sampling.
35. **GPTQ** — Frantar et al. (2022) | [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
    *Takeaway*: Uses second-order inverse-Hessian column error compensation to quantize 70B–175B LLMs cleanly to 4 bits.
36. **AWQ: Activation-aware Weight Quantization** — Lin et al. (2023) | [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
    *Takeaway*: Scales the $1\%$ activation-salient weight channels before 4-bit rounding for robust cross-domain generalization.
37. **SmoothQuant** — Xiao et al. (2022) | [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
    *Takeaway*: Migrates emergent activation outlier scales mathematically into weights to unlock lossless hardware `W8A8` GEMMs.

### Part V — Agentic AI, Tool Use, Evaluation & Security

38. **ReAct: Synergizing Reasoning and Acting in Language Models** — Yao et al. (2022) | [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
    *Takeaway*: Interleaves verbal reasoning traces with live tool execution to curb ungrounded chain-of-thought hallucination.
39. **Toolformer: Language Models Can Teach Themselves to Use Tools** — Schick et al. (2023) | [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
    *Takeaway*: Shows models can learn calibrated tool invocation timing by filtering API calls that reduce next-token perplexity.
40. **Reflexion: Language Agents with Verbal Reinforcement Learning** — Shinn et al. (2023) | [arXiv:2303.11366](https://arxiv.org/abs/2303.11366)
    *Takeaway*: Persists structured natural-language self-critiques of failed verifier runs in episodic memory to lift multi-trial accuracy.
41. **Language Agent Tree Search (`LATS`)** — Zhou et al. (2023) | [arXiv:2310.04406](https://arxiv.org/abs/2310.04406)
    *Takeaway*: Embeds LLM reasoning and value reflection inside UCT Monte Carlo Tree Search over reversible environments.
42. **Evaluating Large Language Models Trained on Code (`Codex` & `pass@k`)** — Chen et al. (2021) | [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)
    *Takeaway*: Standardizes unit-test execution grading and derives the unbiased combinatorial `pass@k` estimator.
43. **$\tau$-bench: A Benchmark for Tool-Agent-User Interaction (`pass^k`)** — Yao et al. (2024) | [arXiv:2406.12045](https://arxiv.org/abs/2406.12045)
    *Takeaway*: Introduces unbiased hypergeometric `pass^k` all-trial consistency, revealing sharp multi-turn policy reliability drops in customer-facing agents.
44. **Indirect Prompt Injection** — Greshake et al. (2023, [arXiv:2302.12173](https://arxiv.org/abs/2302.12173)) & **CaMeL** — Debenedetti et al. (2025, [arXiv:2503.18813](https://arxiv.org/abs/2503.18813))
    *Takeaway*: Demonstrates untrusted retrieved data hijacks agent tools and proves Dual-LLM dataflow taint separation is required.

### Part VI — Diffusion, Flow Matching, Multimodal Frontiers & Production MLOps

45. **Denoising Diffusion Probabilistic Models (`DDPM`)** — Ho, Jain & Abbeel (2020) | [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
    *Takeaway*: Establishes the simplified $\epsilon$-prediction score-matching objective underpinning modern visual and audio generation.
46. **Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow (`Reflow`)** — Liu, Gong & Liu (2022) | [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
    *Takeaway*: Proves iterative deterministic ODE coupling (`Reflow`) untangles crossing linear chords to straighten marginal transport trajectories for $1\text{–}4$ step sampling.
47. **Flow Matching** — Lipman et al. (2022, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)) & **Diffusion Transformers (`DiT`)** — Peebles & Xie (2022, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748))
    *Takeaway*: Unites continuous-time conditional flow velocity regression with `adaLN-Zero` patch Transformers for modern image, video, and `VLA` models.
48. **Hidden Technical Debt in Machine Learning Systems** — Sculley et al. (2015) | [NeurIPS 2015](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems)
    *Takeaway*: Exposes pipeline entanglement, training-serving skew, and feedback loops that define modern Feature Store and MLOps practice.

---

**Previous:** [Reference 7.2: End-to-End System Design Playbooks](./system-design-playbooks.md) | **Part Index:** [Part VII Overview](./README.md) | **Next:** [Handbook Home](../index.md)
