# Reference 7.1: Math, Loss Functions & Systems Complexity Cheatsheet

This consolidated single-page engineering reference compiles the canonical objective functions, exact analytical gradients, calibration and divergence identities, asymptotic algorithm complexities, and hardware VRAM / FLOPs / memory-bandwidth sizing equations used across classical ML, deep learning, and frontier LLM systems.

---

## 1. Core Loss Functions & Exact Analytical Gradients

### Regression, Classification & Probability Calibration ([§1.1](../01-foundations/01-linear-algebra-and-calculus.md), [§1.2](../01-foundations/02-probability-information-theory-and-statistics.md), [§2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md), [§2.4](../02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md))

- **Mean Squared Error (MSE — Gaussian Maximum Likelihood, [§2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md))**:
  Penalizes large residuals quadratically; optimal estimator converges to the conditional expectation $\mathbb{E}[Y \mid X]$.

$$
\mathcal{L}_{\mathrm{MSE}}(y, \hat{y}) = \frac{1}{2}(\hat{y} - y)^2, \qquad \frac{\partial \mathcal{L}_{\mathrm{MSE}}}{\partial \hat{y}} = \hat{y} - y
$$

- **Huber Loss (Outlier-Robust Regression, Threshold $\delta > 0$, Residual $r = \hat{y} - y$, [§2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md))**:
  Transitions smoothly from $L_2$ near zero to linear $L_1$ penalty in the tails, bounding per-sample gradient magnitude to $\delta$.

$$
\mathcal{L}_{\delta}(r) = \begin{cases} \frac{1}{2}r^2 & \text{if } |r| \le \delta \\ \delta\left(|r| - \frac{1}{2}\delta\right) & \text{if } |r| > \delta \end{cases}, \qquad \frac{\partial \mathcal{L}_{\delta}}{\partial \hat{y}} = \mathrm{clip}(r,\, -\delta,\, +\delta)
$$

- **Numerically Stable Binary Cross-Entropy (Logit $z \in \mathbb{R}$, Target $y \in \{0, 1\}$, $\sigma(z) = (1 + e^{-z})^{-1}$, [§1.2](../01-foundations/02-probability-information-theory-and-statistics.md))**:
  Computing directly on pre-sigmoid logits avoids `exp` overflow when $|z| \gg 80$ in `FP16`/`BF16`.

$$
\mathcal{L}_{\mathrm{BCE}}(y, z) = \max(z, 0) - y z + \ln\!\left(1 + e^{-|z|}\right), \qquad \frac{\partial \mathcal{L}_{\mathrm{BCE}}}{\partial z} = \sigma(z) - y
$$

- **Multiclass Softmax Cross-Entropy (Logits $\mathbf{z} \in \mathbb{R}^C$, Target $\mathbf{y}$, $p_c = e^{z_c} / \sum_{j=1}^C e^{z_j}$, [§1.1](../01-foundations/01-linear-algebra-and-calculus.md), [§1.2](../01-foundations/02-probability-information-theory-and-statistics.md))**:
  Uses the `LogSumExp` max-shift trick ($z_{\max} = \max_j z_j$) for floating-point stability; logit gradient reduces cleanly to prediction residual $\mathbf{p} - \mathbf{y}$.

$$
\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathbf{z}) = \ln \sum_{j=1}^{C} e^{z_j - z_{\max}} + z_{\max} - \sum_{c=1}^{C} y_c z_c, \qquad \nabla_{\mathbf{z}} \mathcal{L}_{\mathrm{CE}} = \mathbf{p} - \mathbf{y}
$$

- **Brier Score & Expected Calibration Error (ECE across $M$ Confidence Bins, [§2.4](../02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md))**:
  Proper scoring and reliability-diagram metrics verifying whether predicted probability $\hat{p}$ matches true empirical frequency.

$$
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \mathrm{ECE} = \sum_{m=1}^{M} \frac{|I_m|}{N}\,\Big|\mathrm{acc}(I_m) - \mathrm{conf}(I_m)\Big|
$$

### Contrastive, Generative & Information-Theoretic Objectives ([§1.2](../01-foundations/02-probability-information-theory-and-statistics.md), [§3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md), [§4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md), [§6.1](../06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md), [§6.2](../06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md))

- **Forward vs. Reverse Kullback-Leibler Divergence Asymmetry ([§1.2](../01-foundations/02-probability-information-theory-and-statistics.md))**:
  - *Forward KL* $D_{\mathrm{KL}}(P \,\|\, Q_\theta) = \mathbb{E}_{x \sim P}[\ln(P(x)/Q_\theta(x))]$ is **mean-seeking / mass-covering**
    (penalizes $Q_\theta(x) \to 0$ wherever $P(x) > 0$; equivalent to standard MLE / SFT next-token cross-entropy).
  - *Reverse KL* $D_{\mathrm{KL}}(Q_\theta \,\|\, P) = \mathbb{E}_{x \sim Q_\theta}[\ln(Q_\theta(x)/P(x))]$ is **mode-seeking / zero-forcing**
    (concentrates $Q_\theta$ onto high-density modes of $P$; governs RLHF / GRPO KL-regularized policy updates).

- **InfoNCE Contrastive Loss** (CLIP & Bi-Encoder Dense Retrieval; Query $q$, Positive $k^+$, $K$ Negatives $\{k_j^-\}$, Temperature $\tau$; [§3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md), [§4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md); cf. pairwise sigmoid `SigLIP` in [§6.2](../06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md)):
  Maximizes a lower bound on mutual information $I(q; k^+)$ bounded by $\ln(K + 1)$.

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\ln \frac{\exp\!\left(\mathrm{sim}(q, k^+) / \tau\right)}{\exp\!\left(\mathrm{sim}(q, k^+) / \tau\right) + \sum_{j=1}^{K} \exp\!\left(\mathrm{sim}(q, k_j^-) / \tau\right)}
$$

- **Variational Autoencoder Negative ELBO ([§3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md))**:
  Balances reconstruction likelihood against posterior-to-prior KL regularization via the reparameterization trick $\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$.

$$
\mathcal{L}_{\mathrm{ELBO}}(\mathbf{x}; \theta, \phi) = -\mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\ln p_\theta(\mathbf{x} \mid \mathbf{z})\right] + D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)
$$

- **Rectified Flow / Conditional Flow Matching Velocity Objective** ($\mathbf{x}_t = (1-t)\mathbf{x}_0 + t \mathbf{x}_1$, $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, $\mathbf{x}_1 \sim p_{\mathrm{data}}$; [§6.1](../06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md)):
  Regresses conditional velocity $\mathbf{x}_1 - \mathbf{x}_0$ (converging to marginal $\mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t]$, straightened for $1\text{–}4$ step Euler ODE sampling via OT coupling or `Reflow`).

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\, (\mathbf{x}_0, \mathbf{x}_1)}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\|_2^2\right]
$$

### Post-Training Preference & Reinforcement Alignment Objectives ([§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md))

- **Bradley-Terry Pairwise Reward Model Loss** (Prompt $x$, Preferred Completion $y_w \succ y_l$, [§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)):

$$
\mathcal{L}_{\mathrm{BT}}(\psi) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(r_\psi(x, y_w) - r_\psi(x, y_l)\right)\right]
$$

- **Direct Preference Optimization (DPO)** (Implicit Reward $\hat{r}_\theta(x, y) = \beta \ln \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$, [§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)):
  Eliminates separate reward modeling and PPO critic networks via closed-form Gibbs policy reparameterization.

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

- **Group Relative Policy Optimization (GRPO — Critic-Free RLVR, [§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md))**:
  Samples $G$ completions $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$, scores verifiable rewards $\{R_1, \dots, R_G\}$,
  and normalizes group advantage $\hat{A}_{i,t} = \frac{R_i - \mathrm{mean}(\mathbf{R})}{\mathrm{std}(\mathbf{R}) + \epsilon_{\mathrm{std}}}$ (with variance stabilizer $\epsilon_{\mathrm{std}} = 10^{-6}$, strictly distinct from PPO ratio clip bound $\varepsilon_{\mathrm{clip}} \approx 0.2$) over per-token ratios $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t} \mid q, o_{i,<t})}$:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q,\, \{o_i\}_{i=1}^{G}}\!\left[\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left(\min\!\left(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}\!\left(\rho_{i,t}(\theta),\, 1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}\right)\hat{A}_{i,t}\right) - \beta D_{\mathrm{KL}, i, t}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})\right)\right]
$$

  *Length-Bias Stabilization (`DAPO` / `Dr. GRPO`)*: Replacing per-response $\frac{1}{G|o_i|}$ weighting with **global batch-token normalization** $\frac{1}{\sum_{i=1}^G |o_i|}$ (and asymmetric upper clipping $\varepsilon_{\mathrm{high}} = 0.28$) prevents length inflation on negative-advantage rollouts.

---

## 2. Classical & Deep Learning Time / Space Complexity Master Table

Notation: $n$ = samples, $d$ = feature/hidden dim, $k$ = neighbors/clusters, $M$ = ensemble trees, $B_{\mathrm{bins}}$ = histogram bins ($256$), $D$ = tree depth, $L$ = sequence length, $B$ = batch size, $N_{\mathrm{layers}}$ = network depth, $E$ = HNSW graph degree.

| Algorithm / Layer | Training / Prefill Time | Online Inference (1 Item / Step) | Memory / Space Complexity | Dominant Systems Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **OLS / Ridge (Exact Cholesky, [§2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md))** | $O(n d^2 + d^3)$ | $O(d)$ | $O(d^2)$ | Gram matrix inversion when $d > 10^4$ |
| **Linear / Logistic (Mini-Batch SGD, [§2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md))** | $O(E_{\mathrm{ep}} \cdot n d)$ | $O(d)$ | $O(d)$ | Host-to-CPU/GPU feature streaming I/O |
| **$k$-NN (Exact Brute-Force, [§2.3](../02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md))** | $O(1)$ (lazy store) | $O(n d)$ | $O(n d)$ | Linear scan latency past $n = 10^5$ |
| **HNSW ANN ([§4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md))** | $O(n \cdot E \log n \cdot d)$ | $O(E \log n \cdot d)$ | $O(n (d + E))$ | Random-access DRAM pointer chasing |
| **$k$-Means (Lloyd's, $I$ Iters, [§2.3](../02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md))** | $O(I \cdot n k d)$ | $O(k d)$ | $O((n + k) d)$ | Initialization sensitivity (`k-means++`) |
| **PCA (Full SVD vs. Randomized-$r$, [§2.3](../02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md))** | $O(\min(n d^2, n^2 d))$ vs. $O(n d r)$ | $O(d r)$ | $O(d r)$ | Dense singular-vector workspace |
| **CART Decision Tree (Exact Sort, [§2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md))** | $O(n d \log n)$ | $O(D)$ | $O(2^D)$ nodes | High variance without ensemble averaging |
| **Random Forest ($M$ Bagged Trees, [§2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md))** | $O(M \cdot n \sqrt{d} \log n)$ | $O(M \cdot D)$ | $O(M \cdot 2^D)$ | Embarrassingly parallel across CPU threads |
| **Histogram GBDT (`XGBoost`/`LightGBM`, [§2.2](../02-classical-ml/02-trees-ensembles-and-gradient-boosting.md))** | $O(M \cdot (D n d + B_{\mathrm{bins}} d \cdot 2^D))$ | $O(M \cdot D)$ (`< 2 ms` C++) | $O(n d + M \cdot 2^D)$ | Sequential stagewise residual dependency |
| **Kernel SVM (RBF / Poly, [§2.3](../02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md))** | $O(n^2 d \text{ to } n^3)$ | $O(n_{\mathrm{SV}} d)$ | $O(n^2)$ Gram matrix | Quadratic memory forbids $n > 10^5$ |
| **Dense Linear / FFN ($d \to d$, [§3.1](../03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md))** | $O(B L d^2)$ | $O(B d^2)$ | $O(d^2 + B L d)$ | Compute-bound at large $BL$; HBM-bound at $B=1$ |
| **Naive Scaled Attention ([§4.1](../04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md))** | $O(B L^2 d + B L d^2)$ | $O(B L d)$ (with KV cache) | $O(B n_h L^2)$ HBM! | Quadratic $L^2$ HBM reads/writes OOM early |
| **FlashAttention (SRAM-Tiled, [§4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md))** | $O(B L^2 d)$ FLOPs | $O(B L d)$ (`FlashDecoding`) | **$O(B L d)$** linear HBM! | Tensor-Core compute; zero $L^2$ HBM matrix |
| **Linear SSM / Mamba-2 Scan ([§3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md))** | $O(B L d \cdot d_{\mathrm{state}})$ | $O(B d \cdot d_{\mathrm{state}})$ ($O(1)$ in $L$) | $O(B d \cdot d_{\mathrm{state}})$ fixed | Fixed state capacity limits exact verbatim copy |

---

## 3. LLM Memory, FLOPs & Bandwidth Equations ([§4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md), [§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md), [§4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md))

### Mixed-Precision Training VRAM Breakdown ($\Psi$ Trainable Parameters)

Mixed-precision (`BF16`/`FP16` weights & grads + `FP32` AdamW master weights, momentum $m$, variance $v$) consumes **$16\Psi$ static bytes** prior to activations ($18\Psi$ if accumulating gradients in `FP32`):

$$
\mathrm{VRAM}_{\mathrm{static}} = \underbrace{2\Psi}_{\text{BF16 Weights}} + \underbrace{2\Psi}_{\text{BF16 Grads}} + \underbrace{(4\Psi + 4\Psi + 4\Psi)}_{\text{FP32 Master} + m + v} = \mathbf{16\Psi\text{ Bytes}}
$$

- **ZeRO / FSDP Sharding Across $N_d$ Data-Parallel GPUs ([§4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md))**:
  - **ZeRO-1** (Optimizer states sharded): $\left(4 + \frac{12}{N_d}\right)\Psi$ bytes/GPU.
  - **ZeRO-2** (Optimizer + Gradients sharded): $\left(2 + \frac{14}{N_d}\right)\Psi$ bytes/GPU.
  - **ZeRO-3 / Full FSDP** (Weights + Gradients + Optimizer sharded): $\frac{16\Psi}{N_d}$ bytes/GPU (+ `AllGather` collectives).
- **Activation Memory** ($N_{\mathrm{layers}}$ blocks, sequence $L$, micro-batch $B$, hidden $d$, tensor-parallel degree $t$, with FlashAttention):
  $\approx B L d N_{\mathrm{layers}}(10 + \frac{24}{t})$ bytes uncheckpointed,
  dropping to **$\approx 2 B L d N_{\mathrm{layers}}$ bytes** under **Full Layer-Boundary Activation Checkpointing** ($+33\%$ forward recompute FLOPs).
- **LoRA & QLoRA VRAM ([§4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md))**:
  With frozen backbone $\Psi_{\mathrm{base}}$ and rank-$r$ adapters $\Psi_{\mathrm{LoRA}} \approx 0.003\,\Psi_{\mathrm{base}}$ (`~207M` params at rank $r=16$ across all linear projections of $70\text{B}$; `0.56 B/param` for `4-bit NF4` + double-quantized scales):

$$
\mathrm{VRAM}_{\mathrm{LoRA}} \approx 2\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act}}, \qquad \mathrm{VRAM}_{\mathrm{QLoRA}} \approx 0.56\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act,ckpt}}
$$

### Pretraining FLOPs, KV-Cache & Decode Bandwidth Ceilings ([§4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md), [§4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md))

- **Pretraining Compute**:
  $C \approx \mathbf{6 N_{\mathrm{active}} D}\text{ FLOPs}$ ($8 N_{\mathrm{active}} D$ with full activation checkpointing);
  Chinchilla compute-optimal ratio sets $D^* \approx 20 N$ (while inference-amortized models over-train to $100\text{–}1500 N$).
- **Model FLOPs Utilization (`MFU`)**:
  $\mathrm{MFU} = \frac{6 N_{\mathrm{active}} \cdot (\text{achieved tok/s/GPU})}{P_{\mathrm{peak\_FLOP/s}}}$.
- **Inference KV-Cache Footprint**:
  $\mathrm{Bytes}_{\mathrm{KV}} = 2 \cdot N_{\mathrm{layers}} \cdot n_{\mathrm{kv\_heads}} \cdot d_{\mathrm{head}} \cdot L \cdot B \cdot \mathrm{bytes\_per\_elem}$.
- **Theoretical Max Single-Stream Decode Speed ($B = 1$, HBM-Bandwidth-Bound Across `TP` Serving GPUs)**:

$$
\mathrm{Max\ Tokens/sec}\ (B = 1) \;\approx\; \frac{N_{\mathrm{TP}} \cdot \mathrm{BW}_{\mathrm{HBM}\text{/GPU}}}{\mathrm{Active\ Model\ Weight\ Bytes} + \mathrm{KV\text{-}Cache\ Bytes}}
$$

| Reference Model | Total / Active Params | Static Full-Train (`16B/p`) | QLoRA Static (`~0.3%` Rank) | `FP8` Serving Weights | Idealized $B=1$ `tok/s` (`FP8`, Short Context) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B Dense** | $8.0\text{B} / 8.0\text{B}$ | $128\text{ GB}$ | $\sim 4.9\text{ GB}$ ($1\times 16\text{ GB}$ GPU) | $8.0\text{ GB}$ | $\sim 418\text{ tok/s}$ on $1\times$ H100 (`TP=1`, $3.35\text{ TB/s}$) |
| **Llama-3-70B GQA** | $70.6\text{B} / 70.6\text{B}$ | $1{,}130\text{ GB}$ | $\sim 42.9\text{ GB}$ ($1\times 48\text{ GB}$ w/ paged opt) | $70.6\text{ GB}$ | $\sim 95\text{ tok/s}$ on $2\times$ H100 (`TP=2`, $6.70\text{ TB/s}$) |
| **DeepSeek-V3 MoE** | $671\text{B} / 37\text{B}$ | $10{,}736\text{ GB}$ | Distributed MoE PEFT | $671\text{ GB}$ ($8\times$ H200) | $\sim 1{,}038\text{ tok/s}$ `TP=8` HBM ceiling ($60\text{–}120$ real `EP=8`)* |

*\*Note on Sparse MoE Decode*: $\sim 1{,}038\text{ tok/s}$ ($8 \times 4.8\text{ TB/s} / 37\text{ GB}$) assumes idealized uniform `TP=8` active-weight sharding with zero communication overhead. Production `EP=8` deployments place distinct routed experts on single GPUs, where per-layer `All-to-All` dispatch/combine latency and expert-routing load collisions bound practical $B = 1$ decode to $\sim 60\text{–}120\text{ tok/s}$.

---

## 4. Quick-Reference Sizing Calculator (Python 3.12)

```python
from __future__ import annotations


def size_llm_workload(
    total_params_b: float,
    active_params_b: float | None = None,
    train_tokens_t: float = 1.0,
    num_gpus: int = 8,
    serve_tp_gpus: int | None = None,
    lora_rank_fraction: float = 0.003,
    gpu_peak_tflops: float = 989.0,
    mfu: float = 0.45,
    gpu_hbm_gbs: float = 3350.0,
    serve_bytes_per_param: float = 1.0,
) -> dict[str, float]:
    """Computes training GPU-days, ZeRO-3 static GB/GPU, QLoRA footprint, and TP-scoped B=1 HBM ceiling."""
    active_b = active_params_b if active_params_b is not None else total_params_b
    tp_gpus = min(num_gpus, 8) if serve_tp_gpus is None else serve_tp_gpus

    flops_total = 6.0 * (active_b * 1e9) * (train_tokens_t * 1e12)
    sustained_flops_s = num_gpus * (gpu_peak_tflops * 1e12) * mfu
    wall_days = flops_total / (sustained_flops_s * 86400.0)

    zero3_gb_per_gpu = (16.0 * total_params_b) / num_gpus
    # ~0.3% trainable adapter fraction (~207M params on 70B) => ~42.8-42.9 GB static VRAM (< 48 GB w/ paged opt)
    qlora_base_plus_opt_gb = (0.56 * total_params_b) + (lora_rank_fraction * total_params_b * 16.0)
    # Single-stream B=1 decode scales ONLY across intra-node Tensor-Parallel GPUs (never across 64 DP ranks!)
    b1_decode_ceiling = (tp_gpus * gpu_hbm_gbs * 1e9) / (active_b * 1e9 * serve_bytes_per_param)

    return {
        "training_wall_days": round(wall_days, 2),
        "zero3_static_gb_per_gpu": round(zero3_gb_per_gpu, 2),
        "qlora_static_gb": round(qlora_base_plus_opt_gb, 2),
        "b1_max_decode_tok_s": round(b1_decode_ceiling, 1),
    }


if __name__ == "__main__":
    stats = size_llm_workload(total_params_b=70.6, train_tokens_t=2.0, num_gpus=64, serve_tp_gpus=2)
    assert stats["zero3_static_gb_per_gpu"] < 20.0
    assert stats["qlora_static_gb"] < 44.0
```

---

**Previous:** [Part VII Overview: Reference & Companion Lab Map](./README.md) | **Part Index:** [Part VII Overview](./README.md) | **Next:** [Reference 7.2: End-to-End System Design Playbooks](./system-design-playbooks.md)
