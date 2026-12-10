# Math, Loss Functions & Systems Complexity Cheatsheet

This consolidated single-page engineering reference compiles the canonical objective functions, exact analytical gradients, calibration and divergence identities, asymptotic algorithm complexities, and hardware VRAM / FLOPs / memory-bandwidth sizing equations used across classical ML, deep learning, and frontier LLM systems.

---

## 1. Core Loss Functions & Exact Analytical Gradients

### Regression, Classification & Probability Calibration

- **Mean Squared Error (MSE — Gaussian Maximum Likelihood)**:
  Penalizes large residuals quadratically; optimal estimator converges to the conditional expectation $\mathbb{E}[Y \mid X]$.

$$
\mathcal{L}_{\mathrm{MSE}}(y, \hat{y}) = \frac{1}{2}(\hat{y} - y)^2, \qquad \frac{\partial \mathcal{L}_{\mathrm{MSE}}}{\partial \hat{y}} = \hat{y} - y
$$

- **Huber Loss (Outlier-Robust Regression, Threshold $\delta > 0$, Residual $r = \hat{y} - y$)**:
  Transitions smoothly from $L_2$ near zero to linear $L_1$ penalty in the tails, bounding per-sample gradient magnitude to $\delta$.

$$
\mathcal{L}_{\delta}(r) = \begin{cases} \frac{1}{2}r^2 & \text{if } |r| \le \delta \\ \delta\left(|r| - \frac{1}{2}\delta\right) & \text{if } |r| > \delta \end{cases}, \qquad \frac{\partial \mathcal{L}_{\delta}}{\partial \hat{y}} = \mathrm{clip}(r,\, -\delta,\, +\delta)
$$

- **Numerically Stable Binary Cross-Entropy (Logit $z \in \mathbb{R}$, Target $y \in \{0, 1\}$, $\sigma(z) = (1 + e^{-z})^{-1}$)**:
  Computing directly on pre-sigmoid logits avoids `exp` overflow when $|z| \gg 80$ in `FP16`/`BF16`.

$$
\mathcal{L}_{\mathrm{BCE}}(y, z) = \max(z, 0) - y z + \ln\!\left(1 + e^{-|z|}\right), \qquad \frac{\partial \mathcal{L}_{\mathrm{BCE}}}{\partial z} = \sigma(z) - y
$$

- **Multiclass Softmax Cross-Entropy (Logits $\mathbf{z} \in \mathbb{R}^C$, Target $\mathbf{y}$, $p_c = e^{z_c} / \sum_{j=1}^C e^{z_j}$)**:
  Uses the `LogSumExp` max-shift trick ($z_{\max} = \max_j z_j$) for floating-point stability; logit gradient reduces cleanly to prediction residual $\mathbf{p} - \mathbf{y}$.

$$
\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathbf{z}) = \ln \sum_{j=1}^{C} e^{z_j - z_{\max}} + z_{\max} - \sum_{c=1}^{C} y_c z_c, \qquad \nabla_{\mathbf{z}} \mathcal{L}_{\mathrm{CE}} = \mathbf{p} - \mathbf{y}
$$

- **Brier Score & Expected Calibration Error (ECE across $M$ Confidence Bins)**:
  Proper scoring and reliability-diagram metrics verifying whether predicted probability $\hat{p}$ matches true empirical frequency.

$$
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N}\,\Big|\mathrm{acc}(B_m) - \mathrm{conf}(B_m)\Big|
$$

### Contrastive, Generative & Information-Theoretic Objectives

- **Forward vs. Reverse Kullback-Leibler Divergence Asymmetry**:
  - *Forward KL* $D_{\mathrm{KL}}(P \,\|\, Q_\theta) = \mathbb{E}_{x \sim P}[\ln(P(x)/Q_\theta(x))]$ is **mean-seeking / mass-covering**
    (penalizes $Q_\theta(x) \to 0$ wherever $P(x) > 0$; equivalent to standard MLE / SFT next-token cross-entropy).
  - *Reverse KL* $D_{\mathrm{KL}}(Q_\theta \,\|\, P) = \mathbb{E}_{x \sim Q_\theta}[\ln(Q_\theta(x)/P(x))]$ is **mode-seeking / zero-forcing**
    (concentrates $Q_\theta$ onto high-density modes of $P$; governs RLHF / GRPO KL-regularized policy updates).

- **InfoNCE Contrastive Loss** (CLIP & Bi-Encoder Dense Retrieval; Query $q$, Positive $k^+$, $K$ Negatives $\{k_j^-\}$, Temperature $\tau$):
  Maximizes a lower bound on mutual information $I(q; k^+)$ bounded by $\ln(K + 1)$.

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\ln \frac{\exp\!\left(\mathrm{sim}(q, k^+) / \tau\right)}{\exp\!\left(\mathrm{sim}(q, k^+) / \tau\right) + \sum_{j=1}^{K} \exp\!\left(\mathrm{sim}(q, k_j^-) / \tau\right)}
$$

- **Variational Autoencoder Negative ELBO**:
  Balances reconstruction likelihood against posterior-to-prior KL regularization via the reparameterization trick $z = \mu_\phi(x) + \sigma_\phi(x) \odot \epsilon$.

$$
\mathcal{L}_{\mathrm{ELBO}}(x; \theta, \phi) = -\mathbb{E}_{z \sim q_\phi(z \mid x)}\!\left[\ln p_\theta(x \mid z)\right] + D_{\mathrm{KL}}\!\left(q_\phi(z \mid x) \,\|\, p(z)\right)
$$

- **Rectified Flow / Conditional Flow Matching Velocity Objective** ($x_t = (1-t)x_0 + t x_1$, $x_0 \sim \mathcal{N}(0, \mathbf{I})$, $x_1 \sim p_{\mathrm{data}}$):
  Regresses constant straight-line optimal-transport velocity $x_1 - x_0$ for fast few-step ODE Euler integration.

$$
\mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t,\, x_0,\, x_1}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|_2^2\right]
$$

### Post-Training Preference & Reinforcement Alignment Objectives

- **Bradley-Terry Pairwise Reward Model Loss** (Prompt $x$, Preferred Completion $y_w \succ y_l$):

$$
\mathcal{L}_{\mathrm{BT}}(\psi) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(r_\psi(x, y_w) - r_\psi(x, y_l)\right)\right]
$$

- **Direct Preference Optimization (DPO)** (Implicit Reward $\hat{r}_\theta(x, y) = \beta \ln \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$):
  Eliminates separate reward modeling and PPO critic networks via closed-form policy reparameterization.

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

- **Group Relative Policy Optimization (GRPO — Critic-Free RLVR)**:
  Samples $G$ completions $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$, scores verifiable rewards $\{R_1, \dots, R_G\}$,
  and normalizes group advantage $\hat{A}_i = \frac{R_i - \mathrm{mean}(\mathbf{R})}{\mathrm{std}(\mathbf{R}) + \epsilon}$ without a value critic:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q, \{o_i\}}\!\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\left(\rho_i(\theta)\hat{A}_i,\; \mathrm{clip}(\rho_i(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})\right]
$$

---

## 2. Classical & Deep Learning Time / Space Complexity Master Table

Notation: $n$ = samples, $d$ = feature/hidden dim, $k$ = neighbors/clusters, $T$ = trees, $M$ = histogram bins ($256$), $D$ = tree depth, $L$ = sequence length, $B$ = batch size, $E$ = HNSW graph degree.

| Algorithm / Layer | Training / Prefill Time | Online Inference (1 Item / Step) | Memory / Space Complexity | Dominant Systems Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **OLS / Ridge (Exact Cholesky)** | $O(n d^2 + d^3)$ | $O(d)$ | $O(d^2)$ | Covariance matrix inversion when $d > 10^4$ |
| **Linear / Logistic (Mini-Batch SGD)** | $O(E_{\mathrm{ep}} \cdot n d)$ | $O(d)$ | $O(d)$ | Host-to-CPU/GPU feature streaming I/O |
| **$k$-NN (Exact Brute-Force)** | $O(1)$ (lazy store) | $O(n d)$ | $O(n d)$ | Linear scan latency past $n = 10^5$ |
| **HNSW Approximate Nearest Neighbor** | $O(n \cdot E \log n \cdot d)$ | $O(E \log n \cdot d)$ | $O(n (d + E))$ | Random-access DRAM pointer chasing |
| **$k$-Means (Lloyd's, $I$ Iters)** | $O(I \cdot n k d)$ | $O(k d)$ | $O((n + k) d)$ | Sensitive to initialization (`k-means++`) |
| **PCA (Full SVD vs. Randomized-$r$)** | $O(\min(n d^2, n^2 d))$ vs. $O(n d r)$ | $O(d r)$ | $O(d r)$ | Dense singular-vector workspace |
| **CART Decision Tree (Exact Sort)** | $O(n d \log n)$ | $O(D)$ | $O(2^D)$ nodes | High variance without ensemble averaging |
| **Random Forest ($T$ Bagged Trees)** | $O(T \cdot n \sqrt{d} \log n)$ | $O(T \cdot D)$ | $O(T \cdot 2^D)$ | Embarrassingly parallel across CPU threads |
| **Histogram GBDT (`XGBoost`/`LightGBM`)** | $O(T \cdot (n d + M d \cdot 2^D))$ | $O(T \cdot D)$ (`< 2 ms` C++) | $O(n d_{\mathrm{bins}} + T \cdot 2^D)$ | Sequential stagewise residual dependency |
| **Kernel SVM (RBF / Polynomial)** | $O(n^2 d \text{ to } n^3)$ | $O(n_{\mathrm{SV}} d)$ | $O(n^2)$ Gram matrix | Quadratic memory forbids $n > 10^5$ |
| **Dense Linear / FFN ($d \to d$)** | $O(B L d^2)$ | $O(B d^2)$ | $O(d^2 + B L d)$ | Compute-bound at large $BL$; HBM-bound at $B=1$ |
| **Naive Scaled Dot-Product Attention** | $O(B L^2 d + B L d^2)$ | $O(B L d)$ (with KV cache) | $O(B n_h L^2)$ HBM! | Quadratic $L^2$ HBM reads/writes OOM early |
| **FlashAttention (SRAM-Tiled IO)** | $O(B L^2 d)$ FLOPs | $O(B L d)$ (`FlashDecoding`) | **$O(B L d)$** linear HBM! | Tensor-Core compute; zero $L^2$ HBM matrix |
| **Linear SSM / Mamba Parallel Scan** | $O(B L d \cdot d_{\mathrm{state}})$ | $O(B d \cdot d_{\mathrm{state}})$ ($O(1)$ in $L$) | $O(B d \cdot d_{\mathrm{state}})$ fixed | Fixed state capacity limits exact long-range copy |

---

## 3. LLM Memory, FLOPs & Bandwidth Back-of-the-Envelope Equations

### Mixed-Precision Training VRAM Breakdown ($\Psi$ Trainable Parameters)

Mixed-precision (`BF16`/`FP16` weights & grads + `FP32` AdamW master weights, momentum $m$, variance $v$) consumes **$16\Psi$ static bytes** prior to activations ($18\Psi$ if accumulating gradients in `FP32`):

$$
\mathrm{VRAM}_{\mathrm{static}} = \underbrace{2\Psi}_{\text{BF16 Weights}} + \underbrace{2\Psi}_{\text{BF16 Grads}} + \underbrace{(4\Psi + 4\Psi + 4\Psi)}_{\text{FP32 Master} + m + v} = \mathbf{16\Psi\text{ Bytes}}
$$

- **ZeRO / FSDP Sharding Across $N_d$ Data-Parallel GPUs**:
  - **ZeRO-1** (Optimizer states sharded): $\left(4 + \frac{12}{N_d}\right)\Psi$ bytes/GPU.
  - **ZeRO-2** (Optimizer + Gradients sharded): $\left(2 + \frac{14}{N_d}\right)\Psi$ bytes/GPU.
  - **ZeRO-3 / Full FSDP** (Weights + Gradients + Optimizer sharded): $\frac{16\Psi}{N_d}$ bytes/GPU (+ `AllGather` collectives).
- **Activation Memory** ($L_{\mathrm{layers}}$ blocks, sequence $s$, micro-batch $b$, hidden $h$, tensor-parallel degree $t$, with FlashAttention):
  $\approx s b h L_{\mathrm{layers}}(10 + \frac{24}{t})$ bytes uncheckpointed,
  dropping to **$\approx 2 s b h L_{\mathrm{layers}}$ bytes** under **Full Activation Checkpointing** ($+33\%$ forward recompute FLOPs).
- **LoRA & QLoRA VRAM**:
  With frozen backbone $\Psi_{\mathrm{base}}$ and trainable rank-$r$ adapters $\Psi_{\mathrm{LoRA}} \ll 0.02\Psi_{\mathrm{base}}$ (`0.56 B/param` for `4-bit NF4` + double-quantized scales):

$$
\mathrm{VRAM}_{\mathrm{LoRA}} \approx 2\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act}}, \qquad \mathrm{VRAM}_{\mathrm{QLoRA}} \approx 0.56\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act,ckpt}}
$$

### Pretraining FLOPs, KV-Cache & Decode Bandwidth Ceilings

- **Pretraining Compute**:
  $C \approx \mathbf{6 N_{\mathrm{active}} D}\text{ FLOPs}$ ($8 N_{\mathrm{active}} D$ with full activation checkpointing);
  compute-optimal Chinchilla token ratio sets $D^* \approx 20 N$ (while inference-heavy models over-train to $100\text{–}1500 N$).
- **Model FLOPs Utilization (`MFU`)**:
  $\mathrm{MFU} = \frac{6 N_{\mathrm{active}} \cdot (\text{achieved tok/s/GPU})}{P_{\mathrm{peak\_FLOP/s}}}$.
- **Inference KV-Cache Footprint**:
  $\mathrm{Bytes}_{\mathrm{KV}} = 2 \cdot n_{\mathrm{layers}} \cdot n_{\mathrm{kv\_heads}} \cdot d_{\mathrm{head}} \cdot L_{\mathrm{seq}} \cdot B \cdot \mathrm{bytes\_per\_elem}$.
- **Theoretical Max Single-Stream Decode Speed ($B = 1$, HBM-Bandwidth-Bound)**:

$$
\mathrm{Max\ Tokens/sec}\ (B = 1) \;\approx\; \frac{\mathrm{Aggregate\ HBM\ Bandwidth\ (Bytes/s)}}{\mathrm{Active\ Model\ Weight\ Bytes} + \mathrm{KV\text{-}Cache\ Bytes}}
$$

| Reference Model | Total / Active Params | Static Full-Train (`16B/p`) | QLoRA Weights + Opt | `FP8` Serving Weights | Max $B=1$ `tok/s` (`FP8`, Short Context) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B Dense** | $8.0\text{B} / 8.0\text{B}$ | $128\text{ GB}$ | $\sim 5.8\text{ GB}$ ($1\times$ 16GB GPU) | $8.0\text{ GB}$ | $\sim 418\text{ tok/s}$ on $1\times$ H100 ($3.35\text{ TB/s}$) |
| **Llama-3-70B GQA** | $70.6\text{B} / 70.6\text{B}$ | $1{,}130\text{ GB}$ | $\sim 50.8\text{ GB}$ ($1\times$ 80GB GPU) | $70.6\text{ GB}$ | $\sim 95\text{ tok/s}$ on $2\times$ H100 ($6.70\text{ TB/s}$) |
| **DeepSeek-V3 MoE** | $671\text{B} / 37\text{B}$ | $10{,}736\text{ GB}$ | Distributed MoE PEFT | $671\text{ GB}$ ($8\times$ H200) | $\sim 1{,}030\text{ tok/s}$ ceiling ($8\times 4.8\text{ TB/s} / 37\text{ GB}$) |

---

## 4. Quick-Reference Sizing Calculator (Python 3.12)

```python
from __future__ import annotations


def size_llm_workload(
    total_params_b: float,
    active_params_b: float | None = None,
    train_tokens_t: float = 1.0,
    num_gpus: int = 8,
    gpu_peak_tflops: float = 989.0,
    mfu: float = 0.45,
    gpu_hbm_gbs: float = 3350.0,
    serve_bytes_per_param: float = 1.0,
) -> dict[str, float]:
    """Computes training GPU-days, ZeRO-3 static GB/GPU, QLoRA footprint, and B=1 HBM ceiling."""
    active_b = active_params_b if active_params_b is not None else total_params_b
    flops_total = 6.0 * (active_b * 1e9) * (train_tokens_t * 1e12)
    sustained_flops_s = num_gpus * (gpu_peak_tflops * 1e12) * mfu
    wall_days = flops_total / (sustained_flops_s * 86400.0)

    zero3_gb_per_gpu = (16.0 * total_params_b) / num_gpus
    qlora_base_plus_opt_gb = (0.56 * total_params_b) + (0.01 * total_params_b * 16.0)
    b1_decode_ceiling = (num_gpus * gpu_hbm_gbs * 1e9) / (active_b * 1e9 * serve_bytes_per_param)

    return {
        "training_wall_days": round(wall_days, 2),
        "zero3_static_gb_per_gpu": round(zero3_gb_per_gpu, 2),
        "qlora_static_gb": round(qlora_base_plus_opt_gb, 2),
        "b1_max_decode_tok_s": round(b1_decode_ceiling, 1),
    }


if __name__ == "__main__":
    stats = size_llm_workload(total_params_b=70.6, train_tokens_t=2.0, num_gpus=64)
    assert stats["zero3_static_gb_per_gpu"] < 20.0
```

---

**Previous:** [Part VI Overview: GenAI Production & Frontiers](../06-genai-production-and-frontiers/README.md) | **Part Index:** [Handbook Home](../index.md) | **Next:** [End-to-End System Design Playbooks](./system-design-playbooks.md)
