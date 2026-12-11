# Chapter 4.1: Attention Mechanisms & Modern Transformer Architectures

Recurrent neural networks compress arbitrarily long histories through sequential $O(L)$ Markov state transitions, creating both a parallelization bottleneck during training and a fixed-capacity memory bottleneck during long-range recall.
The **Transformer** replaces recurrence with **self-attention**: a differentiable content-addressable retrieval operator where every token directly queries every permissible context token in $O(1)$ sequential graph depth.
Modern frontier LLMs (`Llama-3/4`, `Qwen-2.5/3`, `Gemma-2/3`, `DeepSeek-V3`) refine the original 2017 encoder-decoder blueprint into a streamlined **Decoder-Only** (or interleaved hybrid) stack built from **Pre-RMSNorm**, **Rotary Position Embeddings (RoPE)**, **KV-efficient attention (`GQA` / `MLA`)**, **gated `SwiGLU` feed-forward networks**, **fine-grained Sparse Mixture-of-Experts (`MoE`)**, and **hybrid linear-attention / global-attention layers**.

---

## 1. Scaled Dot-Product Attention & Softmax Jacobian Conditioning

Given packed query, key, and value matrices $\mathbf{Q} \in \mathbb{R}^{L_q \times d_k}$, $\mathbf{K} \in \mathbb{R}^{L_k \times d_k}$, and $\mathbf{V} \in \mathbb{R}^{L_k \times d_v}$, **Scaled Dot-Product Attention** computes contextual value mixtures:

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

where softmax normalizes each query row into convex attention weights $P_{ij} \ge 0, \sum_{j=1}^{L_k} P_{ij} = 1$, and additive mask $\mathbf{M} \in \{0, -\infty\}^{L_q \times L_k}$ enforces structural causality.
In **causal autoregressive decoding**, token $i$ cannot inspect future positions $j > i$:

$$
M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases} \quad \Longrightarrow \quad \exp\!\left(\frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + M_{ij}\right) = 0 \;\;\forall\, j > i
$$

### Exact Variance Proof: Why $\frac{1}{\sqrt{d_k}}$ Prevents Softmax Jacobian Collapse

Suppose query and key coordinates $q_r, k_r$ ($r = 1, \dots, d_k$) are independent random variables with zero mean $\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$ and unit variance $\mathrm{Var}(q_r) = \mathrm{Var}(k_r) = 1$ (enforced at Step 0 by initialization and `RMSNorm`).
Consider the unscaled inner product $s = \mathbf{q}^\top \mathbf{k} = \sum_{r=1}^{d_k} q_r k_r$:

$$
\mathbb{E}[s] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0, \qquad \mathrm{Var}(s) = \sum_{r=1}^{d_k} \mathrm{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}\!\left[q_r^2\right]\mathbb{E}\!\left[k_r^2\right] = d_k
$$

Without normalization, logit standard deviation grows as $\sqrt{d_k}$ (at $d_k = 128$, $\mathrm{Std}(s) \approx 11.31$, producing frequent extreme logit gaps $> 25$).
For row probability vector $\mathbf{p} = \mathrm{softmax}(\mathbf{s})$, the backward VJP Jacobian is:

$$
\mathbf{J}_{\mathrm{softmax}}(\mathbf{s}) = \frac{\partial \mathbf{p}}{\partial \mathbf{s}} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top
$$

When logit spread is $O(\sqrt{d_k})$, softmax saturates onto a single argmax index $i^*$ ($p_{i^*} \approx 1 - \varepsilon$, $p_{j \neq i^*} \approx 0$), driving $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \to \mathbf{e}_{i^*}\mathbf{e}_{i^*}^\top - \mathbf{e}_{i^*}\mathbf{e}_{i^*}^\top = \mathbf{0}$ exponentially fast!
Dividing by $\sqrt{d_k}$ enforces $\mathrm{Var}(s / \sqrt{d_k}) = \frac{1}{d_k} \cdot d_k = 1$ invariant to head width $d_k$, keeping initial softmax Jacobians well-conditioned (and pairing cleanly with per-head **`QK-Norm`** at high learning rates or low precision; see [Chapter 3.2](../03-deep-learning/02-normalization-regularization-and-training-stability.md)).

---

## 2. KV-Efficiency Attention Evolution: MHA, MQA, GQA & MLA

During token-by-token autoregressive generation, decoding step $t$ attends over all historical keys and values $1 \dots t$.
Caching $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ across all $N_{\mathrm{layers}}$ blocks in GPU HBM (**the KV cache**) reduces per-step attention FLOPs from $O(t^2)$ to $O(t)$, but forces every generated token to stream the entire KV cache across off-chip HBM buses—making low-batch LLM decoding strictly **memory-bandwidth bound** along the hardware Roofline curve (derived rigorously in [Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)).

* **Multi-Head Attention (MHA)**: Uses $n_h$ independent query, key, and value heads of width $d_h$ ($d = n_h d_h$). Maximizes multi-subspace expressivity at maximum KV HBM capacity and bandwidth cost.
* **Multi-Query Attention (MQA)**: Shares **one** global key and value head ($n_{kv} = 1$) across all $n_h$ query heads, shrinking KV traffic by $n_h\times$ at a measurable perplexity and reasoning penalty.
* **Grouped-Query Attention (GQA)**: Partitions $n_h$ query heads into $n_{kv}$ groups ($1 < n_{kv} < n_h$, typically $n_{kv} = 8$), so $G = n_h / n_{kv}$ query heads share one KV head—matching MHA quality while cutting KV cache capacity and HBM reads by $4\times\text{--}8\times$.
* **Multi-Head Latent Attention (MLA, `DeepSeek-V2/V3`)**: Projects token state $\mathbf{h}_t \in \mathbb{R}^d$ into a joint low-rank KV latent $\mathbf{c}_t^{KV} = \mathbf{h}_t \mathbf{W}^{DKV} \in \mathbb{R}^{d_c}$ ($d_c \ll n_h d_h$, e.g., $d_c = 512$ vs. $n_h d_h = 16{,}384$).
  Because non-commutative `RoPE` rotations placed between $\mathbf{c}_t^{KV}$ and $\mathbf{W}^{UK}$ would block linear matrix fusion, MLA decouples positional scoring onto a small per-head rotary query $\mathbf{q}_{t,i}^R \in \mathbb{R}^{d_R}$ (via $\mathbf{W}^{QR}$) paired with a single shared rotary key $\mathbf{k}_t^R = \mathrm{RoPE}(\mathbf{h}_t \mathbf{W}^{KR}) \in \mathbb{R}^{d_R}$ ($d_R = 64$), caching only $(\mathbf{c}_t^{KV}, \mathbf{k}_t^R) \in \mathbb{R}^{d_c + d_R}$ in HBM.
  * **Prefill vs. Decode Execution Scope (`FlashMLA`)**: Algebraically absorbing up-projections $\mathbf{W}_i^{UK}, \mathbf{W}_i^{UV} \in \mathbb{R}^{d_c \times d_h}$ into $\mathbf{W}_i^Q$ (or $\mathbf{W}_i^{UQ}$) and $\mathbf{W}_i^O$ via $\mathbf{q}_{t,i}^C (\mathbf{c}_j^{KV}\mathbf{W}_i^{UK})^\top = (\mathbf{q}_{t,i}^C (\mathbf{W}_i^{UK})^\top)(\mathbf{c}_j^{KV})^\top$ converts MLA into shared-latent MQA, **but widens each head's effective content dimension from $d_h$ to $d_c$** (e.g., $128 \to 512$, multiplying content-projection attention GEMM FLOPs by $d_c / d_h = 4\times$, or $3.4\times$ overall when including $d_R = 64$ rotary scores). Consequently, production kernels (`FlashMLA`) **materialize uncompressed per-head $\mathbf{K}, \mathbf{V}$ of width $d_h$ during compute-bound prefill** ($L_q \gg 1$, avoiding the $3.4\times\text{--}4\times$ attention FLOP penalty) and switch to **matrix-absorbed MQA directly over cached $\mathbf{c}_t^{KV}$ only during HBM-bandwidth-bound decode** ($L_q = 1$).

### Exact Parameter & Per-Token KV-Cache Comparison (Per Layer, $d = n_h d_h$)

| Attention Variant | KV Heads | Attention Param Count (All Attention Projections) | KV Cache Elements / Token / Layer | Relative KV Cache ($n_h=64, d_h=128$) | Quality & Serving Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MHA** | $n_h$ | $4 d^2$ | $2 n_h d_h = 2d$ | $1.000\times$ ($16{,}384$ vals) | Full head diversity; severe HBM bottleneck at $32\text{k}+$ context |
| **MQA** | $1$ | $2 d^2 + 2 d d_h$ | $2 d_h$ | $0.016\times$ ($256$ vals) | Minimal KV memory; noticeable reasoning degradation |
| **GQA** | $n_{kv}$ | $2 d^2 + 2 d (n_{kv} d_h)$ | $2 n_{kv} d_h$ | $0.125\times$ ($2{,}048$ vals @ $n_{kv}=8$) | Dominant dense-LLM standard (`Llama-3`, `Qwen-2.5/3`) |
| **MLA** (uncompressed Q) | Latent $d_c$ | $2 d^2 + d(d_c + d_R + n_h d_R) + 2 d_c n_h d_h$ | $d_c + d_R$ | $0.035\times$ ($576$ vals @ $d_c=512, d_R=64$) | Includes per-head decoupled RoPE query $\mathbf{W}^{QR} \in \mathbb{R}^{d \times n_h d_R}$ |
| **MLA** (w/ Q-latent $d_c'$) | Latent $d_c$ | $d(d_c' + d_c + d_R) + d_c' n_h(d_h + d_R) + 2 d_c n_h d_h + n_h d_h d$ | $d_c + d_R$ | $0.035\times$ ($576$ vals @ $d_c=512, d_R=64$) | `DeepSeek-V2/V3` full form; beats MHA perplexity at $3.5\times$ smaller KV than GQA-8 |

---

## 3. Positional Representations: Sinusoidal, ALiBi & RoPE

Pure self-attention is **permutation-equivariant**: without positional signals, permuting input tokens permutes outputs identically.
* **Sinusoidal Absolute PE**: Adds fixed Fourier basis vectors $PE_{(m, 2j)} = \sin(m / 10000^{2j/d})$ to Layer-0 embeddings; extrapolates poorly beyond training length $L_{\mathrm{train}}$.
* **ALiBi (Attention with Linear Biases)**: Adds static non-learned penalties $-m_h \cdot |i - j|$ directly to attention logits with geometric head slopes $m_h$.

### Rotary Position Embedding (RoPE)

**RoPE** injects absolute position $m \in \mathbb{Z}_{\ge 0}$ via an orthogonal block-diagonal 2D rotation $\mathbf{R}_{\Theta, m} \in \mathbb{R}^{d_k \times d_k}$ applied to queries and keys so that inner products depend **purely on relative offset $n - m$**.
Pairing coordinates $(x_{2j}, x_{2j+1}) \leftrightarrow x_{2j} + i x_{2j+1} \in \mathbb{C}$ with geometric frequencies $\theta_j = \theta_{\mathrm{base}}^{-2j / d_k}$ ($j = 0, \dots, d_k/2 - 1$, where rotary base $\theta_{\mathrm{base}} = 10{,}000$ in legacy $4\text{k}$-context models or $\theta_{\mathrm{base}} \in [500{,}000,\, 10{,}000{,}000]$ in modern long-context models, reserving $B$ strictly for batch size):

$$
\mathbf{R}_{\Theta, m}^{(j)} \begin{pmatrix} q_{2j} \\ q_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix} \begin{pmatrix} q_{2j} \\ q_{2j+1} \end{pmatrix}
$$

Because orthogonal 2D rotations satisfy $\left(\mathbf{R}_{\Theta, m}^{(j)}\right)^\top \mathbf{R}_{\Theta, n}^{(j)} = \mathbf{R}_{\Theta, n - m}^{(j)}$, attention scores become strictly translation-invariant in token index and naturally decay with relative distance $|m - n|$:

$$
\left(\mathbf{R}_{\Theta, m}\mathbf{q}\right)^\top \left(\mathbf{R}_{\Theta, n}\mathbf{k}\right) = \mathbf{q}^\top \mathbf{R}_{\Theta, n - m}\mathbf{k} = \mathrm{Re}\!\left(\sum_{j=0}^{d_k/2 - 1} (q_{2j} + i q_{2j+1})(k_{2j} - i k_{2j+1}) e^{i(m - n)\theta_j}\right)
$$

### Long-Context Extension: NTK-Aware Scaling & YaRN

Evaluating a checkpoint pretrained at $L_{\mathrm{train}} = 4096$ on $L_{\mathrm{ext}} = 128{,}000$ ($s = L_{\mathrm{ext}} / L_{\mathrm{train}} = 32$) drives low-frequency subspaces ($\lambda_j = 2\pi / \theta_j > L_{\mathrm{train}}$) into unseen rotation angles, destroying attention coherence:
1. **Linear Position Interpolation (PI)**: Rescales $m' = m / s$, bounding phases inside $[0, L_{\mathrm{train}}\theta_j]$ but compressing high-frequency adjacent differences by $32\times$, blurring local token resolution.
2. **NTK-Aware Base Scaling**: Scales the rotary base $\theta_{\mathrm{base}}' = \theta_{\mathrm{base}} \cdot s^{d_k / (d_k - 2)}$, stretching low-frequency wavelengths by $s$ while leaving high-frequency local wavelengths intact.
3. **YaRN (Yet another RoPE extensioN)**: Applies piecewise **NTK-by-parts** ramp interpolation (zero interpolation on short wavelengths $\lambda_j \ll L_{\mathrm{train}}$, linear interpolation on $\lambda_j \ge L_{\mathrm{train}}$, smooth ramp between) plus logit temperature scaling $\frac{1}{\sqrt{t}} = 0.1\ln(s) + 1$ to stabilize attention entropy over long contexts with minimal continual fine-tuning.

---

## 4. Modern Decoder-Only Block, Sparse MoE & Hybrid Attention Stacks

```mermaid
flowchart TD
    X0["Residual Input x_l (B, L, d)"] --> RN1["Pre-RMSNorm"]
    RN1 --> QKV["Projections: W_q (n_h), W_k (n_kv), W_v (n_kv) or MLA Latents"]
    QKV --> ROPE["Optional QK-Norm + Rotary Position Embedding (RoPE, theta_base)"]
    ROPE --> ATTN["Causal GQA / MLA or Interleaved Linear-Attention Block"]
    ATTN --> WO["Output Projection W_o"]
    WO --> RES1["Residual Add: h_l = x_l + Wo(Attn(RMSNorm(x_l)))"]
    X0 --> RES1
    RES1 --> RN2["Pre-RMSNorm"]
    RN2 --> FFN["SwiGLU FFN (8/3 d) or Sparse Top-k MoE Router + Shared/Routed Experts"]
    FFN --> RES2["Residual Add: x_{l+1} = h_l + FFN(RMSNorm(h_l))"]
    RES1 --> RES2
```

Applying per-head `RMSNorm` to queries and keys prior to RoPE (**`QK-Norm`**, analyzed in [Chapter 3.2](../03-deep-learning/02-normalization-regularization-and-training-stability.md)) bounds pre-softmax dot products tightly at large scale and during `BF16`/`FP8` mixed-precision training.

### SwiGLU FFN ($\frac{8}{3}d_{\mathrm{model}}$ Sizing) & Tied vs. Untied Embeddings

Modern blocks replace the legacy two-matrix MLP ($2 d_{\mathrm{model}} \cdot 4 d_{\mathrm{model}} = 8 d_{\mathrm{model}}^2$ parameters) with **SwiGLU** ($\mathrm{Swish}_1(x) = \mathrm{SiLU}(x) = x\sigma(x)$):

$$
\mathrm{SwiGLU}(\mathbf{x}) = \left(\mathrm{Swish}_1(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u\right)\mathbf{W}_d, \qquad \mathbf{W}_g, \mathbf{W}_u \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{ff}}},\;\; \mathbf{W}_d \in \mathbb{R}^{d_{\mathrm{ff}} \times d_{\mathrm{model}}}
$$

Because SwiGLU employs **three** projection matrices ($3 d_{\mathrm{model}} d_{\mathrm{ff}}$ params), setting $d_{\mathrm{ff}} = \frac{8}{3}d_{\mathrm{model}}$ (rounded up to a multiple of $256$ for Tensor Core tile alignment) keeps parameter count and FLOPs identical to $8 d_{\mathrm{model}}^2$ while strictly improving perplexity.
Compact models ($\le 3\text{B}$) and ultra-wide-vocabulary families (`Gemma-2/3` at $V \approx 256\text{k}\text{--}262\text{k}$) **tie** input embeddings $\mathbf{E} \in \mathbb{R}^{V \times d_{\mathrm{model}}}$ to the LM head ($\mathbf{W}_{\mathrm{LM}} = \mathbf{E}^\top$) to save $1\text{B}+$ static parameters; other large models ($7\text{B}+$) use **untied** weights to decouple input representation norms from output logit calibration.

### Sparse Mixture-of-Experts (MoE)

**Sparse MoE** decouples **total parameter memory** from **per-token active FLOPs** by replacing the dense FFN with $N_s$ always-active **shared experts** plus $E$ fine-grained **routed experts**, activating only the top-$k$ experts per token ($k \ll E$, e.g., $N_s = 1, k = 8, E = 256$ in `DeepSeek-V3`: $671\text{B}$ total / $37\text{B}$ active parameters):

$$
\mathbf{y}_{\mathrm{MoE}}(\mathbf{x}) = \sum_{s=1}^{N_s} \mathrm{FFN}_s^{\mathrm{shared}}(\mathbf{x}) + \sum_{i \in \mathrm{TopK}(\mathbf{s}(\mathbf{x}), k)} g_i(\mathbf{x}) \,\mathrm{FFN}_i(\mathbf{x})
$$

* **Capacity Factor & Top-$k$ Normalized Load Balancing**: Under static Expert Parallelism buffers of size $\mathrm{CF} \cdot \frac{k}{E} B L$, positive feedback causes **router collapse** onto a few experts, overflowing buffers and dropping tokens.
  1. *Auxiliary Load-Balancing Loss (`Switch` / `Mixtral`)*: Penalizes correlation between actual dispatch fraction $f_i$ and mean router probability $P_i$ across a batch of $B L$ tokens, normalizing $f_i$ by $\frac{1}{k B L}$ so $\sum_{i=1}^E f_i = 1$ for general top-$k \ge 1$ routing:

$$
\mathcal{L}_{\mathrm{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i, \qquad f_i = \frac{1}{k B L}\sum_{t=1}^{B L} \mathbb{1}\!\left\{i \in \mathrm{TopK}(\mathbf{x}_t)\right\}, \qquad P_i = \frac{1}{B L}\sum_{t=1}^{B L} p_i(\mathbf{x}_t)
$$

  Uniform dispatch ($f_i = P_i = 1/E$) achieves the global minimum $\mathcal{L}_{\mathrm{aux}} = \alpha$, though overly large $\alpha$ introduces gradient interference against language modeling.
  2. *Auxiliary-Loss-Free Bias Adjustment (`DeepSeek-V3`)*: Adds a non-differentiable dynamic bias $b_i$ solely inside top-$k$ selection $\mathrm{TopK}(s_i + b_i)$ while computing gating weights $g_i$ from clean scores $s_i$, nudging $b_i \leftarrow b_i \mp \gamma$ after each step for overloaded/underloaded experts without polluting LM gradients.

### 4.5 Hybrid Linear-Attention / State-Space + Global Attention Stacks (2025–2026 Frontier)

Pure recurrent linear-attention and selective State-Space Models ([Chapter 3.3](../03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md)) compress the entire prefix $1 \dots t$ into a fixed-size matrix state $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$—achieving $O(L)$ prefill FLOPs and $O(1)$ per-token decode state memory—such as the **Gated Delta Rule** recurrence:

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}\!\left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t
$$

where data-dependent decay $\alpha_t \in (0, 1)$ forgets stale history and generalized Householder delta update $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$—with $L_2$-normalized keys $\|\mathbf{k}_t\|_2 = 1$ and $\beta_t \in (0, 1)$ guaranteeing $\|\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\|_2 \le 1$—overwrites targeted key slots cleanly.
However, any fixed-dimension state $\mathbf{S}_t$ suffers an information-theoretic **exact associative recall / in-context copy bottleneck** (failing on needle-in-a-haystack UUIDs, exact code identifiers, or dense multi-document citation copying once prefix entropy exceeds state capacity).

2025–2026 frontier architectures resolve this trade-off by **interleaving $3{:}1$ to $7{:}1$ fast $O(1)$-memory layers with periodic global full-attention layers**, slashing total KV-cache VRAM across $N_{\mathrm{layers}}$ by **$4\times\text{--}8\times$** while delegating lossless associative lookup to the global layers:

* **`Gated DeltaNet` + GQA (`Qwen3-Next`)**: Interleaves $3$ chunkwise-parallel Gated DeltaNet linear-attention blocks per $1$ full `GQA` block ($3{:}1$ ratio), cutting KV-cache HBM by $4\times$ and accelerating $128\text{k}\text{--}256\text{k}+$ prefill and decode while matching or exceeding pure-Transformer recall.
* **`Mamba-2` SSD + GQA + MoE (`Jamba`, `Nemotron-H`)**: Interleaves $7$ selective state-space (`Mamba-2`) layers per $1$ global `GQA` layer ($7{:}1$ ratio, cutting KV cache by $8\times$), often omitting positional embeddings on global attention layers because causal SSM recurrences already encode fine-grained token order.
* **Local Sliding-Window + Periodic Global Attention (`Gemma-2` $1{:}1$, `Gemma-3` $5{:}1$)**: Restricts $5$ of every $6$ layers to a tiny rolling local KV ring buffer ($W = 1024\text{--}4096$) and reserves full-context KV caching (with elevated $\theta_{\mathrm{base}}$) exclusively for every $6$th global layer.
* **`iRoPE` Chunked Attention + `NoPE` (`Llama-4`)**: Alternates RoPE-equipped local chunked-attention blocks (attending within fixed $8\text{k}$ blocks) with periodic **NoPE** (No Positional Embedding) global full-attention layers plus inference-time logit temperature scaling to extrapolate cleanly across $1\text{M}\text{--}10\text{M}$ token contexts.
* **Trainable Dynamic Block-Sparse Attention (`NSA`, `MoBA`, `DeepSeek-V3.2` `DSA`)**: Preserves full KV memory while routing each query $\mathbf{q}_t$ to only top-$K$ ($K \ll L$) hardware-aligned KV blocks ($64\text{--}128$ tokens) via end-to-end pretrained coarse block gates (`NSA`, `MoBA`) or a lightweight `FP8` Lightning Indexer over `MLA` latents (`DSA`), achieving sub-quadratic prefill and $O(K)$-bandwidth decode across $128\text{k}\text{--}1\text{M}$ contexts.

---

## 5. Reference Implementation: Complete Runnable Pre-RMSNorm + RoPE + Native GQA + SwiGLU Block

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def build_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta_base: float = 500_000.0,
    device: torch.device | None = None,
) -> Tensor:
    inv_freq = 1.0 / (theta_base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    ones = torch.ones(max_seq_len, head_dim // 2, device=device, dtype=torch.float32)
    return torch.polar(ones, torch.outer(t, inv_freq))


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    # x: (B, L, H, D_h) -> view adjacent pairs as complex numbers and rotate
    x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs = freqs_cis[: x.size(1)].unsqueeze(0).unsqueeze(2)
    return torch.view_as_real(x_c * freqs).flatten(-2).to(x.dtype)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, multiple_of: int = 256) -> None:
        super().__init__()
        hidden = multiple_of * ((int(8 * dim / 3) + multiple_of - 1) // multiple_of)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DecoderBlock(nn.Module):
    """Runnable modern LLM decoder block: Pre-RMSNorm + Native GQA SDPA + RoPE + SwiGLU."""

    def __init__(self, dim: int = 1024, n_heads: int = 16, n_kv_heads: int = 4) -> None:
        super().__init__()
        if dim % n_heads != 0 or n_heads % n_kv_heads != 0:
            raise ValueError("n_heads must divide dim and n_kv_heads must divide n_heads")
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads

        self.attn_norm = RMSNorm(dim)
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim)

    def forward(self, x: Tensor, freqs_cis: Tensor) -> Tensor:
        b, seq_len, _ = x.shape
        h = self.attn_norm(x)
        q = apply_rotary_emb(self.wq(h).view(b, seq_len, self.n_heads, self.head_dim), freqs_cis)
        k = apply_rotary_emb(self.wk(h).view(b, seq_len, self.n_kv_heads, self.head_dim), freqs_cis)
        v = self.wv(h).view(b, seq_len, self.n_kv_heads, self.head_dim)

        q_t = q.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q_t,
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=(self.n_kv_heads != self.n_heads),
        )

        x = x + self.wo(out.transpose(1, 2).contiguous().view(b, seq_len, -1))
        return x + self.ffn(self.ffn_norm(x))
```

---

## 6. Failure Modes & Production Pitfalls

* **RoPE Interleaved vs. Split-Half Layout Mismatch**: Meta checkpoints pair adjacent features $(x_{2j}, x_{2j+1})$, whereas HuggingFace `Llama` splits half-vectors $(x_j, x_{j + d_k/2})$. Mixing weight layouts without permuting $\mathbf{W}_Q, \mathbf{W}_K$ rows produces valid tensor shapes but completely scrambles positional geometry!
* **Attention Sinks & Sliding-Window Eviction Collapse**: Because softmax sums to $1.0$ even when a query has no relevant match, models dump spare attention probability onto **Token 0 (`<BOS>`)**. Evicting Token 0 in rolling KV caches collapses perplexity immediately; always pin the initial $4$ sink tokens alongside the sliding window (or learn dedicated scalar attention-sink logits per head).
* **Cross-Request Batch Interference in Dropped-Token MoE**: Using hard capacity factors ($\mathrm{CF} = 1.25$) at inference makes one user's output depend on co-batched prompts competing for the same expert buffer; deploy **dropless dynamic grouped GEMMs** in production serving.

---

**Navigation**: Previous: [Part IV Overview](./README.md) | Part Index: [Part IV: Transformers & LLMs](./README.md) | Next: [Chapter 4.2: Tokenization, Pretraining & Scaling Laws](./02-tokenization-pretraining-and-scaling-laws.md)
