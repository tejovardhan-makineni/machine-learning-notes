# Chapter 12: Inside the Modern Transformer — GQA, MLA, Hybrid SSMs, RoPE, and Sparse MoE

When Vaswani et al. introduced the Transformer in 2017, floating-point arithmetic was the binding constraint on neural sequence modeling.
Early encoder-decoder stacks optimized parameter efficiency on $512$-token translation pairs using symmetric Multi-Head Attention (`MHA`), Post-LayerNorm residuals, additive sinusoidal position vectors, and dense two-layer `ReLU` multi-layer perceptrons.
Between 2017 and 2026, accelerator `BF16` and `FP8` Tensor Core throughput expanded more than a hundredfold while off-chip High-Bandwidth Memory (`HBM`) capacity and pin bandwidth grew barely tenfold—inverting the fundamental physics of sequence architecture.
In a frontier decoder serving $128\text{k}$-to-$1\text{M}$-token contexts across concurrent user sessions, raw compute FLOPs no longer dictate layer topology; **KV-cache HBM footprint and memory-bus read bandwidth** do.

Every defining modification separating contemporary foundation models (`Llama-3/4`, `Qwen-2.5/3`, `Gemma-2/3`, `DeepSeek-V3`, `Nemotron-H`) from the 2017 blueprint follows directly from that hardware inversion.
Post-LayerNorm gave way to **Pre-`RMSNorm`** and per-head **`QK-Norm`** for spike-free low-precision conditioning (Chapter 9); additive positions gave way to relative **Rotary Position Embeddings (`RoPE`)** and **`YaRN`** spectral scaling; `MHA` compressed into **Grouped-Query Attention (`GQA`)**, **Multi-Head Latent Attention (`MLA`)**, and **$3{:}1$-to-$7{:}1$ Hybrid Linear-Attention / State-Space stacks**; dense feed-forward networks evolved into **`SwiGLU`** and auxiliary-loss-free **Sparse Mixture-of-Experts (`MoE`)** routers that decouple knowledge capacity from active per-token FLOPs.
This chapter derives each architectural mechanism from first principles and implements a runnable modern decoder block with native `GQA` dispatch and loss-free `MoE` routing.

## 12.1 Scaled Dot-Product Attention and the Softmax Jacobian Proof

Given packed query, key, and value projections $\mathbf{Q} \in \mathbb{R}^{L_q \times d_k}$, $\mathbf{K} \in \mathbb{R}^{L_k \times d_k}$, and $\mathbf{V} \in \mathbb{R}^{L_k \times d_v}$, **Scaled Dot-Product Attention** computes content-addressed convex mixtures of value rows:

$$
\mathrm{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}
$$

Row-wise softmax produces non-negative weights $P_{ij} \ge 0$ summing to $\sum_{j=1}^{L_k} P_{ij} = 1$, while additive structural mask $\mathbf{M} \in \{0, -\infty\}^{L_q \times L_k}$ enforces causal autoregressive ordering by zeroing future positions ($j > i$):

$$
M_{ij} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases} \quad \Longrightarrow \quad \exp\!\left(\frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + M_{ij}\right) = 0 \;\;\forall\, j > i
$$

Why is dividing by $\sqrt{d_k}$ a strict mathematical requirement rather than an empirical heuristic?
Suppose at Step 0 that query and key coordinates $q_r, k_r$ ($r = 1, \dots, d_k$) are independent random variables with zero mean $\mathbb{E}[q_r] = \mathbb{E}[k_r] = 0$ and unit variance $\mathrm{Var}(q_r) = \mathrm{Var}(k_r) = 1$, enforced by normalized weight initialization and upstream `RMSNorm`.
Expanding the unscaled inner product $s = \mathbf{q}^\top \mathbf{k} = \sum_{r=1}^{d_k} q_r k_r$ gives:

$$
\mathbb{E}[s] = \sum_{r=1}^{d_k} \mathbb{E}[q_r]\mathbb{E}[k_r] = 0, \qquad \mathrm{Var}(s) = \sum_{r=1}^{d_k} \mathrm{Var}(q_r k_r) = \sum_{r=1}^{d_k} \mathbb{E}\!\left[q_r^2\right]\mathbb{E}\!\left[k_r^2\right] = d_k
$$

Without normalization, logit standard deviation scales as $\sqrt{d_k}$: at typical head dimension $d_k = 128$, $\mathrm{Std}(s) = \sqrt{128} \approx 11.31$, routinely creating extreme pairwise logit gaps above $25$.
For any row probability vector $\mathbf{p} = \mathrm{softmax}(\mathbf{s})$, the reverse-mode VJP passes upstream gradients through the exact softmax Jacobian (Chapter 2):

$$
\mathbf{J}_{\mathrm{softmax}}(\mathbf{s}) = \frac{\partial \mathbf{p}}{\partial \mathbf{s}} = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top
$$

Whenever $O(\sqrt{d_k})$ logit spread drives softmax onto a single saturated argmax index $i^*$ ($p_{i^*} \approx 1 - \varepsilon$ and $p_{j \neq i^*} \approx 0$), $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \to \mathbf{e}_{i^*}\mathbf{e}_{i^*}^\top - \mathbf{e}_{i^*}\mathbf{e}_{i^*}^\top = \mathbf{0}$ exponentially fast, halting gradient flow into $\mathbf{W}_Q$ and $\mathbf{W}_K$ at birth.
Scaling by $\frac{1}{\sqrt{d_k}}$ locks $\mathrm{Var}(s / \sqrt{d_k}) = \frac{1}{d_k} \cdot d_k = 1$ across all head widths, and pairs with per-head **`QK-Norm`** (`RMSNorm` applied to $\mathbf{q}$ and $\mathbf{k}$ prior to `RoPE`; Chapter 9) to prevent mid-training logit runaway at high learning rates or `FP8` precision.

## 12.2 KV-Cache Bandwidth Evolution: MHA, GQA, MLA, and Hybrid Stacks

During autoregressive generation, step $t$ queries all historical tokens $1 \dots t$.
Storing $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ across all $N_{\mathrm{layers}}$ blocks in GPU HBM (**the KV cache**) drops per-step attention compute from $O(t^2)$ to $O(t)$, yet forces *every generated token* to stream the entire historical KV tensor over off-chip HBM buses—rendering low- and moderate-batch decoding strictly **memory-bandwidth bound** along the hardware Roofline curve (Chapter 16).
Four architectural generations progressively compress this memory bottleneck:

1. **Multi-Head Attention (`MHA`)** maintains $n_h$ independent query, key, and value heads of width $d_h$ ($d = n_h d_h$), caching $2 n_h d_h = 2d$ scalars per token per layer—maximizing multi-subspace expressivity at peak HBM cost.
2. **Multi-Query Attention (`MQA`)** shares a single global key and value head ($n_{kv} = 1$) across all $n_h$ query heads, cutting KV bandwidth by $n_h\times$ ($2d_h$ scalars/token/layer) at a measurable penalty in multi-hop reasoning fidelity.
3. **Grouped-Query Attention (`GQA`)** partitions $n_h$ query heads into $n_{kv}$ groups ($1 < n_{kv} < n_h$, typically $n_{kv} = 8$) so $G = n_h / n_{kv}$ query heads share one KV head—matching `MHA` quality while slashing KV memory and HBM read traffic by $8\times$ at $n_h = 64$.
4. **Multi-Head Latent Attention (`MLA`, `DeepSeek-V2/V3`)** projects token hidden state $\mathbf{h}_t \in \mathbb{R}^d$ into a joint low-rank latent vector $\mathbf{c}_t^{KV} = \mathbf{h}_t \mathbf{W}^{DKV} \in \mathbb{R}^{d_c}$ ($d_c = 512 \ll n_h d_h$), reconstructing per-head content keys and values via up-projections $\mathbf{k}_{t,i}^C = \mathbf{c}_t^{KV}\mathbf{W}_i^{UK}$ and $\mathbf{v}_{t,i}^C = \mathbf{c}_t^{KV}\mathbf{W}_i^{UV}$.

Why cannot standard `RoPE` simply be applied to $\mathbf{k}_{t,i}^C$?
Inserting a position-dependent rotation $\mathbf{R}_{\Theta, j}$ between $\mathbf{c}_j^{KV}$ and $\mathbf{W}_i^{UK}$ breaks matrix associativity across positions $j \neq t$, blocking linear weight fusion at decode time!
`MLA` solves this cleanly via **decoupled `RoPE`**: positional scoring is isolated onto narrow per-head rotary queries $\mathbf{q}_{t,i}^R \in \mathbb{R}^{d_R}$ (projected via $\mathbf{W}^{QR} \in \mathbb{R}^{d \times n_h d_R}$ in uncompressed-Q `MLA`, or from compressed query latent $\mathbf{c}_t^Q = \mathbf{h}_t \mathbf{W}^{DQ} \in \mathbb{R}^{d_c'}$ via $\mathbf{W}^{UQR} \in \mathbb{R}^{d_c' \times n_h d_R}$) matched against a *single shared* rotary key $\mathbf{k}_t^R = \mathrm{RoPE}(\mathbf{h}_t \mathbf{W}^{KR}) \in \mathbb{R}^{d_R}$ ($d_R = 64$), caching only $(\mathbf{c}_t^{KV}, \mathbf{k}_t^R) \in \mathbb{R}^{d_c + d_R}$ in HBM:

$$
s_{t, j}^{(i)} = \frac{1}{\sqrt{d_h + d_R}}\left(\underbrace{\mathbf{q}_{t, i}^C \left(\mathbf{c}_j^{KV}\mathbf{W}_i^{UK}\right)^\top}_{\text{content inner product}} + \underbrace{\mathbf{q}_{t, i}^R \left(\mathbf{k}_j^R\right)^\top}_{\text{decoupled RoPE}}\right) = \frac{1}{\sqrt{d_h + d_R}}\left(\left(\mathbf{q}_{t, i}^C \left(\mathbf{W}_i^{UK}\right)^\top\right)\left(\mathbf{c}_j^{KV}\right)^\top + \mathbf{q}_{t, i}^R \left(\mathbf{k}_j^R\right)^\top\right)
$$

Crucially, `MLA` executes **differently during prefill versus decode** (`FlashMLA`).
Absorbing $\mathbf{W}_i^{UK} \in \mathbb{R}^{d_c \times d_h}$ into the query projection (and $\mathbf{W}_i^{UV}$ into $\mathbf{W}_i^O$) converts `MLA` into shared-latent `MQA` directly over cached $\mathbf{c}_j^{KV}$, **but widens every query head's content dimension from $d_h = 128$ to $d_c = 512$**—multiplying content-projection attention `GEMM` FLOPs by $d_c / d_h = 4\times$ ($3.4\times$ overall when including $d_R = 64$ rotary scores)!
Consequently, production kernels **materialize uncompressed width-$d_h$ per-head $\mathbf{K}, \mathbf{V}$ during compute-bound prompt prefill** ($L_q \gg 1$) to avoid the $4\times$ FLOP tax, and switch to **matrix-absorbed `MQA` over $\mathbf{c}_t^{KV}$ strictly during HBM-bandwidth-bound decode** ($L_q = 1$).

| Attention Variant | KV Heads | Per-Layer Attention Projection Parameters ($d = n_h d_h$) | KV Elements / Token / Layer | Relative KV ($n_h=64, d_h=128$) |
| :--- | :--- | :--- | :--- | :--- |
| **`MHA`** | $n_h$ | $4d^2$ | $2 n_h d_h = 2d$ | $1.000\times$ ($16{,}384$ vals) |
| **`MQA`** | $1$ | $2d^2 + 2 d d_h$ | $2 d_h$ | $0.016\times$ ($256$ vals) |
| **`GQA`** | $n_{kv}$ | $2d^2 + 2 d (n_{kv} d_h)$ | $2 n_{kv} d_h$ | $0.125\times$ ($2{,}048$ vals @ $n_{kv}=8$) |
| **`MLA` (full Q)** | Latent $d_c$ | $2d^2 + d(d_c + d_R + n_h d_R) + 2 d_c n_h d_h$ | $d_c + d_R$ | $0.035\times$ ($576$ vals @ $d_c=512, d_R=64$) |
| **`MLA` (Q-latent $d_c'$)** | Latent $d_c$ | $d(d_c' + d_c + d_R) + d_c' n_h(d_h + d_R) + 2 d_c n_h d_h + n_h d_h d$ | $d_c + d_R$ | $0.035\times$ ($576$ vals @ $d_c=512, d_R=64$) |

Frontier 2025–2026 architectures slash KV memory further by **interleaving $O(1)$-state linear-attention or `Mamba-2` SSD blocks (Chapter 10) with periodic global full-attention blocks**.
Fast recurrent blocks compress prefix $1 \dots t$ into a fixed-size matrix state $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ via updates such as the **Gated Delta Rule** (`Gated DeltaNet`):

$$
\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1}\!\left(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\right) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t
$$

where data-dependent decay $\alpha_t \in (0, 1)$ forgets stale history while the generalized Householder delta erasure $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$—with $L_2$-normalized keys $\|\mathbf{k}_t\|_2 = 1$ and write gate $\beta_t \in (0, 1)$ ensuring spectral contraction $\|\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\|_2 \le 1$—overwrites targeted key slots cleanly.
Because any fixed-capacity matrix state $\mathbf{S}_t$ hits an information-theoretic associative recall ceiling on exact UUID or multi-document citation copying, frontier stacks interleave $3{:}1$ (`Qwen3-Next` `Gated DeltaNet` + `GQA`) or $7{:}1$ (`Jamba`, `Nemotron-H` `Mamba-2` SSD + `GQA`) recurrent-to-global layers—or alternate rolling local sliding-window KV caches (pinning the initial $4$ `<BOS>` **attention sink** tokens so spare softmax mass never collapses on eviction!) with periodic global layers (`Gemma-2/3`, `Llama-4` `iRoPE` + `NoPE`).

Complementing recurrent hybrids, **Trainable Dynamic Block-Sparse Attention** preserves exact full-context KV memory while routing each query $\mathbf{q}_t$ to only $K \ll L$ hardware-aligned KV blocks ($B_{\mathrm{blk}} \in \{64, 128\}$ tokens). **Native Sparse Attention (`NSA`)** and **Mixture of Block Attention (`MoBA`)** train coarse block-pooling gates, fine-grained top-$K$ block selection, and local sliding windows end-to-end from pretraining so attention heads specialize natively around sparse block layouts rather than degrading under post-hoc pruning. Pushing this co-design further, **`DeepSeek-V3.2` DeepSeek Sparse Attention (`DSA`)** pairs compressed `MLA` latents with a lightweight `FP8` **Lightning Indexer** that scores candidate history blocks via low-dimensional dot products before gathering top-$K$ latent rows—achieving sub-quadratic prefill *and* $O(K)$-bandwidth decode across $128\text{k}\text{--}1\text{M}$-token contexts without sacrificing needle-in-a-haystack recall.

### Worked Numerical Example 12.1 — 64-Layer 128k-Context KV-Cache Footprint Across Attention Stacks

A concrete sizing walkthrough across a $64$-layer ($N_{\mathrm{layers}} = 64$) decoder with $d = 8{,}192$ ($n_h = 64, d_h = 128$) serving one $L = 131{,}072$ ($128\text{k}$)-token `BF16` ($2\text{ B/val}$) session—plotted across context lengths from $4\text{k}$ to $128\text{k}$ in Figure 12.1—makes the hardware stakes unmistakable.
Standard **`MHA`** requires $4d^2 = 268.44\text{M}$ attention parameters/layer and caches $16{,}384 \times 2 = 32\text{ KiB/token/layer}$, consuming $64 \times 32\text{ KiB} \times 131{,}072 = 256.00\text{ GiB}$ of KV cache for *a single request*—exceeding three $80\text{ GiB}$ H100 GPUs before storing a single model weight!
Moving to **`GQA-8`** ($n_{kv} = 8$) trims attention parameters to $150.99\text{M}$/layer and cuts KV memory $8\times$ to $32.00\text{ GiB}$.
Adopting Q-compressed **`MLA`** ($d_c = 512, d_R = 64, d_c' = 1{,}536$) drops attention parameters to $111.67\text{M}$/layer while caching $576$ `BF16` values/token/layer—just $9.00\text{ GiB}$ across $128\text{k}$ tokens ($28.4\times$ smaller than `MHA` and $3.56\times$ smaller than `GQA-8`).
Finally, as Figure 12.1 illustrates, a **$7{:}1$ Hybrid `Mamba-2` / `Gated DeltaNet` + `GQA-8`** stack retains full `GQA-8` KV caches on only $8$ global layers ($32.00 / 8 = 4.00\text{ GiB}$) while storing fixed $64 \times 128 \times 128$ `BF16` matrix states ($2\text{ MiB/layer} \times 56 = 112\text{ MiB} \approx 0.11\text{ GiB}$, completely independent of $L$!) across its $56$ fast recurrent layers—requiring **$4.11\text{ GiB}$ total state** ($62.3\times$ smaller than `MHA`).

![Figure 12.1 — 64-Layer KV-Cache Footprint Across Modern Attention Stacks](../figures/fig12_kv_cache_scaling.svg)

## 12.3 Rotary Position Embeddings (RoPE) and YaRN Long-Context Scaling

Pure self-attention is permutation-equivariant (Chapter 11).
**Rotary Position Embedding (`RoPE`)** encodes absolute token index $m \in \mathbb{Z}_{\ge 0}$ by applying an orthogonal block-diagonal 2D rotation $\mathbf{R}_{\Theta, m} \in \mathbb{R}^{d_k \times d_k}$ across $d_k / 2$ complex coordinate planes $(x_{2j}, x_{2j+1}) \leftrightarrow x_{2j} + i x_{2j+1} \in \mathbb{C}$ with geometric frequencies $\theta_j = \theta_{\mathrm{base}}^{-2j / d_k}$ ($j = 0, \dots, d_k/2 - 1$, where $\theta_{\mathrm{base}} = 10{,}000$ in $4\text{k}$-context baselines or $\theta_{\mathrm{base}} \in [500{,}000,\, 10{,}000{,}000]$ in modern long-context models):

$$
\mathbf{R}_{\Theta, m}^{(j)} \begin{pmatrix} q_{2j} \\ q_{2j+1} \end{pmatrix} = \begin{pmatrix} \cos(m\theta_j) & -\sin(m\theta_j) \\ \sin(m\theta_j) & \cos(m\theta_j) \end{pmatrix} \begin{pmatrix} q_{2j} \\ q_{2j+1} \end{pmatrix}
$$

Because orthogonal planar rotations satisfy $(\mathbf{R}_{\Theta, m}^{(j)})^\top \mathbf{R}_{\Theta, n}^{(j)} = \mathbf{R}_{\Theta, n - m}^{(j)}$, query-key dot products depend **solely on relative offset $n - m$**:

$$
\left(\mathbf{R}_{\Theta, m}\mathbf{q}\right)^\top \left(\mathbf{R}_{\Theta, n}\mathbf{k}\right) = \mathbf{q}^\top \mathbf{R}_{\Theta, n - m}\mathbf{k} = \mathrm{Re}\!\left(\sum_{j=0}^{d_k/2 - 1} (q_{2j} + i q_{2j+1})(k_{2j} - i k_{2j+1}) e^{i(m - n)\theta_j}\right)
$$

Engineers converting checkpoints across ecosystems must guard against layout mismatches: Meta's native weights pair *adjacent* dimensions $(x_{2j}, x_{2j+1})$, whereas HuggingFace `Llama` checkpoints split *half-vectors* $(x_j, x_{j + d_k/2})$; mixing conventions without permuting $\mathbf{W}_Q, \mathbf{W}_K$ rows preserves valid tensor shapes while scrambling positional phase geometry.

Extrapolating a checkpoint trained at $L_{\mathrm{train}} = 4{,}096$ to $L_{\mathrm{ext}} = 131{,}072$ ($s = L_{\mathrm{ext}} / L_{\mathrm{train}} = 32$) rotates long-wavelength subspaces ($\lambda_j = 2\pi / \theta_j > L_{\mathrm{train}}$) into unseen angles.
Uniform **Position Interpolation (`PI`, $m' = m / s$)** bounds phases but compresses local adjacent-token angles by $32\times$, blurring fine syntax.
**NTK-Aware Base Scaling** scales $\theta_{\mathrm{base}}' = \theta_{\mathrm{base}} \cdot s^{d_k / (d_k - 2)}$, stretching low frequencies while preserving high-frequency resolution.
**`YaRN`** applies piecewise **NTK-by-parts** ramp interpolation (zero interpolation on short wavelengths $\lambda_j \ll L_{\mathrm{train}}$, linear interpolation on $\lambda_j \ge L_{\mathrm{train}}$, smooth ramp between) paired with logit temperature scaling $\frac{1}{\sqrt{t}} = 0.1\ln(s) + 1$ to counteract attention entropy dilution over $128\text{k}+$ windows.

## 12.4 Modern Decoder Block: Pre-RMSNorm, SwiGLU, and Loss-Free Sparse MoE

```mermaid
flowchart TD
    X0["Residual Stream x_l (B, L, d)"] --> RN1["Pre-RMSNorm"]
    RN1 --> QKV["Projections: W_q (n_h), W_k (n_kv), W_v (n_kv) or MLA Latents"]
    QKV --> ROPE["Per-Head QK-Norm + Rotary Position Embedding (RoPE, theta_base)"]
    ROPE --> ATTN["Causal GQA / FlashMLA or Interleaved Gated-DeltaNet / Mamba-2"]
    ATTN --> WO["Output Projection W_o"]
    WO --> RES1["Residual Add: h_l = x_l + W_o(Attn(RMSNorm(x_l)))"]
    X0 --> RES1
    RES1 --> RN2["Pre-RMSNorm"]
    RN2 --> FFN["SwiGLU FFN (8/3 d) or Loss-Free Top-k Sparse MoE + Shared Experts"]
    FFN --> RES2["Residual Add: x_{l+1} = h_l + FFN(RMSNorm(h_l))"]
    RES1 --> RES2
```

Modern feed-forward blocks replace the legacy two-matrix MLP ($8d_{\mathrm{model}}^2$ weights) with three-matrix gated **`SwiGLU`** ($\mathrm{Swish}_1(x) = \mathrm{SiLU}(x) = x\sigma(x)$):

$$
\mathrm{SwiGLU}(\mathbf{x}) = \left(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u\right)\mathbf{W}_d, \qquad \mathbf{W}_g, \mathbf{W}_u \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{ff}}},\;\; \mathbf{W}_d \in \mathbb{R}^{d_{\mathrm{ff}} \times d_{\mathrm{model}}}
$$

Sizing $d_{\mathrm{ff}} = \frac{8}{3}d_{\mathrm{model}}$ (rounded to a multiple of $256$ for Tensor Core tile efficiency) preserves the exact $3 d_{\mathrm{model}} \cdot \frac{8}{3}d_{\mathrm{model}} = 8d_{\mathrm{model}}^2$ parameter and FLOP budget while improving perplexity.

**Sparse Mixture-of-Experts (`MoE`)** decouples parameter capacity from per-token FLOPs by combining $N_s$ always-active **shared experts** with $E$ fine-grained **routed experts**, activating only the top-$k$ routed experts per token ($k \ll E$, e.g., $N_s = 1, k = 8, E = 256$ in `DeepSeek-V3`: $671\text{B}$ total / $37\text{B}$ active parameters):

$$
\mathbf{y}_{\mathrm{MoE}}(\mathbf{x}) = \sum_{s=1}^{N_s} \mathrm{FFN}_s^{\mathrm{shared}}(\mathbf{x}) + \sum_{i \in \mathrm{TopK}(\mathbf{s}(\mathbf{x}), k)} g_i(\mathbf{x}) \,\mathrm{FFN}_i(\mathbf{x})
$$

Unregularized routers suffer positive-feedback **expert collapse**.
Classical `Switch` / `Mixtral` blocks add a differentiable auxiliary loss across $B L$ tokens, normalizing dispatch fraction $f_i$ by $\frac{1}{k B L}$ so $\sum_{i=1}^{E} f_i = 1$ for general top-$k \ge 1$:

$$
\mathcal{L}_{\mathrm{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i, \qquad f_i = \frac{1}{k B L}\sum_{t=1}^{B L} \mathbb{1}\!\left\{i \in \mathrm{TopK}(\mathbf{x}_t)\right\}, \qquad P_i = \frac{1}{B L}\sum_{t=1}^{B L} p_i(\mathbf{x}_t)
$$

Uniform routing ($f_i = P_i = 1/E$) attains the global minimum $\mathcal{L}_{\mathrm{aux}} = \alpha$, yet large $\alpha$ creates gradient interference against language modeling.
**`DeepSeek-V3` Auxiliary-Loss-Free Routing** removes this trade-off by adding a non-differentiable dynamic bias $b_i$ *exclusively* inside top-$k$ index selection $\mathrm{TopK}(s_i + b_i)$ while computing gating weights $g_i$ from clean affinities $s_i$, updating $b_i \leftarrow b_i \mp \gamma$ after each step for overloaded or underloaded experts without polluting LM gradients.

## 12.5 Reference Implementation: Modern GQA Decoder Block and Loss-Free MoE Router

Listing 12.1 implements a complete Pre-`RMSNorm` + `RoPE` + native `enable_gqa` `DecoderBlock` alongside an `FP32`-guarded `LossFreeMoERouter` whose `forward()` remains strictly side-effect-free for activation checkpointing while exposing `@torch.no_grad() update_expert_biases()` once per optimizer step.

### Listing 12.1 — Pre-RMSNorm, RoPE, Native GQA Decoder Block, and Loss-Free MoE Router

```python
# Listing 12.1: Pre-RMSNorm + RoPE + Native GQA Decoder Block and Loss-Free MoE Router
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


class LossFreeMoERouter(nn.Module):
    """FP32-precision top-k router with checkpoint-safe loss-free dynamic load-balancing biases."""

    def __init__(self, dim: int, num_experts: int = 64, top_k: int = 4, bias_lr: float = 1e-3) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.bias_lr = bias_lr
        self.gate = nn.Linear(dim, num_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32))

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        # Side-effect-free forward preserves identical routing under activation checkpointing
        scores = torch.sigmoid(F.linear(x.float(), self.gate.weight.float()))
        topk_idx = torch.topk(scores + self.expert_bias, k=self.top_k, dim=-1).indices
        raw_weights = scores.gather(dim=-1, index=topk_idx)
        norm_weights = (raw_weights / raw_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)).to(x.dtype)
        counts = torch.bincount(topk_idx.detach().reshape(-1), minlength=self.num_experts).to(torch.float32)
        return norm_weights, topk_idx, counts

    @torch.no_grad()
    def update_expert_biases(self, expert_counts: Tensor) -> None:
        """Call once per optimizer step (after optional DP/EP all_reduce on expert_counts)."""
        counts = expert_counts.to(device=self.expert_bias.device, dtype=torch.float32)
        target = counts.mean()
        self.expert_bias.add_(self.bias_lr * torch.sign(target - counts))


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

        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=True,
            enable_gqa=(self.n_kv_heads != self.n_heads),
        )
        x = x + self.wo(out.transpose(1, 2).contiguous().view(b, seq_len, -1))
        return x + self.ffn(self.ffn_norm(x))


if __name__ == "__main__":
    torch.manual_seed(0)
    x_in = torch.randn(2, 16, 128)
    freqs = build_rope_cache(max_seq_len=32, head_dim=16)
    block = DecoderBlock(dim=128, n_heads=8, n_kv_heads=2)
    y_out = block(x_in, freqs)
    assert y_out.shape == x_in.shape and torch.isfinite(y_out).all()

    router = LossFreeMoERouter(dim=128, num_experts=8, top_k=2, bias_lr=1e-2)
    w1, idx1, counts1 = router(x_in)
    w2, idx2, _ = router(x_in)  # Re-running forward without step update is bit-identical
    assert torch.equal(idx1, idx2) and torch.allclose(w1.sum(dim=-1), torch.ones(2, 16), atol=1e-5)
    router.update_expert_biases(counts1)
    assert torch.all(router.expert_bias[counts1 > counts1.mean()] < 0.0)
```

> **Production Postmortem — Absorbing MLA Projections During Prefill and MoE Expert Collapse:** Two severe production incidents highlight why attention fusion scope and router precision demand explicit systems guards. First, an inference kernel team porting an `MLA` checkpoint (`d_h = 128, d_c = 512, d_R = 64`) applied decode-style matrix absorption ($\tilde{\mathbf{q}}_{t,i} = \mathbf{q}_{t,i}^C (\mathbf{W}_i^{UK})^\top \in \mathbb{R}^{512}$) across both prefill and decode paths. Single-token decode (`TPOT`) hit expected HBM speeds, yet $64\text{k}$-token prompt prefill (`TTFT`) regressed by $3.4\times$: widening per-head inner products from $d_h + d_R = 192$ to $d_c + d_R = 576$ tripled quadratic $O(L^2)$ Tensor Core FLOPs during compute-bound prefill! Materializing uncompressed width-$d_h$ per-head keys and values during prefill (`L_q > 1`) while confining absorbed `MQA` strictly to decode (`L_q = 1`) eliminated the regression immediately. Second, during `FP8` pretraining of a $64$-expert top-$4$ `MoE`, quantizing router projection $\mathbf{W}_{\mathrm{router}}$ to `FP8` while omitting the $\frac{1}{k}$ normalization in $f_i$ starved $59$ of $64$ experts within $1{,}800$ steps, stalling `All-to-All` synchronization $4.1\times$ on the $5$ overloaded ranks; enforcing `FP32` router logits and migrating to auxiliary-loss-free bias updates held expert load imbalance below $2.5\%$ across multi-trillion-token runs.

## Key Engineering Takeaways

1. **Architect around HBM KV bytes rather than raw parameter counts:** Replace `MHA` with `GQA-8`, low-rank `MLA` ($d_c + d_R$), dynamic block-sparse attention (`NSA`/`MoBA`/`DSA`), or $3{:}1$-to-$7{:}1$ interleaved `Gated DeltaNet` / `Mamba-2` + Global `GQA` hybrids to shrink $128\text{k}$-context session state from $256\text{ GiB}$ down to $4\text{--}9\text{ GiB}$.
2. **Decouple prefill FLOP optimality from decode HBM optimality in `MLA`:** Materialize uncompressed width-$d_h$ per-head $\mathbf{K}, \mathbf{V}$ during compute-bound prefill, and switch to matrix-absorbed latent `MQA` over $\mathbf{c}_t^{KV}$ exclusively during bandwidth-bound token decoding.
3. **Protect `RoPE` phase spectra and coordinate layouts:** Pair elevated-$\theta_{\mathrm{base}}$ `RoPE` with `QK-Norm` and `YaRN` piecewise ramp scaling for $128\text{k}\text{--}1\text{M}$ extrapolation, and permute $\mathbf{W}_Q, \mathbf{W}_K$ rows whenever bridging interleaved and split-half checkpoint layouts.
4. **Balance Sparse `MoE` dispatch without gradient or checkpointing interference:** Keep router projections in `FP32`, update auxiliary-loss-free selection biases $b_i$ outside `forward()` once per optimizer step so activation checkpointing stays deterministic, and serve with dropless grouped `GEMM`s to eliminate cross-request token dropping.

Having dissected the internal mechanics of a modern decoder layer, Chapter 13 scales outward to the pretraining factory: byte-level subword tokenization, Multi-Token Prediction, multi-trillion-token data curation, Chinchilla versus inference-optimal scaling laws, `FlashAttention-3` online-softmax kernels, and 5D distributed cluster parallelism.

## Exercises

**Exercise 12.1 (Exact MLA Parameter Budget and Prefill-vs-Decode FLOP Crossover):** Consider an `MLA` layer with model width $d = 7{,}168$, $n_h = 128$ heads, per-head width $d_h = 128$ (note $n_h d_h = 16{,}384 > d$, matching `DeepSeek-V3`), KV latent width $d_c = 512$, Q latent width $d_c' = 1{,}536$, and decoupled rotary width $d_R = 64$. (a) Compute the exact per-layer attention projection parameter count using $d(d_c' + d_c + d_R) + d_c' n_h(d_h + d_R) + 2 d_c n_h d_h + n_h d_h d$, and calculate the `BF16` KV-cache memory reduction ratio relative to standard `MHA` with $n_h = 128, d_h = 128$. (b) For a prompt prefill of length $L = 32{,}768$, compute causal attention score-plus-value `GEMM` FLOPs ($\approx n_h L^2 (d_{\mathrm{eff}}^{\mathrm{score}} + d_{\mathrm{eff}}^{\mathrm{val}})$ counting $2$ FLOPs/MAC across the $L^2 / 2$ causal lower triangle) under uncompressed prefill ($d_{\mathrm{eff}}^{\mathrm{score}} = d_h + d_R$, $d_{\mathrm{eff}}^{\mathrm{val}} = d_h$) versus naively absorbed `MQA` prefill ($d_{\mathrm{eff}}^{\mathrm{score}} = d_c + d_R$, $d_{\mathrm{eff}}^{\mathrm{val}} = d_c$), quantifying the exact FLOP penalty in TFLOPs.

**Exercise 12.2 (RoPE Relative-Offset Orthogonality and Split-Half Permutation):** Let $\mathbf{R}_{\Theta, m} = \mathrm{blkdiag}(\mathbf{R}_{\Theta, m}^{(0)}, \dots, \mathbf{R}_{\Theta, m}^{(d_k/2 - 1)}) \in \mathbb{R}^{d_k \times d_k}$ denote the interleaved `RoPE` operator. (a) Prove directly from $2 \times 2$ trigonometric angle-difference identities that $(\mathbf{R}_{\Theta, m})^\top \mathbf{R}_{\Theta, n} = \mathbf{R}_{\Theta, n - m}$ and $\|\mathbf{R}_{\Theta, m}\mathbf{q}\|_2 = \|\mathbf{q}\|_2$ for all $m, n \in \mathbb{Z}$. (b) Specify the exact $d_k \times d_k$ permutation matrix $\boldsymbol{\Pi}$ mapping Meta's interleaved coordinate ordering $[x_0, x_1, x_2, x_3, \dots, x_{d_k-2}, x_{d_k-1}]^\top$ to HuggingFace's split-half ordering $[x_0, x_2, \dots, x_{d_k-2}, x_1, x_3, \dots, x_{d_k-1}]^\top$, and derive how per-head query projection matrix $\mathbf{W}_Q \in \mathbb{R}^{d_k \times d}$ transforms under $\boldsymbol{\Pi}$ so both runtimes produce bit-identical attention logits.

**Exercise 12.3 (Top-k Sparse MoE Load-Balancing Global Minimum):** Consider the normalized top-$k$ auxiliary load-balancing objective $\mathcal{L}_{\mathrm{aux}} = \alpha E \sum_{i=1}^{E} f_i P_i$ over $E$ routed experts, where $\sum_{i=1}^{E} f_i = 1$ ($f_i \ge 0$) and $\sum_{i=1}^{E} P_i = 1$ ($P_i \ge 0$). (a) Under smooth surrogate relaxation $f_i = P_i$, solve $\min_{\mathbf{P} \in \Delta^{E-1}} \alpha E \sum_{i=1}^{E} P_i^2$ via Lagrange multipliers to prove that uniform routing $P_i^* = 1/E$ achieves the unique global minimum $\mathcal{L}_{\mathrm{aux}}^* = \alpha$, whereas single-expert collapse ($P_1 = 1, P_{i>1} = 0$) incurs $\mathcal{L}_{\mathrm{aux}} = \alpha E$. (b) Show why omitting the $\frac{1}{k}$ normalization factor in $f_i$ implicitly multiplies the auxiliary loss and its router gradient by $k\times$ when scaling from top-$1$ (`Switch`) to top-$8$ (`DeepSeek-V3`) routing.
