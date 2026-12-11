# Chapter 9: Residual Highways, Normalization, Low-Precision Arithmetic, and Kernel Fusion

At step $14{,}200$ of a 64-GPU mixed-precision language-model training run—thirty-eight hours and \$28,000 of compute after a clean Step-0 launch—training loss abruptly prints `NaN`, corrupting every master parameter buffer on the cluster. Replaying the checkpoint twenty steps prior reveals no corrupt input tokens; instead, hidden trunk activations drifted past magnitude $400$ across sixty-four layers, unnormalized query-key dot products climbed past $90.0$ until attention softmaxes saturated into zero-gradient argmaxes, and a single squared-norm reduction inside a custom normalization wrapper overflowed reduced-precision dynamic range. Variance-preserving initialization and adaptive preconditioners (Chapter 8) guarantee healthy signal geometry only at Step 0; sustaining stable optimization across hundreds of layers at full Tensor Core throughput requires **additive residual highways**, **scale-invariant normalization with deterministic logit ceilings**, **dynamic-range-aware `BF16`/`FP8` mixed precision**, and **compiler-fused SRAM kernels**.

## 9.1 Descending Jacobian Chains and Residual Identity Highways

Consider an unbranched $L$-layer feed-forward composition $\mathbf{x}_{l+1} = \mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l)$ for $l = 0, \dots, L - 1$. Differentiating a terminal scalar objective $\mathcal{L}(\mathbf{x}_L)$ back to an upstream representation $\mathbf{x}_l$ multiplies $L - l$ non-commutative layer Jacobians $\mathbf{J}_k(\mathbf{x}_k) = \frac{\partial \mathbf{x}_{k+1}}{\partial \mathbf{x}_k} \in \mathbb{R}^{d \times d}$—written equivalently in the column-gradient VJP convention of Chapters 1 and 8 or as a strictly descending row-derivative chain:

$$
\nabla_{\mathbf{x}_l}\mathcal{L} = \mathbf{J}_l(\mathbf{x}_l)^\top \mathbf{J}_{l+1}(\mathbf{x}_{l+1})^\top \cdots \mathbf{J}_{L-1}(\mathbf{x}_{L-1})^\top \nabla_{\mathbf{x}_L}\mathcal{L} \;\Longleftrightarrow\; \frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \mathbf{J}_{L-1}(\mathbf{x}_{L-1}) \mathbf{J}_{L-2}(\mathbf{x}_{L-2}) \cdots \mathbf{J}_l(\mathbf{x}_l)
$$

Unbranched multiplicative matrix chains suffer three spectral pathologies as depth $L - l$ grows. First, whenever layer spectral norms satisfy $\|\mathbf{J}_k\|_2 \le 1 - \delta < 1$, submultiplicativity forces $\|\mathbf{J}_{L-1}\cdots\mathbf{J}_l\|_2 \le (1 - \delta)^{L-l} \to 0$ (**vanishing gradients**), freezing early feature extractors while upper layers memorize noise. Second, if aligned singular subspaces satisfy $\sigma_{\min}(\mathbf{J}_k) \ge 1 + \delta > 1$, adjoint norms diverge exponentially as $(1 + \delta)^{L-l} \to \infty$ (**exploding gradients**), driving single-step cliff overshoots into `NaN` territory. Third, even when mean squared singular values equal unity ($\frac{1}{d}\mathbb{E}[\|\mathbf{J}_k\|_F^2] = 1$), products of non-orthogonal random matrices lose **dynamical isometry**, concentrating gradient energy onto a rank-$1$ dominant singular vector while $d - 1$ orthogonal directions decay toward zero.

**Residual Connections** (He et al., 2016) eliminate multiplicative depth fragility structurally by reparameterizing each block to learn a perturbation $\mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l)$ added to an untouched **identity skip path**:

$$
\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l) \quad \Longrightarrow \quad \mathbf{x}_L = \mathbf{x}_l + \sum_{k=l}^{L-1} \mathcal{F}_k(\mathbf{x}_k; \boldsymbol{\theta}_k)
$$

Applying the VJP chain rule converts the fragile matrix product into an **additive identity gradient highway**:

$$
\nabla_{\mathbf{x}_l}\mathcal{L} = \left(\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l}\right)^\top \nabla_{\mathbf{x}_L}\mathcal{L} = \left(\mathbf{I} + \sum_{k=l}^{L-1} \left(\frac{\partial \mathcal{F}_k(\mathbf{x}_k; \boldsymbol{\theta}_k)}{\partial \mathbf{x}_l}\right)^\top\right) \nabla_{\mathbf{x}_L}\mathcal{L}
$$

The leading identity operator $\mathbf{I}$ routes $\nabla_{\mathbf{x}_L}\mathcal{L}$ directly to every shallow layer $l$ with unit gain—independent of total depth $L$ and regardless of how small individual branch Jacobians $\partial \mathcal{F}_k / \partial \mathbf{x}_l$ start near initialization—preventing structural gradient vanishing unless the summed branch derivatives actively cancel $-\mathbf{I}$.

## 9.2 Scale-Invariant Normalization, RMSNorm, and Exact QK-Norm Bounds

Normalization operators project intermediate tensors onto a zero-mean or unit-root-mean-square manifold prior to learnable elementwise gain vectors. Beyond controlling activation magnitude, normalizing a linear projection $\mathrm{Norm}(\mathbf{W}\mathbf{x})$ induces **zero-degree scale invariance** with respect to positive scalar rescaling: $\mathrm{Norm}(c\mathbf{W}\mathbf{x}) = \mathrm{Norm}(\mathbf{W}\mathbf{x})$ for all $c > 0$. By Euler's homogeneous function theorem, the parameter gradient is strictly orthogonal to $\mathbf{W}$ ($\langle \nabla_{\mathbf{W}}\mathcal{L}, \mathbf{W}\rangle = 0$, preventing gradient steps from radially shrinking $\|\mathbf{W}\|_F$) and scales inversely with weight norm:

$$
\left\|\nabla_{\mathbf{W}} \mathcal{L}\big(\mathrm{Norm}(\mathbf{W}\mathbf{x})\big)\right\|_F = \frac{1}{\|\mathbf{W}\|_F} \left\|\nabla_{\widehat{\mathbf{W}}} \mathcal{L}\big(\mathrm{Norm}(\widehat{\mathbf{W}}\mathbf{x})\big)\right\|_F, \qquad \widehat{\mathbf{W}} = \frac{\mathbf{W}}{\|\mathbf{W}\|_F}
$$

This $1 / \|\mathbf{W}\|_F$ damping acts as an intrinsic step-size auto-regulator—explaining why decoupled weight decay (`AdamW`, Chapter 8) is essential on normalized weights to prevent $\|\mathbf{W}\|_F$ from growing monotonically and silently annealing the effective angular learning rate toward zero. Across vision feature maps of shape $(N, C, H, W)$ and sequence tensors of shape $(N, L, D)$, normalization families differ fundamentally by reduction axis:

| Operator | Reduction Axes (4D Vision / 3D Seq) | Normalization Formula | Batch-Size Invariant? | Train / Eval Parity? | Primary Domain & Operational Trade-Off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BatchNorm** | $(N, H, W)$ per channel $c$ | $\frac{a - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}\gamma_c + \beta_c$ | **No** (degrades for $N \le 4$) | **No** (live batch vs. frozen EMA stats) | Large-batch supervised CNNs; breaks autoregressive KV caching & leaks across contrastive pairs. |
| **LayerNorm** | $(C, H, W)$ or $(D)$ per token $(n, l)$ | $\frac{\mathbf{a} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \mathbf{g} + \mathbf{b}$ | **Yes** | **Yes** (purely per-token deterministic) | Classic Transformers (`BERT`, `ViT`), `ConvNeXt`. |
| **RMSNorm** | $(D)$ per token $(n, l)$ | $\frac{\mathbf{a}}{\sqrt{\frac{1}{d}\sum_{j=1}^d a_j^2 + \epsilon}} \odot \mathbf{g}$ | **Yes** | **Yes** (single reduction; no mean or bias) | Frontier LLMs (`Llama`, `Qwen`, `Gemma`, `DeepSeek`); $7\%\text{--}15\%$ faster SRAM kernel than LN. |
| **GroupNorm** | $(C/G, H, W)$ per sample $n$, group $g$ | Mean/var within $G$ channel groups | **Yes** | **Yes** | Small-batch detection, 3D medical volumes, Diffusion U-Nets. |

**BatchNorm** suffers two production traps absent from per-token norms: `model.train()` normalizes over live mini-batch statistics $(\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2)$ whereas `model.eval()` freezes lagged exponential moving averages $(\hat{\mu}_{\mathrm{EMA}}, \hat{\sigma}_{\mathrm{EMA}}^2)$ (collapsing accuracy under domain shift or accidental `train()`-mode batch-$1$ serving), and cross-sample reduction leaks intra-batch statistics across contrastive `SimCLR` views or causal sequence positions. **RMSNorm** (Zhang & Sennrich, 2019) drops `LayerNorm`'s mean subtraction $\mu$ and additive bias $\mathbf{b}$, normalizing solely by root-mean-square energy $\sqrt{\frac{1}{d}\sum_{j=1}^d a_j^2 + \epsilon}$ to eliminate one full SRAM reduction pass per call without degrading perplexity.

Where normalization sits relative to the residual stream governs deep stability. **Post-Norm** ($\mathbf{x}_{l+1} = \mathrm{Norm}(\mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l))$) normalizes directly *on* the trunk, dividing the identity skip gradient by $\sqrt{1 + \mathrm{Var}(\mathcal{F}_l) / \mathrm{Var}(\mathbf{x}_l)} > 1$ at every block and forcing $24+$-layer Transformers to diverge without delicate warmup. **Pre-Norm** ($\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\mathrm{Norm}(\mathbf{x}_l))$, terminated by a final trunk $\mathrm{Norm}(\mathbf{x}_L)$ before the readout head) preserves an unbroken unit-gain highway from Layer $L$ to Layer $1$; because $2L$ sub-block outputs accumulate additively along the unnormalized trunk ($\mathrm{Var}(\mathbf{x}_L) \approx \mathrm{Var}(\mathbf{x}_0) + \sum_{k=1}^{2L}\mathrm{Var}(\mathcal{F}_k)$), scaling each sub-block's output matrix ($\mathbf{W}_O, \mathbf{W}_d$) at initialization by $1 / \sqrt{2L}$ keeps trunk variance $O(1)$.

Even under Pre-Norm, large widths or multimodal vision-language spikes cause query-key inner products $\mathbf{q}^\top \mathbf{k}$ to drift upward until attention softmaxes collapse into one-hot argmaxes with vanishing Jacobian (**attention entropy collapse**). Applying per-head **QK-Norm** (`RMSNorm` separately on $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ prior to Rotary Position Embeddings `RoPE`; Chapter 12) writes $\mathrm{RMSNorm}(\mathbf{q}) = \sqrt{d_k}(\hat{\mathbf{q}} \odot \mathbf{g}_q)$ where $\|\hat{\mathbf{q}}\|_2 = \frac{\|\mathbf{q}\|_2}{\sqrt{\|\mathbf{q}\|_2^2 + d_k \epsilon}} \le 1$, so $\|\mathrm{RMSNorm}(\mathbf{q})\|_2 \le \sqrt{d_k}\|\mathbf{g}_q\|_\infty$. Because orthogonal `RoPE` rotations $\mathbf{R}_m, \mathbf{R}_n \in O(d_k)$ preserve Euclidean norms identically, Cauchy-Schwarz enforces a deterministic pre-softmax logit ceiling independent of hidden activation magnitude:

$$
\frac{\big(\mathbf{R}_m \mathrm{RMSNorm}(\mathbf{q})\big)^\top \big(\mathbf{R}_n \mathrm{RMSNorm}(\mathbf{k})\big)}{\sqrt{d_k}} \le \sqrt{d_k}\,\|\mathbf{g}_q\|_\infty \|\mathbf{g}_k\|_\infty
$$

(tightening without `RoPE` to $\le \sqrt{d_k}\|\mathbf{g}_q \odot \mathbf{g}_k\|_\infty$, and bounding logits strictly by $\sqrt{d_k}$ at unit gains $\mathbf{g}_q = \mathbf{g}_k = \mathbf{1}$), unlocking $2\times\text{--}3\times$ higher peak learning rates in `ViT-22B` and `Gemma` architectures.

### Regularization, Stochastic Depth, and Direction-Preserving Global Clipping

Whereas trillions-token single-epoch LLM pretraining operates in an underfitting regime where dropout wastes effective capacity, multi-epoch fine-tuning and vision backbones combine four complementary regularizers. **Inverted Dropout** masks individual activations with probability $p$ and rescales surviving units by $(1 - p)^{-1}$ during training so test-time expectations require zero scaling. **Stochastic Depth (`DropPath`)** drops entire residual branches per sample—computing $\mathbf{x}_{l+1} = \mathbf{x}_l + \frac{b_l}{1 - p_l}\mathcal{F}_l(\mathbf{x}_l)$ with $b_l \sim \mathrm{Bernoulli}(1 - p_l)$ and linearly increasing drop rate $p_l = \frac{l}{L}p_{\max}$—training an implicit ensemble of variable-depth sub-networks. **Label Smoothing** softens hard one-hot targets $y_k \in \{0, 1\}$ to $(1 - \varepsilon)y_k + \varepsilon / K$ ($\varepsilon = 0.1$) to curb unbounded logit growth and improve calibration, paired in vision with convex input-target blending (`Mixup`) and patch pasting (`CutMix`). Finally, to guard against high-curvature loss cliffs without rotating the true gradient vector (as naive elementwise clamping does), **Global $L_2$ Gradient Clipping** computes the joint Euclidean norm across *all* trainable parameters $\|\mathbf{g}\|_2 = \sqrt{\sum_p \|\nabla_p \mathcal{L}\|_2^2}$ and rescales uniformly whenever $\|\mathbf{g}\|_2 > \tau$ (conventionally $\tau = 1.0$):

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\!\left(1,\; \frac{\tau}{\|\mathbf{g}\|_2 + 10^{-6}}\right)
$$

## 9.3 Low-Precision Arithmetic (`FP16`, `BF16`, `FP8`) and Triton Kernel Fusion

Modern GPU and TPU Tensor Cores achieve $16\times$ to $32\times$ higher matrix throughput than IEEE `FP32` by trading mantissa precision and exponent range across specialized reduced-precision formats:

| Format | Bit Layout (`Sign / Exp / Mantissa`) | Normal Dynamic Range | Machine $\epsilon$ ($\mathrm{ulp}(1.0)$) | Tensor Core Speedup | Mandatory Numerical Safeguard & Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`FP32`** | `1 / 8 / 23` ($32$-bit) | $1.18 \times 10^{-38} \to 3.40 \times 10^{38}$ | $1.19 \times 10^{-7}$ | $1\times$ (`TF32` $\approx 8\times$) | Master weights, `AdamW` moments (`m`, `v`), `RMSNorm`/softmax/loss reductions. |
| **`FP16`** | `1 / 5 / 10` ($16$-bit) | $6.10 \times 10^{-5} \to 6.55 \times 10^{4}$ | $9.77 \times 10^{-4}$ | $16\times$ vs. IEEE `FP32` | 5-bit exponent underflows grads $< 6 \times 10^{-5}$ & overflows $> 65504$; **requires `GradScaler`**. |
| **`BF16`** | `1 / 8 / 7` ($16$-bit) | $1.18 \times 10^{-38} \to 3.39 \times 10^{38}$ | $7.81 \times 10^{-3}$ | $16\times$ vs. IEEE `FP32` | **Matches `FP32` 8-bit exponent range**—zero loss scaling! Requires `FP32` master weights. |
| **`FP8 E4M3`** | `1 / 4 / 3` ($8$-bit) | $1.56 \times 10^{-2} \to 448$ | $1.25 \times 10^{-1}$ | $32\times$ (Hopper/Blackwell) | Finer 3-bit mantissa for **forward** weights & activations via per-tile/block scaling. |
| **`FP8 E5M2`** | `1 / 5 / 2` ($8$-bit) | $6.10 \times 10^{-5} \to 5.73 \times 10^{4}$ | $2.50 \times 10^{-1}$ | $32\times$ (Hopper/Blackwell) | Wider 5-bit exponent dynamic range for **backward** activation and weight gradients. |

Figure 9.1 maps normal dynamic range against mantissa spacing $\mathrm{ulp}(1.0)$ across these five numeric types, illustrating why `BF16` matches `FP32`'s exponent span while requiring `FP32` master weights to absorb fine gradient updates.

![Figure 9.1 — Dynamic Range vs. Mantissa Resolution Across Floating-Point Formats](../figures/fig09_precision_ranges.svg)

### Worked Numerical Example 9.1 — Exponent Overflow vs. Mantissa Stagnation vs. Tile Scaling

Three concrete bit-level calculations explain every mixed-precision rule in modern training stacks:
1. **`FP16` Reduction Overflow (`1/5/10`, max normal $65{,}504$):** Inside `RMSNorm` across hidden width $d = 4{,}096$ where channels hover near moderate magnitude $a_j = 16.0$, the unscaled sum of squares $\sum_{j=1}^{4096} a_j^2 = 4{,}096 \times 256 = 1{,}048{,}576$ exceeds `65,504` by $16\times$, overflowing `FP16` straight to `Inf` and turning `a * rsqrt(Inf)` or `Inf / Inf` into `NaN` (while over half of early backward gradient elements fall below `FP16`'s minimum normal $2^{-14} \approx 6.10 \times 10^{-5}$ unless multiplied by dynamic loss scale $S = 2^{16}$). Accumulating `x.float().pow(2).mean()` in `FP32` (`max` $3.40 \times 10^{38}$) eliminates reduction overflow completely.
2. **`BF16` Master-Weight Stagnation (`1/8/7`):** `BF16` retains `FP32`'s full 8-bit exponent bias ($127$)—eliminating `GradScaler`—at the cost of only $M = 7$ mantissa bits, giving spacing $\mathrm{ulp}(1.5) = 2^{-7} = 7.8125 \times 10^{-3}$ across $[1.0, 2.0)$ and a round-to-nearest-even deadband of $\frac{1}{2}\mathrm{ulp} = 2^{-8} \approx 3.906 \times 10^{-3}$. Applying an `AdamW` step $\Delta w = -3.0 \times 10^{-4}$ directly to a `BF16` weight $w = 1.5$ satisfies $|\Delta w| < 3.906 \times 10^{-3}$, rounding `BF16(1.5 - 0.0003)` identically back to `1.5` (**complete parameter stagnation**). Storing master weights in `FP32` ($\mathrm{ulp}(1.5) = 2^{-23} \approx 1.19 \times 10^{-7}$) integrates small updates losslessly across steps before casting down to `BF16` or `FP8` for Tensor Core `GEMM`s.
3. **`FP8 E4M3` Tile Scaling (`1/4/3`, max finite normal $448$):** Because `E4M3` (exponent bias $7$) reserves no IEEE `Inf` bit pattern and uses only `S.1111.111_2` for `NaN`, its maximum finite value at exponent `1111_2` ($15 - 7 = 8$) and mantissa `110_2` ($6 / 8$) equals $(1 + \frac{6}{8}) \times 2^8 = 1.75 \times 256 = \mathbf{448}$. Quantizing a $128 \times 128$ activation tile whose peak absmax is $28.0$ multiplies the tile in SRAM by `FP32` scale factor $s_{\mathrm{tile}} = 448 / 28.0 = 16.0$ before rounding to `E4M3` and dividing out $s_{\mathrm{tile}}$ inside the `FP32` Tensor Core accumulator epilogue, while backward gradients use `E5M2` (`max` $57{,}344$) to absorb wider adjoint dynamic range.

Hardware throughput hinges equally on memory movement. An `H100` or `B200` accelerator retires $1{,}000\text{--}2{,}250\text{ TFLOPS}$ of `BF16` Tensor Core matrix compute against $3.35\text{--}8.0\text{ TB/s}$ of off-chip HBM bandwidth—an arithmetic-intensity ridge above $250\text{ FLOPs/byte}$ (Chapter 16). While large dense `GEMM`s sit comfortably in the compute-bound regime, pointwise normalization, rotary position, and activation chains (`RMSNorm`, `SwiGLU`, `RoPE`, residual dropout) execute fewer than $5\text{ FLOPs/byte}$. In eager execution, PyTorch launches a separate CUDA kernel for every elementary operation, materializing and reloading full activation tensors across HBM at each step.

**`torch.compile`** eliminates these redundant HBM round-trips through a three-stage compiler stack:

1. **`TorchDynamo`** intercepts Python frame evaluation at the bytecode level to capture straight-line FX computation graphs safely around arbitrary user code.
2. **`AOTAutograd`** traces joint forward-and-backward VJP graphs ahead of time, deciding automatically whether to cache intermediate primals in HBM or recompute inexpensive pointwise ops on the fly during `.backward()`.
3. **`TorchInductor`** lowers the joint ATen IR into fused **Triton** SRAM kernels—streaming an activation tile once from HBM into on-chip registers and shared SRAM, executing an entire `FP32`-accumulated `RMSNorm` or `SwiGLU` + residual add in registers, and writing a single `BF16` output tensor back to HBM ($1.4\times\text{--}2.2\times$ end-to-end throughput gain).

For any remaining `FP32` matrix multiplications outside `autocast`, enabling TensorFloat-32 (`TF32`, `1 / 8 / 10` bit layout delivering $\sim 8\times$ IEEE `FP32` throughput) via `torch.set_float32_matmul_precision("high")` removes inadvertent single-precision bottlenecks. Production pipelines audit unwanted **graph breaks**—triggered by data-dependent host-device synchronizations (`if x.item() > 0:`, `print(x)`, `.cpu()`) or opaque C extensions—via `TORCH_LOGS="graph_breaks"`, and pad or bucket variable sequence lengths to multiples of $64$ or $128$ tokens to prevent dynamic-shape Triton recompilation stalls.

## 9.4 Systematic Debugging Playbook and Automated `NaN` Triage

Before launching a multi-day hyperparameter sweep or scaling across nodes, execute a strict four-stage verification protocol. First, verify the **Step-0 Analytic Loss**: on uniform untrained logits over $K$ classes, cross-entropy must open at $\ln K$ ($\ln 10 \approx 2.30$ for 10-way classification; $\ln 128256 \approx 11.76$ for a $128\text{k}$-vocabulary LLM); opening at $35.0$ immediately exposes mis-scaled readout projections or broken input normalization. Second, run an **Overfit 1 Mini-Batch Diagnostic**: slice $B = 4\text{--}8$ fixed examples, disable dropout, weight decay, and data augmentation, and verify that training loss drops below $10^{-3}$ within $200\text{--}300$ steps. Failure isolates a deterministic bug—detached VJP tensors, off-by-one causal label shifting, masked-out targets, or silent broadcasting (`(B, 1) - (B,)` expanding to `(B, B)`). Third, track five quantitative telemetry invariants every $10\text{--}50$ training steps:

| Telemetry Signal | Healthy Operating Band | Red-Flag Pathology | Root Cause & Immediate Remediation |
| :--- | :--- | :--- | :--- |
| **Step-0 Cross-Entropy** | $\ln K \pm 0.15$ | $> 2 \ln K$ or `NaN` | Output head variance too wide; zero/scale readout & check target IDs. |
| **1-Batch Overfit Floor** | $< 10^{-3}$ in $\le 300$ steps | Plateaus near $\ln K$ or $> 0.5$ | Detached VJP graph, wrong causal shift, or silent `(B, B)` broadcast. |
| **Pre-Clip Global $\|\mathbf{g}\|_2$** | $0.05\text{--}0.80$ (steady decay) | Repeated spikes $> 5.0\text{--}20.0$ | Outlier batches or excessive LR; enforce `clip_grad_norm_(1.0)` & `beta2=0.95`. |
| **Update-to-Weight Ratio** | $\eta\|\Delta\mathbf{W}_l\|_F / \|\mathbf{W}_l\|_F \in [10^{-4}, 10^{-2}]$ | $< 10^{-7}$ or $> 10^{-1}$ | $< 10^{-7}$: vanishing grads / `BF16` stagnation; $> 10^{-1}$: imminent divergence. |
| **Max Attention Logit** | $< 30.0$ | Drifts $> 80.0$ (`BF16` saturation) | Attention entropy collapse; enable per-head **QK-Norm** and `z-loss` ($10^{-4}$). |

Fourth, whenever `NaN` or `Inf` appears in loss or gradient buffers, isolate the root cause systematically without guessing:

```mermaid
flowchart TD
    A["Loss or Grad = NaN / Inf Triggered"] --> B{"NaN Present on Forward Step 0?"}
    B -->|"Yes"| C["Data or Mask Bug: NaN in input, all-masked softmax row (-inf), or log(0) / div-by-0"]
    B -->|"No"| D{"Using FP16 without GradScaler or FP16 Reductions?"}
    D -->|"Yes"| E["Migrate GEMMs to BF16 and force RMSNorm, Softmax, and CE Loss into FP32"]
    D -->|"No"| F{"Pre-NaN Telemetry Shows Grad Norm or Logit Spikes?"}
    F -->|"Yes"| G["Add Global L2 Clip (1.0), QK-Norm, z-loss (1e-4), Linear Warmup, and beta2 = 0.95"]
    F -->|"No"| H["Replay offending batch seed under torch.autograd.detect_anomaly() to isolate backward op"]
```

### Listing 9.1 — BF16-Preserving FP32-Accumulated RMSNorm, Guarded Step, and 1-Batch Probe

```python
import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Production RMSNorm accumulating squares in FP32 while preserving exact input dtype on exit."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Multiply FP32 master gain BEFORE casting once so BF16 streams never promote to FP32
        return (x_f32 * inv_rms * self.weight).to(x.dtype)


def guarded_bf16_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    loss_fn: nn.Module,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Mixed-precision BF16 training step with FP32 loss reduction, global L2 clip, and NaN guard."""
    optimizer.zero_grad(set_to_none=True)
    dev_type = inputs.device.type if inputs.device.type in ("cuda", "cpu", "mps") else "cpu"

    with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
        logits = model(inputs)
        loss = loss_fn(logits.float(), targets)  # Upcast logits to FP32 before log-sum-exp CE

    loss.backward()
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

    if torch.isfinite(total_norm):
        optimizer.step()
        skipped = 0.0
    else:
        optimizer.zero_grad(set_to_none=True)
        skipped = 1.0

    return {"loss": float(loss.detach()), "grad_norm": float(total_norm.detach()), "step_skipped": skipped}


def assert_can_overfit_single_batch(
    model: nn.Module,
    sample_inputs: Tensor,
    sample_targets: Tensor,
    loss_fn: nn.Module,
    steps: int = 200,
    lr: float = 3e-3,
    tol: float = 1e-2,
) -> float:
    """Automated 1-batch memorization probe catching detached VJP graphs or target-shift bugs early."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    final_loss = float("inf")
    for _ in range(steps):
        final_loss = guarded_bf16_train_step(model, opt, sample_inputs, sample_targets, loss_fn)["loss"]
        if final_loss <= tol:
            return final_loss
    raise AssertionError(f"1-batch overfit diagnostic failed: final_loss={final_loss:.5f} > {tol}")


def apply_2d_rope(x: Tensor, theta: Tensor) -> Tensor:
    """Orthogonal pairwise 2D rotary rotation in FP32 preserving ||R(theta) x||_2 == ||x||_2."""
    x_f32 = x.to(dtype=torch.float32)
    theta_f32 = theta.to(device=x.device, dtype=torch.float32)
    x_even, x_odd = x_f32[..., 0::2], x_f32[..., 1::2]
    cos_t, sin_t = torch.cos(theta_f32), torch.sin(theta_f32)
    out = torch.empty_like(x_f32)
    out[..., 0::2] = x_even * cos_t - x_odd * sin_t
    out[..., 1::2] = x_even * sin_t + x_odd * cos_t
    return out.to(dtype=x.dtype)


if __name__ == "__main__":
    torch.manual_seed(11)
    d_k = 64
    q_norm, k_norm = RMSNorm(d_k), RMSNorm(d_k)
    q_norm.weight.data.fill_(1.2)
    k_norm.weight.data.fill_(1.5)
    # Extreme pre-norm activation drift (magnitude ~ 10^4) stays strictly bounded under QK-Norm + RoPE
    q_raw = torch.randn(8, d_k, dtype=torch.bfloat16) * 5000.0
    k_raw = torch.randn(8, d_k, dtype=torch.bfloat16) * 5000.0
    angles = torch.linspace(0.1, 2.5, d_k // 2, device=q_raw.device, dtype=torch.float32)
    q_rot = apply_2d_rope(q_norm(q_raw), angles)
    k_rot = apply_2d_rope(k_norm(k_raw), angles * 1.7)
    assert q_rot.dtype == torch.bfloat16 and torch.isfinite(q_rot).all()
    logits = (q_rot.float() @ k_rot.float().mT) / (d_k**0.5)
    bound = (d_k**0.5) * 1.2 * 1.5
    assert float(logits.abs().max()) <= bound + 1e-3

    probe_net = nn.Sequential(RMSNorm(16), nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 4))
    xb, yb = torch.randn(6, 16), torch.tensor([0, 1, 2, 3, 1, 0])
    assert assert_can_overfit_single_batch(probe_net, xb, yb, nn.CrossEntropyLoss()) <= 1e-2
```

> **Production Postmortem — Silent BF16-to-FP32 Promotion Inside Custom Normalization Layers:** When migrating a $13\text{B}$-parameter Transformer from `LayerNorm` to a custom hand-written `RMSNorm` module, an engineer wrote `normed = (x.float() * inv_rms).to(x.dtype); return normed * self.weight`. Because `self.weight` was stored as an `FP32` master `nn.Parameter` outside `nn.Linear`'s automatic `autocast` whitelist, multiplying the `BF16` tensor `normed` by `self.weight` triggered PyTorch type promotion back to `FP32` on the return value of *every* normalization block! That implicit dtype promotion broke training across the entire stack: custom `FlashAttention` C++/CUDA kernels expecting `BF16` queries and keys threw hard runtime dtype assertions whenever `QKV` projections ran outside `autocast`, while inside `autocast` every cached post-norm residual tensor silently doubled from `2` bytes to `4` bytes per element—exhausting $80\text{ GiB}$ HBM across $64$ GPUs and cutting `TorchInductor` epilogue fusion throughput by $38\%$. Performing the gain multiply inside `FP32` and casting `.to(x.dtype)` strictly once on the return expression (`(x_f32 * inv_rms * self.weight).to(x.dtype)` in `Listing 9.1`) preserved `FP32` accumulation precision while guaranteeing strict `BF16` output streams.

## Key Engineering Takeaways

1. **Preserve Unbroken Pre-Norm Identity Highways:** Residual skip connections replace multiplicative Jacobian decay with unit-gain $\mathbf{I} + \sum (\partial\mathcal{F}_k / \partial\mathbf{x}_l)^\top$; use Pre-Norm (`RMSNorm`) with $1 / \sqrt{2L}$ residual output-projection scaling, per-head `QK-Norm` ($\le \sqrt{d_k}\|\mathbf{g}_q\|_\infty\|\mathbf{g}_k\|_\infty$ even after orthogonal `RoPE`), and direction-preserving global $L_2$ clipping ($\tau = 1.0$).
2. **Separate Master-Weight Precision from Tensor-Core Math Precision:** Pair `FP32` master weights, `AdamW` moments, and `FP32`-accumulated `RMSNorm`/softmax/cross-entropy reductions with `BF16` (or tile-scaled `FP8 E4M3` forward / `E5M2` backward) `GEMM`s, casting `RMSNorm` outputs `.to(x.dtype)` *after* multiplying `self.weight`.
3. **Fuse Bandwidth-Bound Pointwise Chains and Enforce Step-0/1-Batch Gates:** Compile pointwise activation/normalization sequences into single-pass Triton SRAM kernels via `torch.compile`, and gate every training pipeline on Step-0 $\ln K$ loss checks, 1-batch overfit probes, and `isfinite(total_norm)` master-weight guards.

Chapters 8 and 9 established how to differentiate, optimize, normalize, quantize, and fuse deep computational graphs over unstructured vectors. On spatial grids, long temporal streams, unlabeled visual corpora, and continuous generative manifolds, however, dense unconstrained layers waste orders of magnitude in sample complexity. Chapter 10 introduces domain-specific structural and probabilistic priors: translation-equivariant and depthwise-separable convolutions (`ConvNeXt`), zero-order-hold State-Space Models and `Mamba-2` State-Space Duality (`SSD`), contrastive and self-distilled representation learning (`InfoNCE`, `SigLIP`, `DINOv2`), and the reparameterized Evidence Lower Bound of Variational Autoencoders (`VAE`s).

## Exercises

**Exercise 9.1 (Multiplicative Jacobian Attenuation vs. Pre-Norm Residual Trunk Scaling):** (a) In an unbranched $L = 48$-layer feed-forward network without skip connections where every layer Jacobian satisfies $\|\mathbf{J}_k\|_2 \le 0.85$, compute the upper bound on the upstream-to-terminal gradient norm ratio $\|\nabla_{\mathbf{x}_0}\mathcal{L}\|_2 / \|\nabla_{\mathbf{x}_{48}}\mathcal{L}\|_2$. (b) Now reparameterize the architecture as a $48$-block Pre-Norm Transformer containing $2L = 96$ additive sub-blocks ($\mathbf{x}_{k+1} = \mathbf{x}_k + \mathcal{F}_k(\mathrm{RMSNorm}(\mathbf{x}_k))$). If $\mathrm{Var}(x_{0,i}) = 1.0$ and each unscaled branch independently contributes variance $\sigma_{\mathcal{F}}^2 = 1.0$ at Step 0, compute the unscaled final trunk variance $\mathrm{Var}(x_{96,i})$ and derive the exact initialization standard-deviation multiplier $\alpha_{\mathrm{res}}$ applied to each sub-block's output matrix ($\mathbf{W}_O, \mathbf{W}_d$) so all $96$ branches contribute unit total variance ($\mathrm{Var}(x_{96,i}) = 2.0$).

**Exercise 9.2 (Exact RoPE-Invariant QK-Norm Logit Ceiling and BF16 Softmax Saturation):** Consider an attention head of width $d_k = 128$ applying `RMSNorm` ($\epsilon = 10^{-6}$) to queries and keys prior to orthogonal `RoPE` rotations $\mathbf{R}_m, \mathbf{R}_n \in O(128)$. (a) Prove that for any query $\mathbf{q} \in \mathbb{R}^{128}$ (even at $\|\mathbf{q}\|_2 = 10^4$), $\|\mathrm{RMSNorm}(\mathbf{q})\|_2 < \sqrt{128}\,\|\mathbf{g}_q\|_\infty$, and evaluate the exact numerical upper bound on the scaled logit $\frac{(\mathbf{R}_m\mathrm{RMSNorm}(\mathbf{q}))^\top (\mathbf{R}_n\mathrm{RMSNorm}(\mathbf{k}))}{\sqrt{128}}$ when $\|\mathbf{g}_q\|_\infty = 1.2$ and $\|\mathbf{g}_k\|_\infty = 1.5$. (b) Without `QK-Norm`, suppose two keys produce pre-softmax logits $z_1 = 95.0$ and $z_2 = 0.0$. Evaluate $p_2 = (e^{95} + 1)^{-1}$, compare it against `BF16`'s minimum subnormal magnitude $2^{-133} \approx 9.18 \times 10^{-41}$, and contrast that collapse against the worst-case probability floor guaranteed by unit-gain `QK-Norm` ($\mathbf{g}_q = \mathbf{g}_k = \mathbf{1}$).

**Exercise 9.3 (IEEE-754 Mantissa Deadbands and Triton Kernel-Fusion Bandwidth Speedup):** (a) From the bit layouts (`1 / E / M`) of `FP32` (`1/8/23`), `FP16` (`1/5/10`), `BF16` (`1/8/7`), and `FP8 E4M3` (`1/4/3`), compute the unit-in-the-last-place spacing $\mathrm{ulp}(1.5) = 2^{-M}$ on the binade $[1.0, 2.0)$, and determine the exact threshold learning rate $\eta_{\min}$ below which a unit-gradient step $\Delta w = -\eta \cdot 1.0$ applied directly to a `BF16` weight $w = 1.5$ rounds back to `1.5` under round-to-nearest-even arithmetic. (b) On a `BF16` activation tensor $\mathbf{X} \in \mathbb{R}^{4096 \times 4096}$ ($2$ bytes/element, $33{,}554{,}432$ bytes), an unfused eager `RMSNorm` sequence transfers $5 \times \mathrm{sizeof}(\mathbf{X})$ across HBM ($3$ reads + $2$ writes), whereas a `torch.compile` Triton SRAM kernel streams $\mathbf{X}$ once and writes $\mathbf{Y}$ once ($2 \times \mathrm{sizeof}(\mathbf{X})$). Compute the HBM-bound execution time before and after fusion on a GPU delivering $3.35 \times 10^{12}\text{ bytes/s}$ effective HBM bandwidth.
