# Chapter 3.2: Normalization, Regularization & Training Stability

Variance-preserving initialization calibrates forward activations and backward adjoints at Step 0, but gradient updates quickly perturb weight spectra away from initial conditions.
Beyond $20\text{--}30$ layers, unstabilized networks suffer exponential Jacobian singular-value dispersion, internal activation scale drift, outlier gradient cliffs, and reduced-precision floating-point underflow or overflow.
Modern architectures train reliably at hundreds of layers by combining four structural mechanisms: **residual identity highways**, **scale-invariant normalization**, **calibrated regularization with global norm clipping**, and **dynamic-range-preserving mixed precision (`BF16` / `FP8`)**.

---

## 1. Deep Gradient Flow Pathologies & Residual Highways

Consider an unbranched $L$-layer feed-forward composition $\mathbf{x}_{l+1} = \mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l)$ for $l = 0, \dots, L-1$.
Applying reverse-mode AD from the terminal representation $\mathbf{x}_L$ back to an upstream layer $\mathbf{x}_l$ chains a **non-commutative product of $L - l$ layer Jacobians** (shown in column-gradient VJP form matching [Chapter 1.1](../01-foundations/01-linear-algebra-and-calculus.md), alongside its strictly descending row-derivative equivalent):

$$
\nabla_{\mathbf{x}_l}\mathcal{L} = \mathbf{J}_l(\mathbf{x}_l)^\top \mathbf{J}_{l+1}(\mathbf{x}_{l+1})^\top \cdots \mathbf{J}_{L-1}(\mathbf{x}_{L-1})^\top \nabla_{\mathbf{x}_L}\mathcal{L}, \qquad \mathbf{J}_k(\mathbf{x}_k) = \frac{\partial \mathbf{x}_{k+1}}{\partial \mathbf{x}_k} \in \mathbb{R}^{d \times d}
$$

$$
\Longleftrightarrow \quad \frac{\partial \mathcal{L}}{\partial \mathbf{x}_l} = \frac{\partial \mathcal{L}}{\partial \mathbf{x}_L} \mathbf{J}_{L-1}(\mathbf{x}_{L-1}) \mathbf{J}_{L-2}(\mathbf{x}_{L-2}) \cdots \mathbf{J}_l(\mathbf{x}_l)
$$

Multiplicative matrix chains exhibit severe spectral fragility as depth $L - l$ grows:
* **Vanishing gradients**: If spectral norms satisfy $\|\mathbf{J}_k\|_2 \le 1 - \delta < 1$, submultiplicativity forces $\|\mathbf{J}_{L-1}\mathbf{J}_{L-2}\cdots\mathbf{J}_l\|_2 \le \prod_{k=l}^{L-1} \|\mathbf{J}_k\|_2 \le (1 - \delta)^{L-l} \to 0$ geometrically, freezing shallow feature extractors while top layers overfit.
* **Exploding gradients**: If aligned singular subspaces satisfy $\sigma_{\min}(\mathbf{J}_k) \ge 1 + \delta > 1$, adjoint norms diverge as $(1 + \delta)^{L-l} \to \infty$, causing catastrophic cliff overshoots and immediate `NaN` parameters.
* **Dynamical isometry breakdown**: Even when mean squared singular values equal $1$ ($\frac{1}{d}\mathbb{E}[\|\mathbf{J}_k\|_F^2] = 1$), products of non-orthogonal random Jacobians concentrate onto a rank-$1$ dominant direction while $d - 1$ singular values collapse toward zero.

### Residual Connections: The Additive Identity Gradient Highway

He et al. reparameterized each layer to learn a residual perturbation $\mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l)$ added to an **identity skip connection**:

$$
\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l; \boldsymbol{\theta}_l) \quad \Longrightarrow \quad \mathbf{x}_L = \mathbf{x}_l + \sum_{k=l}^{L-1} \mathcal{F}_k(\mathbf{x}_k; \boldsymbol{\theta}_k)
$$

Differentiating $\mathcal{L}$ with respect to $\mathbf{x}_l$ converts the multiplicative Jacobian product into an **additive identity highway**:

$$
\nabla_{\mathbf{x}_l}\mathcal{L} = \left(\frac{\partial \mathbf{x}_L}{\partial \mathbf{x}_l}\right)^\top \nabla_{\mathbf{x}_L}\mathcal{L} = \left(\mathbf{I} + \sum_{k=l}^{L-1} \left(\frac{\partial \mathcal{F}_k(\mathbf{x}_k; \boldsymbol{\theta}_k)}{\partial \mathbf{x}_l}\right)^\top\right) \nabla_{\mathbf{x}_L}\mathcal{L}
$$

The leading identity matrix $\mathbf{I}$ transmits $\nabla_{\mathbf{x}_L}\mathcal{L}$ directly to every shallow layer $l$ with unit gain—independent of depth $L$ and regardless of how small individual branch Jacobians $\partial \mathcal{F}_k / \partial \mathbf{x}_l$ are near initialization.
Upstream gradients can no longer vanish structurally unless the summed branch derivatives actively conspire to equal $-\mathbf{I}$.

---

## 2. Normalization Taxonomy, Pre-Norm vs. Post-Norm & QK-Norm

Normalization layers project intermediate activations onto a controlled zero-mean or unit-RMS manifold before applying learnable affine parameters.
Crucially, normalizing a linear projection $\mathrm{Norm}(\mathbf{W}\mathbf{x})$ induces **zero-degree scale invariance** with respect to weight magnitude: $\mathrm{Norm}(c \mathbf{W}\mathbf{x}) = \mathrm{Norm}(\mathbf{W}\mathbf{x})$ for any $c > 0$.
By Euler's theorem for homogeneous functions, the parameter gradient is strictly orthogonal to $\mathbf{W}$ ($\langle \nabla_{\mathbf{W}} \mathcal{L}, \mathbf{W} \rangle = 0$) and scales inversely with weight norm:

$$
\left\|\nabla_{\mathbf{W}} \mathcal{L}(\mathrm{Norm}(\mathbf{W}\mathbf{x}))\right\|_F = \frac{1}{\|\mathbf{W}\|_F} \left\|\nabla_{\widehat{\mathbf{W}}} \mathcal{L}(\mathrm{Norm}(\widehat{\mathbf{W}}\mathbf{x}))\right\|_F, \qquad \widehat{\mathbf{W}} = \frac{\mathbf{W}}{\|\mathbf{W}\|_F}
$$

This $1 / \|\mathbf{W}\|_F$ scaling acts as an intrinsic step-size auto-regulator and bounds the local Hessian Lipschitz constant.

### Tensor-Axis Normalization Comparison

Let vision feature maps have shape $(N, C, H, W)$ and sequence tensors have shape $(N, L, D)$:

| Operator | Reduction Axes (4D Vision / 3D Seq) | Normalization Formula | Batch-Size Invariant? | Train / Eval Parity? | Primary Production Domain & Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BatchNorm** | $(N, H, W)$ per channel $c$ | $\frac{a - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}\gamma_c + \beta_c$ | **No** (collapses for $N \le 4$) | **No** (batch stats vs. frozen EMA running stats) | Large-batch supervised CNNs; broken for variable-length causal KV caching |
| **LayerNorm** | $(C, H, W)$ or $(D)$ per token $(n, l)$ | $\frac{\mathbf{a} - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \mathbf{g} + \mathbf{b}$ | **Yes** | **Yes** (purely per-token deterministic) | Classic Transformers (`BERT`, `GPT-2/3`, `ViT`), `ConvNeXt` |
| **RMSNorm** | $(D)$ per token $(n, l)$ | $\frac{\mathbf{a}}{\sqrt{\frac{1}{d}\sum_{j=1}^d a_j^2 + \epsilon}} \odot \mathbf{g}$ | **Yes** | **Yes** (single reduction pass; no mean or bias) | Modern LLMs (`Llama`, `Qwen`, `Gemma`, `DeepSeek`); $7\%\text{--}15\%$ faster kernel than LN |
| **GroupNorm** | $(C/G, H, W)$ per sample $n$, group $g$ | Mean/var within $G$ channel groups | **Yes** | **Yes** | Small-batch detection/segmentation, 3D volumes, Diffusion U-Nets |

* **BatchNorm's Silent Failure Modes**:
  1. *Train/Eval Discrepancy*: `model.train()` normalizes using live mini-batch statistics $(\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2)$, whereas `model.eval()` uses lagged exponential moving averages $(\hat{\mu}_{\mathrm{EMA}}, \hat{\sigma}_{\mathrm{EMA}}^2)$. Under domain shift—or if `train()` mode is accidentally left active during batch-$1$ serving—predictions collapse.
  2. *Small-Batch Variance Collapse & Cross-Sample Leakage*: Per-GPU micro-batches of $N = 2$ without cross-rank `SyncBatchNorm` inject severe gradient noise, and intra-batch normalization leaks information across samples in contrastive (`SimCLR`) or autoregressive pipelines.
* **RMSNorm (Root Mean Square Layer Normalization)**: Drops mean-centering $\mu$ and bias $\mathbf{b}$, normalizing solely by root-mean-square energy:

$$
\bar{a}_i = \frac{a_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} a_j^2 + \epsilon}} \, g_i
$$

Eliminating the mean pass removes one full SRAM synchronization reduction per normalization call while matching `LayerNorm` perplexity.

### Pre-Norm vs. Post-Norm Stability & QK-Norm

1. **Post-Norm** ($\mathbf{x}_{l+1} = \mathrm{Norm}(\mathbf{x}_l + \mathcal{F}_l(\mathbf{x}_l))$): Places normalization directly *on* the residual trunk. At every layer, dividing by $\sqrt{1 + \mathrm{Var}(\mathcal{F}_l)/\mathrm{Var}(\mathbf{x}_l)} > 1$ attenuates the identity skip gradient geometrically across depth, causing $24+$-layer Transformers to diverge without long warmup or `DeepNorm` scaling.
2. **Pre-Norm** ($\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}_l(\mathrm{Norm}(\mathbf{x}_l))$, followed by a final trunk $\mathrm{Norm}(\mathbf{x}_L)$ before the readout head): Preserves an untouched identity residual stream $\mathbf{I}$ from output to Layer 1, stabilizing $100+$-layer training effortlessly. Because $2L$ unnormalized sub-block outputs accumulate additively ($\mathrm{Var}(\mathbf{x}_L) \approx \mathrm{Var}(\mathbf{x}_0) + \sum_{k=1}^{2L}\mathrm{Var}(\mathcal{F}_k)$), initialize each sub-block's output projection with scale $1/\sqrt{2L}$ so trunk variance remains $O(1)$.
3. **QK-Norm**: At large widths or high learning rates (especially in vision-language and multimodal models), query-key inner products $\mathbf{q}^\top \mathbf{k}$ drift upward uncontrollably, saturating attention softmaxes into zero-gradient argmaxes (**attention entropy collapse**). Applying per-head `RMSNorm` separately to $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$ prior to Rotary Position Embeddings (`RoPE`, [Chapter 4.1](../04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md)) writes $\mathrm{RMSNorm}(\mathbf{q}) = \sqrt{d_k}(\hat{\mathbf{q}} \odot \mathbf{g}_q)$ with $\|\hat{\mathbf{q}}\|_2 = \frac{\|\mathbf{q}\|_2}{\sqrt{\|\mathbf{q}\|_2^2 + d_k\epsilon}} \le 1$, so $\|\mathrm{RMSNorm}(\mathbf{q})\|_2 \le \sqrt{d_k}\|\mathbf{g}_q\|_\infty$. Because orthogonal `RoPE` rotations $\mathbf{R}_m, \mathbf{R}_n \in O(d_k)$ preserve Euclidean norms identically, Cauchy-Schwarz bounds every pre-softmax logit deterministically:

$$
\frac{\left(\mathbf{R}_m \mathrm{RMSNorm}(\mathbf{q})\right)^\top \left(\mathbf{R}_n \mathrm{RMSNorm}(\mathbf{k})\right)}{\sqrt{d_k}} \le \sqrt{d_k}\,\|\mathbf{g}_q\|_\infty \|\mathbf{g}_k\|_\infty
$$

(tightening without `RoPE` to $\le \sqrt{d_k}\|\mathbf{g}_q \odot \mathbf{g}_k\|_\infty$, and yielding a hard ceiling of $\sqrt{d_k}$ at $\mathbf{g}_q = \mathbf{g}_k = \mathbf{1}$ completely independent of hidden activation norm growth), unlocking $2\times\text{--}3\times$ higher peak learning rates (`ViT-22B`, `Gemma-2/3`).

---

## 3. Regularization, Augmentation & Global Gradient Clipping

* **Dropout & Stochastic Depth (`DropPath`)**: Inverted Dropout masks individual activations with probability $p$ and rescales survivors by $(1 - p)^{-1}$ during training (omitted in single-epoch trillions-token LLM pretraining where underfitting dominates; enabled in multi-epoch fine-tuning). **Stochastic Depth** drops entire residual branches per sample ($\mathbf{x}_{l+1} = \mathbf{x}_l + \frac{b_l}{1 - p_l}\mathcal{F}_l(\mathbf{x}_l)$) with linearly increasing drop probability $p_l = \frac{l}{L}p_{\max}$ across depth.
* **Weight Decay**: Decoupled $L_2$ contraction $\boldsymbol{\theta} \leftarrow (1 - \eta\lambda)\boldsymbol{\theta}$ controls effective parameter norm, maintaining constant effective learning rate on scale-invariant normalized weights!
* **Label Smoothing & Mixup / CutMix**: Label smoothing replaces hard targets $y_k \in \{0, 1\}$ with $(1 - \varepsilon)y_k + \varepsilon / K$ ($\varepsilon = 0.1$), preventing infinite logit divergence and improving probability calibration. **Mixup** blends convex pairs $(\lambda\mathbf{x}_i + (1-\lambda)\mathbf{x}_j, \lambda\mathbf{y}_i + (1-\lambda)\mathbf{y}_j)$, while **CutMix** pastes rectangular image patches with area-proportional target weights.
* **Global $L_2$ Gradient Clipping**: Computes the joint Euclidean norm across *all* model parameters $\|\mathbf{g}\|_2 = \sqrt{\sum_{p} \|\nabla_p \mathcal{L}\|_2^2}$ and rescales uniformly whenever $\|\mathbf{g}\|_2 > \tau$ (standard $\tau = 1.0$):

$$
\mathbf{g} \leftarrow \mathbf{g} \cdot \min\!\left(1, \frac{\tau}{\|\mathbf{g}\|_2 + 10^{-6}}\right)
$$

Unlike coordinate-wise value clamping—which rotates the descent direction—global $L_2$ clipping preserves the exact gradient direction while preventing single-step divergence on high-curvature loss cliffs.

---

## 4. Mixed-Precision Arithmetic & Hardware-Aware Compilation

| Format | Bit Layout (`Sign / Exp / Mantissa`) | Dynamic Range (Min Normal $\to$ Max) | Machine $\epsilon$ | Tensor Core Speedup | Operational Requirements & Production Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`FP32`** | `1 / 8 / 23` ($32$-bit) | $1.18 \times 10^{-38} \to 3.40 \times 10^{38}$ | $1.19 \times 10^{-7}$ | $1\times$ (`TF32` $\approx 8\times$) | Master weights, Adam moments (`m`, `v`), softmax/loss/`RMSNorm` reductions |
| **`FP16`** | `1 / 5 / 10` ($16$-bit) | $6.10 \times 10^{-5} \to 6.55 \times 10^{4}$ | $9.77 \times 10^{-4}$ | $16\times$ vs. IEEE `FP32` | Narrow 5-bit exponent underflows small grads to $0$ & overflows $> 65504$; **mandates Dynamic Loss Scaling** |
| **`BF16`** | `1 / 8 / 7` ($16$-bit) | $1.18 \times 10^{-38} \to 3.39 \times 10^{38}$ | $7.81 \times 10^{-3}$ | $16\times$ vs. IEEE `FP32` | **Identical 8-bit exponent dynamic range to `FP32`**—no loss scaling needed! Universal LLM GEMM format |
| **`FP8 E4M3`** | `1 / 4 / 3` ($8$-bit) | $1.56 \times 10^{-2} \to 448$ | $1.25 \times 10^{-1}$ | $32\times$ (Hopper/Blackwell) | Finer 3-bit mantissa precision for **forward** weights & activations (with tile/block scaling) |
| **`FP8 E5M2`** | `1 / 5 / 2` ($8$-bit) | $6.10 \times 10^{-5} \to 5.73 \times 10^{4}$ | $2.50 \times 10^{-1}$ | $32\times$ (Hopper/Blackwell) | Wider 5-bit exponent range for **backward** activation and weight gradients |

* **Why `FP16` Requires Dynamic Loss Scaling (`GradScaler`)**: Over half of early Transformer activation gradient elements fall below $6 \times 10^{-5}$, flushing to exact `0.0` in `FP16`. Multiplying $\mathcal{L}$ by scale $S = 2^{16}$ before `.backward()` shifts gradients up into representable normal range; gradients are divided by $S$ in `FP32` before clipping/stepping (halving $S$ automatically whenever `Inf`/`NaN` occurs).
* **Why `BF16` Still Requires `FP32` Master Weights**: With only $7$ mantissa bits ($\epsilon_{\mathrm{BF16}} \approx 7.8 \times 10^{-3}$), adding an update $\Delta w = -10^{-4}$ directly to a `BF16` parameter $w = 1.0$ rounds to $1.0$ (**stagnation**). Always maintain `FP32` master weights (or stochastic rounding) while casting to `BF16`/`FP8` for matmuls.

### Hardware-Aware Compilation & Kernel Fusion (`torch.compile`)

Modern accelerators (`H100`/`B200`) exhibit an extreme compute-to-memory gap: Tensor Cores retire $\ge 1000\text{--}2250\text{ TFLOPS}$ of `BF16` GEMMs against $3.35\text{--}8.0\text{ TB/s}$ of off-chip HBM bandwidth (an arithmetic-intensity ridge above $250\text{ FLOPs/byte}$). While large projections are compute-bound, pointwise normalization and activation chains (`RMSNorm`, `SwiGLU`, `RoPE`, residual dropout) perform $< 5\text{ FLOPs/byte}$ and are severely **HBM memory-bandwidth-bound** in eager execution, which materializes and reloads every intermediate tensor from HBM.

`torch.compile` eliminates redundant HBM traffic via a three-stage compiler pipeline:
1. **`TorchDynamo`**: Intercepts Python bytecode frames to capture straight-line FX computation graphs safely around arbitrary Python code.
2. **`AOTAutograd`**: Traces joint forward and backward VJP graphs ahead of time, automatically deciding whether to cache intermediate primals in HBM or recompute cheap pointwise ops on the fly during `.backward()`.
3. **`TorchInductor`**: Lowers joint ATen primitives into fused **Triton** SRAM kernels—streaming activations once from HBM into on-chip registers/SRAM, executing an entire `FP32`-accumulated `RMSNorm` or `SwiGLU` + residual add in registers, and writing a single `BF16` output back to HBM ($1.4\times\text{--}2.2\times$ end-to-end throughput gain).

For any remaining `FP32` matmuls, enable TensorFloat-32 (`1 / 8 / 10` bit layout, $\sim 8\times$ faster than IEEE `FP32`) via `torch.set_float32_matmul_precision("high")`. Audit unwanted **graph breaks**—triggered by host-device synchronizations (`if x.item() > 0:`, `print(x)`, `.cpu()`) or uncompiled C extensions—using `TORCH_LOGS="graph_breaks"` and bucket sequence lengths to multiples of $64$ or $128$ to avoid dynamic-shape Triton recompilation stalls.

---

## 5. Systematic Deep Learning Debugging Playbook

Execute this four-stage checklist in strict order before sweeping hyperparameters:

1. **Step-0 Analytic Loss Sanity Check**: On uniform untrained logits, $K$-class cross-entropy must open at $\ln K$ ($\ln 10 \approx 2.30$ for 10-way vision; $\ln 128256 \approx 11.76$ for a $128\text{k}$-vocab LLM). Opening at $35.0$ proves bad output scaling or corrupted normalization.
2. **Overfit 1 Mini-Batch Diagnostic**: Slice $B = 4\text{--}8$ fixed examples, set `dropout = 0`, `weight_decay = 0`, and augmentation off. Training loss **must** drop below $10^{-3}$ within $100\text{--}300$ steps. Failure isolates a deterministic code bug: broken VJP detachment, silent broadcasting (`(B, 1) - (B,)` $\to$ `(B, B)`!), off-by-one causal target shifting, or masked-out labels.
3. **Live Telemetry Thresholds**: Monitor these quantitative invariants every $10\text{--}50$ steps:

| Telemetry Signal | Healthy Operating Band | Red-Flag Pathology | Root Cause & Remediation |
| :--- | :--- | :--- | :--- |
| **Step-0 CE Loss** | $\ln K \pm 0.15$ | $> 2 \ln K$ or `NaN` | Output head variance too large; zero/scale final projection & verify targets |
| **1-Batch Overfit Floor** | $< 10^{-3}$ in $\le 300$ steps | Plateaus at $\ln K$ or $> 0.5$ | Detached autograd graph, wrong target shift, or unintended `(B, B)` broadcast |
| **Pre-Clip Global $\|\mathbf{g}\|_2$** | $0.05\text{--}0.80$ (steady decay) | Frequent spikes $> 5.0\text{--}20.0$ | Corrupt outlier tokens or high LR; enable `clip_grad_norm_(1.0)` & `beta2=0.95` |
| **Update-to-Weight Ratio** | $\eta \|\Delta \mathbf{W}_l\|_F / \|\mathbf{W}_l\|_F \in [10^{-4}, 10^{-2}]$ | $< 10^{-7}$ or $> 10^{-1}$ | `< 1e-7`: vanishing grads / `BF16` stagnation; `> 1e-1`: imminent divergence |
| **Max Attention Logit** | $< 30.0$ | Drifts $> 80.0$ (`BF16` saturation) | Attention entropy collapse; add per-head **QK-Norm** and `z-loss` ($10^{-4}$) |

4. **Automated `NaN` / `Inf` Triage Workflow**:

```mermaid
flowchart TD
    A["Loss or Grad = NaN / Inf Triggered"] --> B{"NaN Present on Forward Step 0?"}
    B -->|"Yes"| C["Data/Mask Bug: NaN in raw tensor, all-masked softmax row (-inf/-inf), or log(0) / div-by-0"]
    B -->|"No"| D{"Using FP16 without GradScaler or FP16 Reductions?"}
    D -->|"Yes"| E["Migrate GEMMs to BF16 (or add GradScaler) and force RMSNorm / Softmax / CE Loss into FP32"]
    D -->|"No"| F{"Pre-NaN Telemetry Shows Grad Norm or Logit Spikes?"}
    F -->|"Yes"| G["Add Global L2 Clip (1.0), QK-Norm, z-loss (1e-4), Linear Warmup, and AdamW beta2 = 0.95"]
    F -->|"No"| H["Run with torch.autograd.detect_anomaly() on offending batch seed to pinpoint exact backward op"]
```

### Reference Implementation: FP32-Accumulated RMSNorm, Single-Batch Probe & BF16 Guarded Step

```python
import torch
import torch.nn as nn
from torch import Tensor


class RMSNorm(nn.Module):
    """Production RMSNorm computing root-mean-square strictly in FP32 to prevent BF16/FP16 overflow."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # Multiply gain in FP32 and cast once at exit so BF16 streams never promote to FP32
        return (x_f32 * inv_rms * self.weight).to(x.dtype)


def guarded_bf16_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: Tensor,
    targets: Tensor,
    loss_fn: nn.Module,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Mixed-precision BF16 training step with FP32 loss accumulation, global L2 clip, and NaN guard."""
    optimizer.zero_grad(set_to_none=True)
    dev_type = inputs.device.type if inputs.device.type in ("cuda", "cpu", "mps") else "cpu"

    with torch.amp.autocast(device_type=dev_type, dtype=torch.bfloat16):
        logits = model(inputs)
        # Always upcast logits to FP32 before log-sum-exp cross-entropy reduction
        loss = loss_fn(logits.float(), targets)

    loss.backward()
    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

    # Protect FP32 master weights: skip optimizer mutation if an anomalous batch produced Inf/NaN grads
    if torch.isfinite(total_norm):
        optimizer.step()
        skipped = 0.0
    else:
        optimizer.zero_grad(set_to_none=True)
        skipped = 1.0

    return {
        "loss": float(loss.detach()),
        "grad_norm": float(total_norm.detach()),
        "step_skipped": skipped,
    }


def assert_can_overfit_single_batch(
    model: nn.Module,
    sample_inputs: Tensor,
    sample_targets: Tensor,
    loss_fn: nn.Module,
    steps: int = 200,
    lr: float = 1e-3,
    tol: float = 1e-2,
) -> float:
    """Automated 1-batch memorization smoke test to catch broken VJP graphs or label-shift bugs early."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    final_loss = float("inf")
    for _ in range(steps):
        metrics = guarded_bf16_train_step(model, opt, sample_inputs, sample_targets, loss_fn)
        final_loss = metrics["loss"]
        if final_loss <= tol:
            return final_loss
    raise AssertionError(f"1-batch overfit diagnostic failed: final_loss={final_loss:.5f} > {tol}")
```

---

**Navigation**: Previous: [3.1 Autodiff, Backprop & Optimization](./01-autodiff-backprop-and-optimization-dynamics.md) | Part Index: [Deep Learning](../03-deep-learning/README.md) | Next: [3.3 CNNs, Sequence Models & Latent Generative Models](./03-cnns-sequence-models-and-latent-generative-models.md)
