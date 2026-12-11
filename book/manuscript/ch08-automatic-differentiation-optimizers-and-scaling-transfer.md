# Chapter 8: Automatic Differentiation, Adaptive Preconditioners, and Maximal Update Scaling

Why does computing the exact gradient of a scalar training loss with respect to $P = 7 \times 10^{10}$ parameters in a 70-billion-parameter language model cost roughly three times the floating-point operations of a single forward evaluation, rather than seventy billion separate perturbed passes? That dimensional asymmetry is the computational foundation upon which all of modern deep learning rests. If gradient evaluation scaled with parameter dimension $P$, even a single stochastic gradient step on a frontier model would require years of supercomputer time. Understanding how reverse-mode **Vector-Jacobian Products (`VJP`s)** achieve $O(1)$-pass scalar differentiation—and how forward activation variances, Maximal Update Parameterization ($\mu\text{P}$) across widths, decoupled **AdamW** weight decay, and Newton-Schulz orthogonalized momentum (**Muon**) condition the resulting non-convex optimization trajectory—separates principled architecture engineering from blind trial-and-error tuning.

## 8.1 Computational Graphs: Forward-Mode JVP versus Reverse-Mode VJP

Any differentiable program $f: \mathbb{R}^{d_{\mathrm{in}}} \to \mathbb{R}^{d_{\mathrm{out}}}$ lowers into a directed acyclic **computational graph** (Wengert list) of elementary tensor primitives $v_i = \phi_i(v_{\mathrm{pa}(i)})$ for $i = 1, \dots, M$, mapping input nodes $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{in}}}$ to terminal outputs $\mathbf{y} \in \mathbb{R}^{d_{\mathrm{out}}}$. Finite-difference numerical approximation $\frac{f(\mathbf{x} + h\mathbf{e}_j) - f(\mathbf{x})}{h}$ fails doubly at neural scale, demanding $O(d_{\mathrm{in}})$ forward evaluations while suffering catastrophic IEEE-754 mantissa cancellation as step $h \to 0$ (Chapter 1); naive symbolic differentiation suffers exponential expression swell across shared subgraphs. **Automatic Differentiation (AD)** avoids both pitfalls by executing exact analytic local derivatives directly over intermediate numerical values at machine precision, admitting two dual traversal orders with opposite complexity profiles.

**Forward-Mode AD** fixes an input tangent direction $\mathbf{u} \in \mathbb{R}^{d_{\mathrm{in}}}$ and propagates directional derivatives $\dot{v}_i = \frac{\partial v_i}{\partial \mathbf{x}}\mathbf{u}$ synchronously alongside primal evaluations $v_i$—algebraically equivalent to evaluating $f(\mathbf{x} + \epsilon\mathbf{u})$ over dual numbers satisfying $\epsilon^2 = 0$:

$$
\dot{v}_i = \sum_{j \in \mathrm{pa}(i)} \frac{\partial \phi_i}{\partial v_j} \dot{v}_j
$$

One forward-mode sweep computes a single **Jacobian-Vector Product (`JVP`)** $\mathbf{J}_f(\mathbf{x})\mathbf{u} \in \mathbb{R}^{d_{\mathrm{out}}}$ with $O(1)$ graph memory overhead because parent primals and tangents can be freed immediately after children execute. Assembling a full $d_{\mathrm{out}} \times d_{\mathrm{in}}$ Jacobian by seeding basis vectors $\mathbf{u} = \mathbf{e}_1, \dots, \mathbf{e}_{d_{\mathrm{in}}}$, however, requires **$O(d_{\mathrm{in}})$ passes**—rendering forward-mode AD efficient when $d_{\mathrm{in}} \ll d_{\mathrm{out}}$ (such as directional Hessian-vector probes), yet hopelessly intractable for billion-parameter loss minimization where $d_{\mathrm{in}} = P \gg 10^9$ and $d_{\mathrm{out}} = 1$.

**Reverse-Mode AD (Backpropagation)** splits execution into two distinct sweeps across the graph. First, a **forward primal sweep** computes every node $v_i$ and caches intermediate activations required by local derivative operators onto an execution tape in accelerator High-Bandwidth Memory (HBM). Second, following the column-gradient convention of Chapter 1 (where $\nabla_{\mathbf{x}}\mathcal{L} \in \mathbb{R}^{d_{\mathrm{in}}}$ matches the primal shape of $\mathbf{x}$ and $\mathbf{J}_f(\mathbf{x}) = \frac{\partial f(\mathbf{x})}{\partial \mathbf{x}} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$), seeding an output cotangent vector $\mathbf{w} \in \mathbb{R}^{d_{\mathrm{out}}}$ propagates **adjoints** $\bar{v}_j = \frac{\partial (\mathbf{w}^\top \mathbf{y})}{\partial v_j}$ in reverse topological order:

$$
\bar{v}_j = \sum_{i \in \mathrm{ch}(j)} \left(\frac{\partial \phi_i}{\partial v_j}\right)^\top \bar{v}_i
$$

One backward sweep computes a single **Vector-Jacobian Product (`VJP`)** $\mathbf{J}_f(\mathbf{x})^\top \mathbf{w} \in \mathbb{R}^{d_{\mathrm{in}}}$, assembling the full Jacobian in **$O(d_{\mathrm{out}})$ passes**. Because empirical risk minimization optimizes a **scalar objective** $\mathcal{L} \in \mathbb{R}$ ($d_{\mathrm{out}} = 1$), seeding $\bar{\mathcal{L}} = 1$ recovers the entire $P$-dimensional gradient $\nabla_{\boldsymbol{\theta}}\mathcal{L} \in \mathbb{R}^P$ in **$O(1)$ backward pass**. Concretely, a batched linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}$ ($\mathbf{X} \in \mathbb{R}^{B \times d_{\mathrm{in}}}$, $\mathbf{W} \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$) executes one forward General Matrix Multiply (`GEMM`, $2 B d_{\mathrm{in}} d_{\mathrm{out}}$ FLOPs) and two backward VJP `GEMM`s—$\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ and $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top \nabla_{\mathbf{Y}}\mathcal{L}$—explaining the universal $3\times$ training-to-inference FLOP ratio ($6 N_{\mathrm{params}} D_{\mathrm{tokens}}$ vs. $2 N_{\mathrm{params}} D_{\mathrm{tokens}}$ across non-embedding weights; Chapter 13). The price of this $O(1)$-pass miracle is **activation memory**: forward inputs $\mathbf{X}$ must remain resident in HBM until $\mathbf{X}^\top \nabla_{\mathbf{Y}}\mathcal{L}$ retires during the backward sweep (and must never be mutated in place via `x += 1` after caching!), causing activation RAM to scale linearly with depth $O(L)$ unless **activation checkpointing** stores only every $\sqrt{L}$-th boundary tensor and recomputes intermediate forward segments on the fly ($O(\sqrt{L})$ HBM at $+33\%$ FLOPs).

```mermaid
flowchart LR
    subgraph Forward["Forward Primal Sweep (Caches X, Y, A in HBM)"]
        direction LR
        XW["X, W"] -->|"Y = X @ W (1 GEMM)"| Y["Y"]
        Y -->|"A = phi(Y)"| A["A"]
        A -->|"L = loss(A, T)"| L["Scalar Loss L (d_out = 1)"]
    end
    subgraph Backward["Reverse VJP Sweep (O(1) Pass for Full P-Dim Gradient)"]
        direction RL
        DL["dL/dL = 1"] -->|"grad_A = grad_A(L)"| DA["grad_A"]
        DA -->|"grad_Y = grad_A * phi'(Y)"| DY["grad_Y"]
        DY -->|"grad_W = X^T @ grad_Y, grad_X = grad_Y @ W^T (2 GEMMs)"| DX["grad_W, grad_X"]
    end
    L -.->|"Seed Scalar Adjoint = 1"| DL
```

## 8.2 Activation Geometry, Initialization Proofs, and $\mu\text{P}$ Width Scaling

Without non-polynomial activations, composing $L$ dense matrices collapses algebraically into a single linear operator $\mathbf{W}_L \cdots \mathbf{W}_1$. Legacy squashing nonlinearities ($\sigma(x)$ and $\tanh(x)$) saturate as $|x| \to \infty$; because $\sup_x \sigma'(x) = \frac{1}{4}$, unnormalized sigmoid stacks attenuate backward adjoints by at least $4^{-L}$. Modern architectures balance non-saturation, smooth Hessian curvature, and multiplicative bilinear gating:

| Activation | Analytic Definition | Derivative & Curvature | Saturation / Dead-Unit Profile & Adoption |
| :--- | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | $f'(x) = \mathbb{I}[x > 0]$; $C^0$ kink at $0$ | Exact sparsity; **dying ReLUs** ($f'(x) = 0$ for $x < 0$) permanently kill negatively shifted units. Classic CNNs. |
| **GELU** | $x\Phi(x) = \frac{x}{2}\!\left(1 + \mathrm{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)$ | $f'(x) = \Phi(x) + x\phi(x)$; $C^\infty$; negative on $(-\infty, -0.752)$ (min near $x \approx -1.41$, $\to 0^-$ as $x \to -\infty$) | Smooth Gaussian expectation of stochastic masking; non-zero negative trough enables dead-unit recovery. `ViT`, `ConvNeXt`, `GPT-2`. |
| **SiLU / Swish** | $x\sigma(x) = \frac{x}{1 + e^{-x}}$ | $f'(x) = \sigma(x)(1 + x(1 - \sigma(x)))$; $C^\infty$ | Self-gated, unbounded above, bounded below ($\ge -0.278$). Diffusion U-Nets, modern vision backbones. |
| **SwiGLU** | $(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u)\mathbf{W}_d$ | Product rule creates dual additive VJP paths | Data-dependent bilinear gating cuts perplexity per FLOP; uses $3$ matrices ($\frac{8}{3}d$ hidden width). `Llama`, `Qwen`, `DeepSeek`. |

Preventing exponential signal explosion or collapse at Step 0 requires matching initial weight variance to the chosen nonlinearity. Consider pre-activation $z_i^{(l)} = \sum_{j=1}^{n_{\mathrm{in}}} W_{ij}^{(l)} x_j^{(l)}$ ($i = 1, \dots, n_{\mathrm{out}}$), where weights $W_{ij}^{(l)}$ are i.i.d. zero-mean and independent of uncorrelated zero-mean inputs $x_j^{(l)}$. Forward second moments propagate via $\mathrm{Var}(z_i^{(l)}) = n_{\mathrm{in}}\,\mathrm{Var}(W^{(l)})\,\mathbb{E}[(x^{(l)})^2]$. For odd locally linear activations satisfying $f(0) = 0, f'(0) = 1$, $\mathbb{E}[(x^{(l)})^2] \approx \mathrm{Var}(z^{(l-1)})$, so unit forward gain demands $n_{\mathrm{in}}\mathrm{Var}(W^{(l)}) = 1$, while unit backward adjoint gain across $\bar{x}_j^{(l)} = \sum_{i=1}^{n_{\mathrm{out}}} W_{ij}^{(l)}\bar{z}_i^{(l)}$ demands $n_{\mathrm{out}}\mathrm{Var}(W^{(l)}) = 1$; taking their harmonic compromise yields **Xavier / Glorot Initialization**:

$$
\mathrm{Var}(W_{\mathrm{Xavier}}) = \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}} \quad \Longrightarrow \quad W_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}\right) \;\;\text{or}\;\; \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\mathrm{in}} + n_{\mathrm{out}}}}, +\sqrt{\frac{6}{n_{\mathrm{in}} + n_{\mathrm{out}}}}\right)
$$

When $x_j^{(l)} = \mathrm{ReLU}(z_j^{(l-1)})$, however, zeroing the negative half of symmetric zero-mean density $p(z)$ halves the raw second moment—$\mathbb{E}[(x_j^{(l)})^2] = \int_0^\infty z^2 p(z)\,dz = \frac{1}{2}\mathrm{Var}(z^{(l-1)})$—causing fan-in Xavier ($1/n_{\mathrm{in}}$) to shrink signal energy by $2^{-30} \approx 10^{-9}$ across 30 layers! Enforcing $\frac{1}{2}n_{\mathrm{in}}\mathrm{Var}(W^{(l)}) = 1$ yields **Kaiming / He Initialization** (and its LeakyReLU slope-$\alpha$ generalization):

$$
\mathrm{Var}(W_{\mathrm{Kaiming}}) = \frac{2}{n_{\mathrm{in}}}, \qquad \mathrm{Var}(W_{\mathrm{LeakyReLU}}) = \frac{2}{(1 + \alpha^2)n_{\mathrm{in}}}
$$

Xavier and Kaiming define **Standard Parameterization (`SP`)**, which calibrates variances at Step 0 yet breaks dynamically as model width $d_{\mathrm{model}} \to \infty$: after just one `AdamW` update of size $\eta$, $d_{\mathrm{model}}$ correlated weight increments $\Delta\mathbf{W} \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{model}}}$ align constructively with incoming activations, shifting hidden features by $\|\Delta\mathbf{h}\|_{\mathrm{RMS}} = \Theta(\eta\, d_{\mathrm{model}})$ and forcing optimal learning rates downward as width grows. **Maximal Update Parameterization ($\mu\text{P}$, Yang et al., 2022)** enforces width-invariant feature learning $\frac{1}{\sqrt{d_{\mathrm{model}}}}\|\Delta\mathbf{h}_l\|_2 = \Theta(1)$ at every training step by decoupling input, hidden, and readout scaling:

1. **2D Hidden Matrices ($\mathbf{W}_{\mathrm{hidden}} \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{model}}}$):** Initialize $\mathrm{Var}(W_{\mathrm{hidden}}) = \sigma_0^2 / d_{\mathrm{model}}$ and scale **`AdamW` learning rates inversely with width**, $\eta_{\mathrm{hidden}} = \eta_0 / d_{\mathrm{model}}$ (scaling attention logits by $1 / d_k$ rather than $1 / \sqrt{d_k}$ whenever head dimension $d_k$ scales with width).
2. **Input Embeddings & Output Readout:** Keep input embedding initialization variance and `AdamW` learning rate width-invariant at $\Theta(1)$ ($\eta_{\mathrm{emb}} = \eta_0$), while scaling the unembedding readout projection (or output logit multiplier) by $1 / d_{\mathrm{model}}$ so Step-1 logit updates remain $\Theta(1)$.

### Worked Numerical Example 8.1 — Zero-Shot $\mu\text{P}$ Width Transfer ($512 \to 8{,}192$)

Suppose an LLM team tunes a cheap $40\text{M}$-parameter proxy Transformer at width $d_{\mathrm{proxy}} = 512$ (reference width multiplier $m_d = d_{\mathrm{model}} / d_{\mathrm{proxy}} = 1$), finding optimal `AdamW` learning rate $\eta_0 = 2.0 \times 10^{-3}$, init standard deviation $\sigma_0 = 0.02$, and output logit multiplier $\alpha_{\mathrm{out},0} = 1.0$. Scaling $16\times$ in width to a $70\text{B}$-class backbone with $d_{\mathrm{target}} = 8{,}192$ ($m_d = 8{,}192 / 512 = 16$) under naive `SP` ($\eta = 2.0 \times 10^{-3}$ everywhere) inflates Step-1 hidden updates $16\times$ into immediate divergence. Applying relative $\mu\text{P}$ ($m_d = 16$) keeps input embeddings at $(\sigma_{\mathrm{emb}} = 0.02,\; \eta_{\mathrm{emb}} = 2.0 \times 10^{-3})$, scales every 2D hidden projection (`QKV`, `O`, `SwiGLU`) to $\sigma_{\mathrm{hidden}} = 0.02 / \sqrt{16} = \mathbf{0.005}$ and $\eta_{\mathrm{hidden}} = (2.0 \times 10^{-3}) / 16 = \mathbf{1.25 \times 10^{-4}}$, and sets the unembedding readout logit multiplier to $1 / 16 = \mathbf{0.0625}$—transferring the proxy optimum **zero-shot** without full-scale hyperparameter sweeps.

## 8.3 Non-Convex Curvature, Decoupled AdamW, Muon, and WSD Schedules

Chapter 4 solved deterministic convex problems using Nesterov Accelerated Gradient and `L-BFGS` line searches over positive semi-definite Hessians. Deep networks violate every assumption of those solvers: their Hessians are strongly indefinite ($\lambda_{\min} < 0 < \lambda_{\max}$), local curvature varies by orders of magnitude across heterogeneous parameter blocks (sparse token embeddings, attention projections, bilinear `SwiGLU` gates, and 1D normalization gains), and stochastic mini-batch sampling injects heavy-tailed gradient noise that corrupts finite-difference `L-BFGS` secant pairs $(\mathbf{s}_t, \mathbf{y}_t)$. Random matrix theory reveals that high-loss critical points $\nabla\mathcal{L}(\boldsymbol{\theta}^*) = \mathbf{0}$ in million- or billion-parameter spaces are overwhelmingly **strict saddle points** (escaped rapidly by mini-batch noise) rather than bad local minima; the true optimization bottleneck is **extreme Hessian ill-conditioning** ($\kappa(\mathbf{H}) \gg 10^5$), where unpreconditioned SGD must hold $\eta < 2 / \lambda_{\max}$ to avoid diverging across steep canyon walls while stalling along flat valleys. Momentum ($\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t$) cancels oscillating cross-wall components, and diagonal second-moment tracking ($\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t \odot \mathbf{g}_t$ in `RMSProp` and `Adam`) rescales coordinates inversely by local root-mean-square gradient magnitude.

For plain SGD, adding $L_2$ weight penalty $\tilde{\mathcal{L}}(\boldsymbol{\theta}) = \mathcal{L}(\boldsymbol{\theta}) + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$ shifts gradients to $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda\boldsymbol{\theta}_t$ and produces $\boldsymbol{\theta}_{t+1} = (1 - \eta\lambda)\boldsymbol{\theta}_t - \eta\mathbf{g}_t$—identical to weight decay. **Proposition (Loshchilov & Hutter, 2019):** *Under any non-identity adaptive preconditioner $\mathbf{P}_t = \mathrm{diag}(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$, $L_2$ regularization and decoupled weight decay are strictly inequivalent.* Feeding $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda\boldsymbol{\theta}_t$ into Adam's linear bias-corrected EMA operator $\mathcal{M}_t(\mathbf{u}) = \frac{1 - \beta_1}{1 - \beta_1^t}\sum_{\tau=1}^t \beta_1^{t-\tau}\mathbf{u}_\tau$ splits the numerator into $\hat{\mathbf{m}}_t^{\tilde{\mathcal{L}}} = \hat{\mathbf{m}}_t^{\mathcal{L}} + \lambda\widehat{\boldsymbol{\theta}}_t$ ($\widehat{\boldsymbol{\theta}}_t = \mathcal{M}_t(\boldsymbol{\theta}) \approx \boldsymbol{\theta}_t$) while contaminating the second moment with $\tilde{g}_{t,i}^2 = g_{t,i}^2 + 2\lambda g_{t,i}\theta_{t,i} + \lambda^2\theta_{t,i}^2$:

$$
\boldsymbol{\theta}_{t+1}^{\mathrm{Adam}+L_2} \approx \left(\mathbf{I} - \eta\lambda\,\mathrm{diag}\!\left(\frac{1}{\sqrt{\hat{\mathbf{v}}_t^{\tilde{\mathcal{L}}}} + \epsilon}\right)\right)\boldsymbol{\theta}_t - \eta \frac{\hat{\mathbf{m}}_t^{\mathcal{L}}}{\sqrt{\hat{\mathbf{v}}_t^{\tilde{\mathcal{L}}}} + \epsilon}
$$

Compare this update coordinate-by-coordinate against **AdamW (Decoupled Weight Decay)**, which computes $\hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ strictly from the unregularized loss gradient $\mathbf{g}_t = \nabla_{\boldsymbol{\theta}}\mathcal{L}(\boldsymbol{\theta}_t)$:

$$
\boldsymbol{\theta}_{t+1}^{\mathrm{AdamW}} = (1 - \eta \lambda)\boldsymbol{\theta}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
$$

In `Adam + L2`, coordinate $i$ shrinks at rate $\frac{\eta\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}$: heavily active weights ($\hat{v}_{t,i} \gg 1$) receive negligible regularization while rarely updated weights ($\hat{v}_{t,i} \ll 1$) decay aggressively, coupling optimal $\lambda$ tightly to $\eta$. `AdamW` applies uniform isotropic shrinkage $\eta\lambda$ across all decayed 2D matrices (`weight_decay = 0.0` must still be enforced on 1D normalization gains, biases, and embeddings, paired with $\beta_2 = 0.95$ so $\mathbf{v}_t$ recovers from outlier gradient batches in $\sim 20$ steps rather than $\sim 1{,}000$ steps at $\beta_2 = 0.999$).

Diagonal preconditioners ignore row-and-column correlations inside 2D weight matrices $\mathbf{W} \in \mathbb{R}^{m \times n}$. Kronecker-factored **Shampoo** tracks left and right Gram accumulators ($\mathbf{W}_{t+1} = \mathbf{W}_t - \eta\mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$), while **Muon (Momentum Orthogonalized by Newton-Schulz)** replaces 2D Nesterov momentum $\mathbf{M}_t = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$ directly with its semi-orthogonal polar factor $\mathbf{U}\mathbf{V}^\top$ via $5$ `BF16` quintic **Newton-Schulz** polynomial iterations ($a = 3.4445, b = -4.7750, c = 2.0315$). Iteration **must** open with **Frobenius normalization** $\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + \epsilon)$ so every singular value satisfies $\sigma_i(\mathbf{X}_0) \le 1$ (without normalization, any $\sigma_i > 1.264$ diverges rapidly to $\infty$ under the quintic map). On rectangular matrices, forming the smaller $\min(m, n) \times \min(m, n)$ Gram product minimizes FLOPs: when $m \le n$, set $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top \in \mathbb{R}^{m \times m}$ and $\mathbf{X}_{k+1} = a\mathbf{X}_k + (b\mathbf{A}_k + c\mathbf{A}_k^2)\mathbf{X}_k$; when $m > n$, set $\mathbf{A}_k = \mathbf{X}_k^\top \mathbf{X}_k \in \mathbb{R}^{n \times n}$ and $\mathbf{X}_{k+1} = a\mathbf{X}_k + \mathbf{X}_k(b\mathbf{A}_k + c\mathbf{A}_k^2)$, equalizing all active singular update directions without SVD while keeping 1D norms, embeddings, and readout heads on `AdamW`. Finally, across training time $t$, modern pretraining pairs **Linear Warmup** ($\eta_t = \eta_{\max}\frac{t}{T_w}$, preventing uncalibrated Step-1 sign-SGD jumps when $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$) not only with fixed-horizon **Cosine Annealing**, but increasingly with **Warmup-Stable-Decay (`WSD`)**—holding a constant $\eta_{\max}$ plateau across $80\%\text{--}90\%$ of tokens and triggering a rapid $10\%\text{--}20\%$ cooldown ($1 - \sqrt{\tau}$ or linear decay alongside high-quality annealing data) from any intermediate checkpoint without locking total token budget $T$ upfront.

### Listing 8.1 — Micro-Tensor Reverse-Mode VJP Engine, Decoupled AdamW, and Muon Orthogonalizer

```python
from collections.abc import Callable
import math
import torch
from torch import Tensor
from torch.optim import Optimizer


class VJPNode:
    """Minimal reverse-mode tensor autograd node demonstrating cached primals and O(1)-pass VJP."""

    def __init__(
        self,
        data: Tensor,
        parents: tuple["VJPNode", ...] = (),
        vjp: Callable[..., tuple[Tensor, ...]] | None = None,
    ) -> None:
        self.data = data
        self.grad: Tensor | None = None
        self._parents = parents
        self._vjp = vjp

    def matmul(self, other: "VJPNode") -> "VJPNode":
        def _matmul_vjp(g: Tensor) -> tuple[Tensor, Tensor]:
            grad_self = g @ other.data.mT
            grad_other = self.data.mT @ g
            if self.data.ndim < grad_self.ndim:
                grad_self = grad_self.sum(dim=tuple(range(grad_self.ndim - self.data.ndim)))
            if other.data.ndim < grad_other.ndim:
                grad_other = grad_other.sum(dim=tuple(range(grad_other.ndim - other.data.ndim)))
            return grad_self, grad_other

        return VJPNode(self.data @ other.data, parents=(self, other), vjp=_matmul_vjp)

    def silu(self) -> "VJPNode":
        sig = torch.sigmoid(self.data)
        deriv = sig * (1.0 + self.data * (1.0 - sig))
        return VJPNode(self.data * sig, parents=(self,), vjp=lambda g: (g * deriv,))

    def sum(self) -> "VJPNode":
        return VJPNode(
            self.data.sum(),
            parents=(self,),
            vjp=lambda g: (g.expand_as(self.data).clone(),),
        )

    def backward(self) -> None:
        assert self.data.numel() == 1, "backward() requires a scalar output node (numel == 1)"
        topo: list[VJPNode] = []
        seen: set[int] = set()

        def _visit(n: VJPNode) -> None:
            if id(n) not in seen:
                seen.add(id(n))
                for p in n._parents:
                    _visit(p)
                topo.append(n)

        _visit(self)
        for n in topo:
            n.grad = None
        self.grad = torch.ones_like(self.data)
        for node in reversed(topo):
            if node._vjp is not None and node.grad is not None:
                for parent, p_grad in zip(node._parents, node._vjp(node.grad)):
                    parent.grad = p_grad if parent.grad is None else parent.grad + p_grad


def muon_newton_schulz(m_buf: Tensor, steps: int = 5, eps: float = 1e-7) -> Tensor:
    """Frobenius-normalized quintic Newton-Schulz orthogonalizer using min(m, n) Gram products."""
    assert m_buf.ndim == 2, "Muon orthogonalization applies strictly to 2D hidden matrices"
    a, b, c = 3.4445, -4.7750, 2.0315
    x = m_buf.bfloat16()
    x = x / (x.norm() + eps)  # Bound all initial singular values <= 1
    m_rows, n_cols = x.shape
    for _ in range(steps):
        if m_rows <= n_cols:
            gram = x @ x.mT
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        else:
            gram = x.mT @ x
            x = a * x + x @ (b * gram + c * (gram @ gram))
    return x.to(m_buf.dtype)


class DecoupledAdamW(Optimizer):
    """Reference PyTorch AdamW separating isotropic weight shrinkage from preconditioned moments."""

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None) -> Tensor | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]

                m.lerp_(p.grad, 1.0 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1.0 - b2)
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)  # Decoupled shrinkage outside (sqrt(v_hat) + eps)

                denom = (v.sqrt() / math.sqrt(1.0 - b2**t)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1.0 - b1**t))
        return loss


if __name__ == "__main__":
    torch.manual_seed(7)
    x_ref = torch.randn(4, 5, requires_grad=True)
    w_ref = torch.randn(5, 3, requires_grad=True)
    ((x_ref @ w_ref) * torch.sigmoid(x_ref @ w_ref)).sum().backward()

    x_vjp, w_vjp = VJPNode(x_ref.detach().clone()), VJPNode(w_ref.detach().clone())
    x_vjp.matmul(w_vjp).silu().sum().backward()
    assert x_vjp.grad is not None and w_vjp.grad is not None
    assert torch.allclose(x_vjp.grad, x_ref.grad, atol=1e-6) and torch.allclose(w_vjp.grad, w_ref.grad, atol=1e-6)

    ortho = muon_newton_schulz(torch.randn(8, 16) * 50.0)
    sv = torch.linalg.svdvals(ortho.float())
    assert float(sv.max()) < 1.25 and float(sv.min()) > 0.65

    param = torch.nn.Parameter(torch.tensor([2.0, -1.0]))
    param.grad = torch.tensor([0.4, -0.2])
    DecoupledAdamW([param], lr=1e-2, weight_decay=0.1).step()
    assert float(param.norm()) < float(torch.tensor([2.0, -1.0]).norm())
```

> **Production Postmortem — Weight Decay Coupled Inside Adaptive Denominators:** During a $7\text{B}$-parameter code-LLM pretraining run on $128$ GPUs, a systems team implemented a custom fused optimizer kernel that added `wd * p` directly into the raw gradient buffer `g` prior to updating Adam moments (`Adam + L2` rather than `AdamW`), passed all parameters in a single `param_group` with `weight_decay = 0.10`, and retained PyTorch's default `betas = (0.9, 0.999)`. By $40\text{B}$ tokens, validation perplexity lagged an open baseline by $11\%$, attention logit magnitudes drifted past $95.0$, and loss stalled for $900$ steps after every noisy HTML batch. Plotting per-tensor weight norms against second-moment accumulators explained the entire degradation: high-gradient `QKV` rows carried large $\sqrt{\hat{v}_{t,i}}$, slashing their effective coupled decay $\eta\lambda / \sqrt{\hat{v}_{t,i}}$ by $40\times$ and allowing attention projections to grow unchecked, while penalizing 1D `RMSNorm` gain vectors (`p.ndim == 1`) crushed layer scales toward $0.18$ and forced upstream 2D matrices to inflate Frobenius norms solely to compensate. Meanwhile, $\beta_2 = 0.999$ held $\mathbf{v}_t$ artificially elevated for roughly $1{,}000$ steps after every noisy HTML spike. Decoupling `p.mul_(1.0 - lr * wd)` outside the adaptive denominator, exempting 1D norms/biases and embeddings from weight decay (`wd = 0.0`), and setting `beta2 = 0.95` under a `WSD` schedule recovered all $11\%$ perplexity and eliminated post-spike stalls.

## Key Engineering Takeaways

1. **Reverse-Mode VJP Symmetry and Activation Memory:** Scalar-loss backpropagation recovers $\nabla_{\boldsymbol{\theta}}\mathcal{L} \in \mathbb{R}^P$ in $O(1)$ backward sweep ($1$ forward + $2$ backward `GEMM`s $\implies 3\times$ forward FLOPs), trading compute for $O(L)$ HBM activation caching (reducible to $O(\sqrt{L})$ via checkpointing; never mutate cached tensors in place).
2. **Match Initialization to Activation Moments and Width ($\mu\text{P}$):** Pair locally linear activations with `Xavier` ($\frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}$), rectified/gated stacks with `Kaiming` ($\frac{2}{n_{\mathrm{in}}}$) and $1 / \sqrt{2L}$ residual output scaling, and multi-scale sweeps with $\mu\text{P}$ ($\eta_{\mathrm{hidden}} = \eta_0 / d_{\mathrm{model}}$, $\eta_{\mathrm{emb}} = \eta_0$, $1 / d_{\mathrm{model}}$ readout scaling) for zero-shot hyperparameter transfer.
3. **Decouple Regularization and Precondition 2D Spectra:** Use decoupled `AdamW` ($\beta_2 = 0.95$, `wd = 0.0` on 1D norms/biases/embeddings) or Frobenius-normalized Newton-Schulz `Muon` (forming the smaller $\min(m, n)$ Gram matrix on 2D hidden weights) paired with Linear Warmup and `WSD` schedules.

Well-conditioned Step-0 initialization and preconditioned updates launch optimization cleanly, yet stacking $32$ to $128+$ layers introduces multiplicative Jacobian chains, internal activation scale drift, attention entropy collapse, reduced-precision mantissa underflow, and HBM bandwidth bottlenecks. Chapter 9 builds the structural and numerical armor that keeps hundred-layer networks stable at full accelerator throughput: residual identity highways, `BF16`-preserving `RMSNorm`, exact `RoPE`-invariant `QK-Norm` bounds, `FP8` dual formats, and `torch.compile` Triton SRAM kernel fusion.

## Exercises

**Exercise 8.1 (Forward JVP vs. Reverse VJP FLOP Budget and Activation Checkpointing):** Consider an $L = 32$-layer dense feed-forward stack (excluding embeddings) where each layer multiplies $\mathbf{X}_l \in \mathbb{R}^{B \times d}$ ($B = 2{,}048$ tokens, $d = 4{,}096$) by $\mathbf{W}_l \in \mathbb{R}^{d \times d}$, counting one $(m \times k) \cdot (k \times n)$ GEMM as $2 m k n$ FLOPs. (a) Compute total parameter count $P$, exact forward-pass FLOPs across all $32$ layers, exact reverse-mode VJP backward FLOPs (summing $\nabla_{\mathbf{X}_l}\mathcal{L}$ and $\nabla_{\mathbf{W}_l}\mathcal{L}$), and the number of forward-equivalent tangent sweeps forward-mode JVP would require to assemble $\nabla_{\boldsymbol{\theta}}\mathcal{L} \in \mathbb{R}^P$. (b) Compute the HBM bytes required to cache all $32$ input tensors $\mathbf{X}_l$ in `BF16` ($2$ bytes/element), and compute peak cached activation memory and total forward+backward FLOPs when $\sqrt{L}$-style checkpointing stores only every $4\text{th}$ layer boundary ($8$ checkpoints) and recomputes $4$-layer segments during backpropagation.

**Exercise 8.2 (LeakyReLU Kaiming Variance Proof and Coupled Adam+L2 Decay Distortion):** (a) Assuming a symmetric zero-mean pre-activation density $p(z) = p(-z)$, derive the exact Step-0 variance-preserving weight variance $\mathrm{Var}(W)$ for a layer of fan-in $n_{\mathrm{in}}$ following `LeakyReLU` $f(z) = \max(\alpha z, z)$ ($\alpha \in [0, 1)$), and compute the multiplicative signal-variance collapse across $L = 24$ layers when fan-in Xavier $\mathrm{Var}(W) = 1 / n_{\mathrm{in}}$ is mistakenly paired with standard `ReLU` ($\alpha = 0$). (b) At step $t$ with $\eta = 10^{-3}$, $\lambda = 0.10$, and $\epsilon = 10^{-8}$, compute and compare the single-step multiplicative weight decay applied to an active coordinate ($\sqrt{\hat{v}_{t,1}} = 2.0$) versus a dormant coordinate ($\sqrt{\hat{v}_{t,2}} = 10^{-4}$) under coupled `Adam + L2` versus decoupled `AdamW`.

**Exercise 8.3 (Muon Newton-Schulz Convergence, Rectangular Gram FLOPs, and $\mu\text{P}$ Transfer):** A `SwiGLU` projection momentum matrix $\mathbf{M}_t \in \mathbb{R}^{4096 \times 11008}$ ($m = 4{,}096, n = 11{,}008$) is orthogonalized via $5$ quintic Newton-Schulz iterations ($a = 3.4445, b = -4.7750, c = 2.0315$). (a) Write the scalar singular-value polynomial $\phi(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ induced on each singular value of $\mathbf{X}_k$, evaluate $\phi(0.5)$ and $\phi(2.0)$, and prove why Frobenius normalization $\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + \epsilon)$ guarantees $\sigma_{\max}(\mathbf{X}_0) < 1$. (b) Compute the exact FLOPs saved across $5$ iterations by forming left Gram matrices $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top \in \mathbb{R}^{4096 \times 4096}$ instead of right Gram matrices $\mathbf{X}_k^\top \mathbf{X}_k \in \mathbb{R}^{11008 \times 11008}$. (c) Given $\mu\text{P}$ proxy tuning at $d_{\mathrm{proxy}} = 1{,}024$ yielding optimal `AdamW` rates $\eta_{\mathrm{emb}} = \eta_{\mathrm{hidden,proxy}} = 8.0 \times 10^{-4}$, compute the zero-shot transferred learning rates at $d_{\mathrm{target}} = 4{,}096$.
