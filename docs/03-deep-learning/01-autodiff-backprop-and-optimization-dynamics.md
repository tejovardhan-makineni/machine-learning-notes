# Chapter 3.1: Automatic Differentiation, Backpropagation & Optimization Dynamics

Training a deep neural network solves a high-dimensional, non-convex empirical risk minimization problem $\min_{\boldsymbol{\theta} \in \mathbb{R}^P} \mathcal{L}(\boldsymbol{\theta})$, where parameter counts $P$ routinely span $10^7$ to $10^{12}$.
First-order gradient optimization is computationally tractable at this scale only because of a foundational asymmetry in reverse-mode automatic differentiation: evaluating the exact gradient $\nabla_{\boldsymbol{\theta}} \mathcal{L} \in \mathbb{R}^P$ of a scalar objective costs at most $2\times\text{--}3\times$ the floating-point operations required to evaluate $\mathcal{L}(\boldsymbol{\theta})$ itself.

---

## 1. Computational Graphs: Forward-Mode (JVP) vs. Reverse-Mode (VJP) AD

Any differentiable program $f: \mathbb{R}^{d_{\mathrm{in}}} \to \mathbb{R}^{d_{\mathrm{out}}}$ decomposes into a directed acyclic **computational graph** (Wengert list) of elementary primitives $v_i = \phi_i(v_{\mathrm{pa}(i)})$ for $i = 1, \dots, M$, where $v_{1 - d_{\mathrm{in}}, \dots, 0}$ denote inputs $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{in}}}$ and terminal nodes form $\mathbf{y} \in \mathbb{R}^{d_{\mathrm{out}}}$.

Unlike **numerical differentiation** via finite differences $\frac{f(\mathbf{x} + h\mathbf{e}_j) - f(\mathbf{x})}{h}$—which demands $O(d_{\mathrm{in}})$ forward passes and suffers catastrophic floating-point cancellation as $h \to 0$—and **symbolic differentiation**—which triggers exponential expression swell across shared subgraphs—**Automatic Differentiation (AD)** applies the chain rule directly to intermediate numerical values at machine precision.

### Forward-Mode AD: Jacobian-Vector Products (JVP)

Forward-mode AD fixes an input tangent seed $\mathbf{u} \in \mathbb{R}^{d_{\mathrm{in}}}$ and propagates directional derivatives $\dot{v}_i = \frac{\partial v_i}{\partial \mathbf{x}} \mathbf{u}$ synchronously alongside primal evaluations $v_i$ (algebraically equivalent to evaluating $f(\mathbf{x} + \epsilon \mathbf{u})$ over dual numbers where $\epsilon^2 = 0$):

$$
\dot{v}_i = \sum_{j \in \mathrm{pa}(i)} \frac{\partial \phi_i}{\partial v_j} \dot{v}_j
$$

* **Single-pass operator**: Computes one **Jacobian-Vector Product (JVP)** $\mathbf{J}_f(\mathbf{x}) \mathbf{u} \in \mathbb{R}^{d_{\mathrm{out}}}$.
* **Memory footprint**: $O(1)$ graph overhead—primals and tangents can be freed as soon as child nodes finish executing.
* **Full Jacobian cost**: Seeding standard basis vectors $\mathbf{u} = \mathbf{e}_1, \dots, \mathbf{e}_{d_{\mathrm{in}}}$ requires **$O(d_{\mathrm{in}})$ passes**.
  For a $7\text{B}$-parameter LLM ($d_{\mathrm{in}} = 7 \times 10^9$, $d_{\mathrm{out}} = 1$), forward-mode AD would require seven billion forward evaluations for a single optimizer step.

### Reverse-Mode AD (Backpropagation): Vector-Jacobian Products (VJP)

Reverse-mode AD decouples execution into two sweeps over the DAG:
1. **Forward primal sweep**: Evaluates every primitive $v_i$ and caches intermediate activations needed by local derivatives on an execution tape.
2. **Backward adjoint sweep**: Following the column-gradient convention of [Chapter 1.1](../01-foundations/01-linear-algebra-and-calculus.md) (where $\nabla_{\mathbf{x}}\mathcal{L} \in \mathbb{R}^{d_{\mathrm{in}}}$ matches the primal shape of $\mathbf{x}$ and $\mathbf{J}_f(\mathbf{x}) = \frac{\partial f(\mathbf{x})}{\partial \mathbf{x}} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$), seeding an output cotangent column vector $\mathbf{w} \in \mathbb{R}^{d_{\mathrm{out}}}$ accumulates **adjoints** $\bar{v}_j = \frac{\partial (\mathbf{w}^\top \mathbf{y})}{\partial v_j}$ in reverse topological order:

$$
\bar{v}_j = \sum_{i \in \mathrm{ch}(j)} \left(\frac{\partial \phi_i}{\partial v_j}\right)^\top \bar{v}_i
$$

* **Single-pass operator**: Computes one **Vector-Jacobian Product (VJP)** $\mathbf{J}_f(\mathbf{x})^\top \mathbf{w} \in \mathbb{R}^{d_{\mathrm{in}}}$ (equivalently, row derivative $\mathbf{w}^\top \mathbf{J}_f(\mathbf{x}) \in \mathbb{R}^{1 \times d_{\mathrm{in}}}$), requiring **$O(d_{\mathrm{out}})$ passes** for the full Jacobian.
* **Why Deep Learning Scales**: Empirical risk minimization optimizes a **scalar loss** $\mathcal{L} \in \mathbb{R}$ ($d_{\mathrm{out}} = 1$).
  Seeding $\bar{\mathcal{L}} = 1$ yields the entire $P$-dimensional parameter gradient $\nabla_{\boldsymbol{\theta}} \mathcal{L} \in \mathbb{R}^P$ in **$O(d_{\mathrm{out}}) = O(1)$ backward pass**!
  Each batched row-major linear layer $\mathbf{Y} = \mathbf{X}\mathbf{W}$ ($\mathbf{X} \in \mathbb{R}^{B \times d_{\mathrm{in}}}$, $\mathbf{W} \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$) executes one forward GEMM and two backward VJP GEMMs ($\nabla_{\mathbf{X}}\mathcal{L} = (\nabla_{\mathbf{Y}}\mathcal{L})\mathbf{W}^\top$ and $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top \nabla_{\mathbf{Y}}\mathcal{L}$), explaining the universal $3\times$ training-to-inference FLOP ratio ($6 N_{\mathrm{params}} D_{\mathrm{tokens}}$ vs. $2 N_{\mathrm{params}} D_{\mathrm{tokens}}$ for a dense model of $N_{\mathrm{params}}$ non-embedding parameters trained over $D_{\mathrm{tokens}}$ tokens; see [Chapter 4.2](../04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md)).
* **The Activation Memory Trade-off**: Intermediate forward activations $\mathbf{X}$ must remain resident in GPU HBM until consumed by $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top \nabla_{\mathbf{Y}}\mathcal{L}$, causing training memory to grow linearly with depth $O(L)$ (reducible to $O(\sqrt{L})$ via **activation checkpointing** at $+33\%$ recomputation FLOPs).

```mermaid
flowchart LR
    subgraph Forward["Forward Primal Sweep (Caches X, Y, A in HBM)"]
        direction LR
        XW["X, W"] -->|"Y = X @ W"| Y["Y"]
        Y -->|"A = phi(Y)"| A["A"]
        A -->|"L = loss(A, T)"| L["Scalar Loss L (d_out = 1)"]
    end
    subgraph Backward["Reverse VJP Sweep (O(1) Pass for Full Gradient)"]
        direction RL
        DL["dL/dL = 1"] -->|"grad_A = grad_A(L)"| DA["grad_A"]
        DA -->|"grad_Y = grad_A * phi'(Y)"| DY["grad_Y"]
        DY -->|"grad_W = X^T @ grad_Y, grad_X = grad_Y @ W^T"| DX["grad_W, grad_X"]
    end
    L -.->|"Seed Scalar Adjoint = 1"| DL
```

---

## 2. Nonlinear Activation Functions

Without non-polynomial activations, composing $L$ linear layers collapses algebraically into a single rank-constrained matrix $\mathbf{W}_L \cdots \mathbf{W}_1$.
Modern activation selection balances **non-saturation**, **smooth Hessian curvature**, and **multiplicative gating**:

| Activation | Formula | Derivative & Smoothness | Saturation / Dead-Unit Behavior & Primary Adoption |
| :--- | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | $f'(x) = \mathbb{I}[x > 0]$; $C^0$ kink at $0$ | Unbounded for $x > 0$, exact sparsity; **Dying ReLUs**: $f'(x) = 0$ identically for $x < 0$ kills units permanently after negative bias shifts. Classic CNNs. |
| **GELU** | $x \Phi(x) = \frac{x}{2}\!\left(1 + \mathrm{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)$ | $f'(x) = \Phi(x) + x\phi(x)$; $C^\infty$ smooth; negative on $(-\infty, -0.752)$ (strongest near $x \approx -1.41$, decaying to $0^-$ as $x \to -\infty$) | Smooth probabilistic expectation of stochastic zero-masking; non-zero negative gradient allows dead-unit recovery. `BERT`, `GPT-2`, `ViT`, `ConvNeXt`. |
| **SiLU / Swish** | $x \sigma(x) = \frac{x}{1 + e^{-x}}$ | $f'(x) = \sigma(x)(1 + x(1 - \sigma(x)))$; $C^\infty$ smooth | Self-gated, unbounded above, bounded below ($\ge -0.278$); smooth landscape accelerates deep convergence. Diffusion U-Nets, modern vision backbones. |
| **SwiGLU** | $(\mathrm{SiLU}(\mathbf{x}\mathbf{W}_g) \odot \mathbf{x}\mathbf{W}_u)\mathbf{W}_d$ | Bilinear product rule creates dual additive gradient paths | Multiplicative data-dependent gating sharply improves perplexity per FLOP; uses $3$ matrices ($\frac{8}{3}d$ width). Standard FFN in `Llama`, `Qwen`, `DeepSeek`. |

Legacy saturating squashing functions ($\sigma(x)$ and $\tanh(x)$) flatten asymptotically as $|x| \to \infty$; since $\sup_x \sigma'(x) = \frac{1}{4}$, unnormalized sigmoid stacks attenuate gradients by at least $4^{-L}$.

---

## 3. Variance-Preserving Initialization Derivations

Consider a dense pre-activation $z_i^{(l)} = \sum_{j=1}^{n_{\mathrm{in}}} W_{ij}^{(l)} x_j^{(l)}$ ($i = 1, \dots, n_{\mathrm{out}}$) at Step 0, where weights $W_{ij}^{(l)}$ are i.i.d. with $\mathbb{E}[W_{ij}^{(l)}] = 0$, inputs $x_j^{(l)}$ are mutually uncorrelated with $\mathbb{E}[x_j^{(l)}] = 0$, and weights are independent of inputs.
Then $\mathbb{E}[z_i^{(l)}] = 0$ and the forward second moment satisfies:

$$
\mathrm{Var}\!\left(z_i^{(l)}\right) = \sum_{j=1}^{n_{\mathrm{in}}} \mathbb{E}\!\left[\left(W_{ij}^{(l)}\right)^2\right] \mathbb{E}\!\left[\left(x_j^{(l)}\right)^2\right] = n_{\mathrm{in}} \,\mathrm{Var}\!\left(W^{(l)}\right) \mathbb{E}\!\left[\left(x^{(l)}\right)^2\right]
$$

### Xavier / Glorot Initialization (Symmetric Locally-Linear Activations)

For odd symmetric activations satisfying $f(0) = 0$ and $f'(0) = 1$ (e.g., $\tanh$ near the origin), $x_j^{(l)} \approx z_j^{(l-1)}$, giving $\mathbb{E}[(x^{(l)})^2] = \mathrm{Var}(z^{(l-1)})$.
Preserving forward activation variance ($\mathrm{Var}(z^{(l)}) = \mathrm{Var}(z^{(l-1)})$) requires $n_{\mathrm{in}} \mathrm{Var}(W^{(l)}) = 1$.
Symmetrically, backward adjoint propagation $\bar{x}_j^{(l)} = \sum_{i=1}^{n_{\mathrm{out}}} W_{ij}^{(l)} \bar{z}_i^{(l)}$ yields $\mathrm{Var}(\bar{x}^{(l)}) = n_{\mathrm{out}} \mathrm{Var}(W^{(l)}) \mathrm{Var}(\bar{z}^{(l)})$, requiring $n_{\mathrm{out}} \mathrm{Var}(W^{(l)}) = 1$.
Taking the harmonic compromise between fan-in $n_{\mathrm{in}}$ and fan-out $n_{\mathrm{out}}$ yields **Xavier/Glorot initialization**:

$$
\mathrm{Var}(W) = \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}} \quad \Longrightarrow \quad W_{ij} \sim \mathcal{N}\!\left(0, \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}\right) \;\;\text{or}\;\; \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\mathrm{in}} + n_{\mathrm{out}}}}, +\sqrt{\frac{6}{n_{\mathrm{in}} + n_{\mathrm{out}}}}\right)
$$

### Kaiming / He Initialization (Rectified Activations)

When $x_j^{(l)} = \mathrm{ReLU}(z_j^{(l-1)}) = \max(0, z_j^{(l-1)})$, Xavier's linear-regime assumption breaks: ReLU zeroes out the entire negative half of the symmetric zero-mean pre-activation density $p(z)$, halving the second raw moment:

$$
\mathbb{E}\!\left[\left(x_j^{(l)}\right)^2\right] = \int_{0}^{\infty} z^2 p(z)\,dz = \frac{1}{2}\int_{-\infty}^{\infty} z^2 p(z)\,dz = \frac{1}{2}\mathrm{Var}\!\left(z^{(l-1)}\right)
$$

Substituting into the forward variance recurrence gives $\mathrm{Var}(z^{(l)}) = \frac{1}{2} n_{\mathrm{in}} \mathrm{Var}(W^{(l)}) \mathrm{Var}(z^{(l-1)})$ (under Xavier fan-in $1/n_{\mathrm{in}}$, a 30-layer ReLU net shrinks signal energy by $2^{-30} \approx 10^{-9}$!).
Enforcing $\frac{1}{2} n_{\mathrm{in}} \mathrm{Var}(W^{(l)}) = 1$ yields **Kaiming/He initialization**:

$$
\mathrm{Var}(W) = \frac{2}{n_{\mathrm{in}}} \quad \left(\text{generalizing to }\mathrm{Var}(W) = \frac{2}{(1 + \alpha^2)n_{\mathrm{in}}}\text{ for LeakyReLU negative slope }\alpha\right)
$$

### Maximal Update Parameterization ($\mu\text{P}$) & Zero-Shot Width Transfer

Xavier and Kaiming define **Standard Parameterization (`SP`)**, which stabilizes forward variances at Step 0 but fails dynamically as model width $d_{\mathrm{model}} \to \infty$: after a single `AdamW` step of size $\eta$, correlated weight updates $\Delta \mathbf{W} \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{model}}}$ align constructively with incoming activations, shifting hidden features by $\|\Delta \mathbf{h}\|_{\mathrm{RMS}} = \Theta(\eta \, d_{\mathrm{model}})$ and causing optimal learning rates to drift downward with width.

**Maximal Update Parameterization ($\mu\text{P}$, Yang et al.)** enforces $\frac{1}{\sqrt{d_{\mathrm{model}}}}\|\Delta \mathbf{h}_l\|_2 = \Theta(1)$ across every layer and training step independently of width:
* **Hidden Matrices ($\mathbf{W}_{\mathrm{hidden}} \in \mathbb{R}^{d_{\mathrm{model}} \times d_{\mathrm{model}}}$)**: Initialize $\mathrm{Var}(W_{\mathrm{hidden}}) = \sigma_0^2 / d_{\mathrm{model}}$ and scale **`AdamW` learning rates inversely with width**, $\eta_{\mathrm{hidden}} = \eta_0 / d_{\mathrm{model}}$ (attention logits also scale by $1/d_k$ rather than $1/\sqrt{d_k}$ when $d_k$ grows with width).
* **Input Embeddings & Output Readout**: Keep input embedding init variance and `AdamW` learning rate at $\Theta(1)$ ($\eta_{\mathrm{emb}} = \eta_0$), while scaling the unembedding readout projection (or output logit multiplier) by $1 / d_{\mathrm{model}}$ so Step-1 logit updates remain $\Theta(1)$.
* **Production Payoff**: Under $\mu\text{P}$, optimal base learning rate $\eta_0$, initialization scale $\sigma_0$, and schedule shapes discovered on inexpensive $40\text{M}$-parameter proxy sweeps transfer **zero-shot** to $70\text{B}+$ pretraining runs without costly full-scale grid searches.

---

## 4. Deep Optimization Dynamics & Adaptive Preconditioners

Classical convex optimization ([Chapter 2.1](../02-classical-ml/01-linear-models-optimization-and-regularization.md)) relies on deterministic Nesterov Accelerated Gradient (NAG) or quasi-Newton `L-BFGS` line searches over positive semi-definite loss surfaces. Deep neural networks violate every assumption of those solvers: their Hessians are strongly indefinite ($\lambda_{\min} < 0 < \lambda_{\max}$), curvature varies by orders of magnitude across heterogeneous parameter blocks (sparse token embeddings, QKV attention projections, gated `SwiGLU` MLPs, and 1D normalization gains), and mini-batch sampling injects heavy-tailed stochastic gradient noise that corrupts finite-difference `L-BFGS` secant pairs $(\mathbf{s}_t, \mathbf{y}_t)$. Consequently, deep learning replaces line-search quasi-Newton solvers with stochastic momentum and block-adaptive diagonal or matrix preconditioners.

### Saddle Points vs. Ill-Conditioned Hessians

In million- or billion-parameter spaces, elevated critical points $\nabla \mathcal{L}(\boldsymbol{\theta}^*) = \mathbf{0}$ are overwhelmingly **strict saddle points** rather than high-loss local minima: random matrix theory shows that the probability of all $P$ Hessian eigenvalues being simultaneously positive vanishes exponentially in $P$ at high loss levels.
Stochastic mini-batch noise escapes saddle manifolds rapidly; the true bottleneck is **extreme Hessian ill-conditioning** ($\kappa(\mathbf{H}) = \lambda_{\max} / \lambda_{\min} \gg 10^5$), where vanilla SGD ($\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta\mathbf{g}_t$) must keep $\eta < 2/\lambda_{\max}$ to avoid diverging across steep canyon walls, stalling descent along flat valleys.

* **SGD + Momentum**: Accumulates velocity $\mathbf{m}_t = \beta \mathbf{m}_{t-1} + \mathbf{g}_t$, cancelling sign-oscillating components across steep walls while amplifying consistent low-curvature directions by $(1 - \beta)^{-1}$.
* **RMSProp**: Tracks diagonal squared-gradient EMA $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t \odot \mathbf{g}_t$, rescaling coordinate steps inversely by local curvature proxy $\sqrt{\mathbf{v}_t} + \epsilon$.

### Adam vs. AdamW: Exact Mathematical Proof of Decoupled Weight Decay

**Adam** maintains bias-corrected first and second gradient moments $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1 - \beta_1^t}$ and $\hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1 - \beta_2^t}$ from $\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1)\mathbf{g}_t$ and $\mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2)\mathbf{g}_t \odot \mathbf{g}_t$.

For plain SGD, adding an $L_2$ regularizer $\tilde{\mathcal{L}}(\boldsymbol{\theta}) = \mathcal{L}(\boldsymbol{\theta}) + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2$ shifts the gradient to $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda\boldsymbol{\theta}_t$, producing $\boldsymbol{\theta}_{t+1} = (1 - \eta\lambda)\boldsymbol{\theta}_t - \eta\mathbf{g}_t$—algebraically identical to weight decay.
**Proposition**: *Under any non-identity diagonal preconditioner $\mathbf{P}_t = \mathrm{diag}(\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$, $L_2$-regularized gradient descent and decoupled weight decay are strictly inequivalent.*

**Proof**: Feed $\tilde{\mathbf{g}}_t = \mathbf{g}_t + \lambda\boldsymbol{\theta}_t$ into Adam.
By linearity of the bias-corrected first-moment EMA operator $\mathcal{M}_t(\mathbf{u}) = \frac{1 - \beta_1}{1 - \beta_1^t}\sum_{\tau=1}^{t} \beta_1^{t-\tau} \mathbf{u}_\tau$, the numerator decomposes into $\hat{\mathbf{m}}_t^{\tilde{\mathcal{L}}} = \hat{\mathbf{m}}_t^{\mathcal{L}} + \lambda \mathcal{M}_t(\boldsymbol{\theta})$, while the second moment absorbs cross and quadratic weight terms $\tilde{g}_{t,i}^2 = g_{t,i}^2 + 2\lambda g_{t,i}\theta_{t,i} + \lambda^2 \theta_{t,i}^2$.
Writing $\widehat{\boldsymbol{\theta}}_t = \mathcal{M}_t(\boldsymbol{\theta}) \approx \boldsymbol{\theta}_t$, the **Adam + $L_2$** update equals:

$$
\boldsymbol{\theta}_{t+1}^{\mathrm{Adam}+L_2} = \boldsymbol{\theta}_t - \eta \mathbf{P}_t^{-1}\!\left(\hat{\mathbf{m}}_t^{\mathcal{L}} + \lambda \widehat{\boldsymbol{\theta}}_t\right) \approx \left(\mathbf{I} - \eta\lambda\,\mathrm{diag}\!\left(\frac{1}{\sqrt{\hat{\mathbf{v}}_t^{\tilde{\mathcal{L}}}} + \epsilon}\right)\right)\boldsymbol{\theta}_t - \eta \frac{\hat{\mathbf{m}}_t^{\mathcal{L}}}{\sqrt{\hat{\mathbf{v}}_t^{\tilde{\mathcal{L}}}} + \epsilon}
$$

Compare this coordinate-by-coordinate against **AdamW (Decoupled Weight Decay)**, which computes $\hat{\mathbf{m}}_t, \hat{\mathbf{v}}_t$ strictly from the unregularized loss gradient $\mathbf{g}_t = \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t)$:

$$
\boldsymbol{\theta}_{t+1}^{\mathrm{AdamW}} = (1 - \eta \lambda)\boldsymbol{\theta}_t - \eta \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}
$$

In Adam + $L_2$, coordinate $i$ decays at rate $\frac{\eta\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}$: parameters with **large historical gradients** ($\hat{v}_{t,i} \gg 1$) suffer **weakened regularization**, whereas rarely active parameters ($\hat{v}_{t,i} \ll 1$) decay aggressively—coupling optimal $\lambda$ tightly to $\eta$ and degrading generalization.
AdamW applies uniform isotropic contraction $\eta\lambda$ across all decayed weights independent of gradient magnitude. $\blacksquare$

### Second-Order & Matrix-Orthogonal Preconditioners: Shampoo & Muon

Diagonal optimizers ignore row/column correlations inside 2D weight matrices $\mathbf{W} \in \mathbb{R}^{m \times n}$:
* **Shampoo**: Approximates full-matrix AdaGrad via Kronecker-factored left and right accumulators $\mathbf{L}_t = \sum_{\tau \le t} \mathbf{G}_\tau \mathbf{G}_\tau^\top \in \mathbb{R}^{m \times m}$ and $\mathbf{R}_t = \sum_{\tau \le t} \mathbf{G}_\tau^\top \mathbf{G}_\tau \in \mathbb{R}^{n \times n}$, updating $\mathbf{W}_{t+1} = \mathbf{W}_t - \eta \mathbf{L}_t^{-1/4}\mathbf{G}_t\mathbf{R}_t^{-1/4}$.
* **Muon (Momentum Orthogonalized by Newton-Schulz)**: Replaces 2D Nesterov momentum $\mathbf{M}_t = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$ with its semi-orthogonal polar factor $\mathbf{U}\mathbf{V}^\top$ via $5$ `BF16` quintic **Newton-Schulz** polynomial iterations ($a = 3.4445, b = -4.7750, c = 2.0315$). Crucially, iteration **must** open with **Frobenius normalization** $\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + \epsilon)$ to bound all initial singular values $\sigma_i(\mathbf{X}_0) \le 1$—without normalization, singular values $> 1.2$ diverge rapidly to $\infty$. To minimize Gram matmul FLOPs on rectangular layers, form the smaller $\min(m, n) \times \min(m, n)$ Gram product: when $m \le n$, set $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top \in \mathbb{R}^{m \times m}$ and $\mathbf{X}_{k+1} = a\mathbf{X}_k + (b\mathbf{A}_k + c\mathbf{A}_k^2)\mathbf{X}_k$; when $m > n$, set $\mathbf{A}_k = \mathbf{X}_k^\top \mathbf{X}_k \in \mathbb{R}^{n \times n}$ and $\mathbf{X}_{k+1} = a\mathbf{X}_k + \mathbf{X}_k(b\mathbf{A}_k + c\mathbf{A}_k^2)$. Muon equalizes active singular directions without SVD while keeping 1D norms, embeddings, and readout heads on AdamW.

---

## 5. Learning Rate Schedules

1. **Linear Warmup** ($t \le T_w$): $\eta_t = \eta_{\max} \frac{t}{T_w}$. Prevents Step-1 instability when $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$ has high sample variance and acts like uncalibrated sign-SGD ($\pm \eta_{\max}$).
2. **Cosine Annealing** ($T_w < t \le T$): $\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\!\left(\pi \frac{t - T_w}{T - T_w}\right)\right)$. Smoothly settles into flat basins, **but requires fixing total horizon $T$ upfront**.
3. **WSD (Warmup-Stable-Decay)**: Ramps to $\eta_{\max}$, holds a constant plateau $\eta_t = \eta_{\max}$ for $80\%\text{--}90\%$ of tokens, and triggers a rapid $10\%\text{--}20\%$ cooldown ($1 - \sqrt{\tau}$ or linear decay alongside high-quality annealing data) from any checkpoint—allowing continual pretraining without committing to $T$ in advance.

---

## 6. Reference Implementation: Micro-Tensor VJP Engine & Decoupled AdamW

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


class DecoupledAdamW(Optimizer):
    """Reference PyTorch AdamW separating isotropic weight shrinkage from preconditioned gradient moments."""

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
                    p.mul_(1.0 - lr * wd)  # Decoupled weight decay outside (sqrt(v_hat) + eps)

                denom = (v.sqrt() / math.sqrt(1.0 - b2**t)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / (1.0 - b1**t))
        return loss
```

---

## 7. Failure Modes & Production Pitfalls

* **Applying Weight Decay to 1D Gains, Biases & Embeddings**: Decaying `RMSNorm`/`LayerNorm` scale vectors $\mathbf{g}$ (`p.ndim < 2`) forces upstream 2D weights to inflate solely to offset shrinkage on $\mathbf{g}$, destabilizing late-stage activation norms. Always split `param_groups` so `weight_decay = 0.0` on all 1D parameters and embeddings.
* **Sluggish Second-Moment Recovery (`betas=(0.9, 0.999)`)**: Under large-batch LLM pretraining, a single outlier gradient batch inflates $\mathbf{v}_t$ for $\sim 1000$ steps when $\beta_2 = 0.999$, stalling learning; set $\beta_2 = 0.95$ so $\mathbf{v}_t$ adapts within $\sim 20$ steps.
* **Unscaled Residual Output Projections at Depth $L$**: Summing $2L$ independent Kaiming-initialized residual sub-blocks inflates trunk variance to $O(L)$ at Step 0; initialize each block's residual output matrix ($\mathbf{W}_O, \mathbf{W}_d$) with standard deviation scaled by $1 / \sqrt{2L}$.
* **In-Place Tensor Mutation Corrupting the VJP Tape**: Modifying a forward activation in place (`x += 1`) after another primitive cached `x` for backward differentiation invalidates $\partial \phi / \partial x$.

---

**Navigation**: Previous: [Part III Overview](../03-deep-learning/README.md) | Part Index: [Deep Learning](../03-deep-learning/README.md) | Next: [3.2 Normalization, Regularization & Stability](./02-normalization-regularization-and-training-stability.md)
