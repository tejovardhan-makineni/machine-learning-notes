# Part III: Deep Learning & Representation Learning

Classical statistical learning ([Part II](../02-classical-ml/README.md)) relies on fixed, domain-engineered feature maps $\phi(\mathbf{x})$—or implicit reproducing kernel Hilbert spaces $K(\mathbf{x}, \mathbf{x}')$—where optimization acts primarily on a convex or shallow decision boundary.
While highly effective on structured tabular manifolds, fixed basis expansions fail under the curse of dimensionality on high-dimensional perceptual signals such as images, raw audio, natural language, and molecular graphs.
In those perceptual regimes, task-relevant abstractions are non-local, hierarchical compositions of low-level measurements rather than linear combinations of raw coordinates.

**Deep Learning** replaces hand-crafted feature engineering with **end-to-end hierarchical representation learning**, parameterizing predictors as deep compositions of differentiable operators:

$$
f_{\boldsymbol{\theta}}(\mathbf{x}) = \left(f_L \circ f_{L-1} \circ \dots \circ f_1\right)(\mathbf{x})
$$

trained jointly via reverse-mode automatic differentiation (backpropagation) and preconditioned stochastic first- or quasi-second-order optimization.
Depth confers exponential representational efficiency over shallow wide networks for compositional functions, provided two foundational conditions hold:

1. **Well-conditioned forward and backward signal propagation**:
   Primal activations and reverse-mode adjoints must neither explode nor vanish across $L \gg 10$ layers.
   Sustaining stable signal flow demands variance-preserving initializations, residual identity highways, scale-invariant normalization operators, and dynamic-range-aware reduced-precision arithmetic (`BF16` and `FP8`).
2. **Geometric inductive biases**:
   Constraining parameter sharing to respect the underlying domain symmetry group $\mathfrak{G}$ drastically reduces sample complexity and variance compared to unconstrained dense layers.

```mermaid
flowchart LR
    A["3.1 Autodiff & Optimization"] -->|"VJP Adjoints + AdamW / Muon"| B["3.2 Stability, Norm & Precision"]
    B -->|"Residual Highways + BF16 / FP8"| C["3.3 Spatial, Sequential & Latent Priors"]
    C -->|"Tokenization, Attention & Scaling"| D["Part IV: Transformers & LLMs"]
```

---

## Geometric Deep Learning & Architectural Inductive Biases

Under the **Geometric Deep Learning** blueprint, neural network families are unified by the domain $\Omega$ on which input signals live and the symmetry group $\mathfrak{G}$ under which layers are **equivariant** or **invariant**.
Formally, an operator $f$ is $\mathfrak{G}$-equivariant if $f(g \cdot \mathbf{x}) = g' \cdot f(\mathbf{x})$ for all transformations $g \in \mathfrak{G}$, and $\mathfrak{G}$-invariant if $f(g \cdot \mathbf{x}) = f(\mathbf{x})$.
Stronger geometric priors shrink hypothesis variance and parameter count at the cost of representational flexibility when data violates strict locality; relaxing rigid spatial/temporal priors in favor of content-based routing (Transformers) unlocks cross-modal generality when paired with web-scale pretraining.

| Architecture | Underlying Domain | Symmetry Group & Equivariance | Locality & Receptive Field | Per-Layer Time & Space Complexity | Ideal Modality & Core Trade-off |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MLP** (Dense) | Unstructured vector $\mathbb{R}^d$ | None (arbitrary affine mixing) | Global immediately ($O(1)$ depth) | Time: $O(d_{\mathrm{in}} d_{\mathrm{out}})$ / Space: $O(d_{\mathrm{in}} d_{\mathrm{out}})$ | Tabular embeddings, channel-mixing FFNs (`SwiGLU`); overfits high-D grids without priors |
| **CNN** | Euclidean grid $\mathbb{Z}^2, \mathbb{Z}^3$ | Translation group $\mathbb{T}(n)$ equivariant | Strict spatial locality ($K \times K$); grows linearly or exponentially (dilated) | Time: $O(H W K^2 C_{\mathrm{in}} C_{\mathrm{out}})$ / Space: $O(H W C_{\mathrm{out}})$ | Vision, medical volumes, spectrograms; weak on long-range non-local dependencies |
| **RNN / LSTM** | Ordered 1D sequence $\mathbb{Z}_{\ge 0}$ | Time-shift stationarity (causal recurrence) | Sequential Markov state $\mathbf{h}_t$; effective horizon bounded by Jacobian decay | Time: $O(L d^2)$ sequential / Space: $O(L d)$ train, $O(d)$ infer | Streaming low-memory time series, control loops; non-parallelizable across time $L$ |
| **SSM / Mamba** | Continuous/discretized 1D signal | LTI shift invariance (`S4`) or input-selective state dynamics | Global causal receptive field compressed into state $\mathbf{h}_t \in \mathbb{R}^{N \times d}$ | Time: $O(L N d)$ parallel scan / Space: $O(N d)$ infer | Ultra-long sequences (genomics, audio, hybrid LLMs); fixed state size bottlenecks exact recall |
| **Graph Neural Net** | Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ | Node permutation group $\Sigma_{\|\mathcal{V}\|}$ equivariant | $1$-hop neighborhood message passing per layer ($k$-hop at depth $k$) | Time: $O(\|\mathcal{E}\| d + \|\mathcal{V}\| d^2)$ / Space: $O(\|\mathcal{V}\| d)$ | Molecules, recommender graphs, 3D meshes, PDEs; suffers over-smoothing & over-squashing |
| **Transformer** | Set of tokens (order via `RoPE`/PE) | Permutation group $\Sigma_L$ equivariant (prior to positional encoding) | Global all-to-all pairwise token interaction in $O(1)$ graph path length | Time: $O(L^2 d + L d^2)$ / Space: $O(L d)$ with `FlashAttention` | Natural language, code, multimodal tokens; quadratic $O(L^2)$ prefill cost at ultra-long context |

---

## Chapter Roadmap

Part III develops modern deep learning from first principles of computational graph calculus through production numerical stability and latent variable modeling:

### [Chapter 3.1 — Automatic Differentiation, Backpropagation & Optimization Dynamics](./01-autodiff-backprop-and-optimization-dynamics.md)
* Computational graphs: forward-mode AD (Jacobian-Vector Products, $O(d_{\mathrm{in}})$ passes) versus reverse-mode AD / backpropagation (Vector-Jacobian Products, $O(d_{\mathrm{out}}) = O(1)$ pass for scalar loss—why billion-parameter training scales).
* Activation functions (`ReLU`, `GELU`, `SiLU`/`Swish`, `SwiGLU`): dead ReLUs, saturation regimes, smoothness, and bilinear gating.
* Exact variance-preserving initialization derivations: **Xavier/Glorot** ($\mathrm{Var}(W) = \frac{2}{n_{\mathrm{in}} + n_{\mathrm{out}}}$) and **Kaiming/He** ($\mathrm{Var}(W) = \frac{2}{n_{\mathrm{in}}}$ for rectified nonlinearities).
* Deep optimization dynamics: ill-conditioned Hessians, high-dimensional saddle points, Momentum, RMSProp, **Adam vs. AdamW** (exact proof of decoupled weight decay inequivalence under adaptive preconditioning), second-order matrix preconditioners (**Shampoo** & **Muon**), and learning-rate schedules (Warmup, Cosine, **WSD**).

### [Chapter 3.2 — Normalization, Regularization & Training Stability](./02-normalization-regularization-and-training-stability.md)
* Multiplicative Jacobian pathologies ($\prod_{k=l}^{L-1} \mathbf{J}_k$) and why **Residual Connections** ($\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$) construct an additive identity gradient highway.
* Normalization taxonomy & tensor-axis comparison (`BatchNorm` train/eval & small-batch pitfalls, `LayerNorm`, **RMSNorm**, `GroupNorm`), **Pre-Norm vs. Post-Norm** depth stability, and **QK-Norm**.
* Regularization & numerical precision: Dropout, Weight Decay, Label Smoothing, Mixup/CutMix, Stochastic Depth, Global $L_2$ Gradient Clipping, and reduced-precision formats (`FP32`, `FP16` with dynamic loss scaling, `BF16`, and `FP8` `E4M3`/`E5M2`).
* A battle-tested **Deep Learning Debugging Playbook**: Step-0 loss checks, the 1-batch overfit diagnostic, gradient-to-weight norm telemetry, and an automated `NaN` triage workflow.

### [Chapter 3.3 — CNNs, Sequence Models & Latent Generative Models](./03-cnns-sequence-models-and-latent-generative-models.md)
* Convolutional architectures: translation equivariance, exact receptive field recurrences, stride/dilation/padding arithmetic, depthwise-separable FLOP reduction ($1/K^2 + 1/C_{\mathrm{out}}$), and modern ConvNet evolution (`ResNet` $\to$ `ConvNeXt`).
* Sequence models before and alongside attention: RNN BPTT spectral decay, `LSTM` additive cell highways, `GRU` gating, and linear/selective State-Space Models (`S4` & `Mamba` $O(L)$ parallel associative scan).
* Self-supervised contrastive representation learning (**InfoNCE** objective, `SimCLR`, `CLIP` multimodal alignment).
* Latent generative models: full **Variational Autoencoder (VAE)** ELBO derivation, the reparameterization trick ($\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$), posterior collapse mitigation, and GAN minimax versus Wasserstein-1 (`WGAN-GP`) optimal transport intuition.

---

## Architectural Selection & Cross-Part Continuity

When choosing between the inductive biases of Part III, classical tabular baselines ([Part II](../02-classical-ml/README.md)), and large-scale attention stacks ([Part IV](../04-transformers-and-llms/README.md)), match architectural flexibility directly to your data and compute regime:

* **Small-to-medium heterogeneous tabular datasets ($N \le 10^6$ rows)**: Gradient-boosted decision trees (`XGBoost`/`LightGBM`) remain strong baselines due to axis-aligned splitting over irregular feature scales; pair MLPs with periodic numerical embeddings and `AdamW` when differentiable joint training is required.
* **Sample-constrained spatial or streaming sensor tasks**: Translation-equivariant modern ConvNets (`ConvNeXt`) and constant-memory State-Space Models (`Mamba`) converge faster and deploy at lower edge latency than unpretrained attention backbones.
* **Web-scale multimodal, code, and reasoning corpora ($10^{10}\text{--}10^{13}+$ tokens)**: Every mathematical building block established in Part III—reverse-mode VJP checkpointing, `SwiGLU`, `AdamW` / `Muon`, `WSD` schedules, `Pre-RMSNorm`, `QK-Norm`, `BF16`/`FP8` mixed precision, and contrastive `InfoNCE`—serves directly as the foundational substrate of **Transformers, Hybrid RAG, and Post-Trained Reasoning LLMs** in [Part IV](../04-transformers-and-llms/README.md).

---

## Companion Hands-On Notebooks

Work through executable PyTorch implementations, gradient probes, and ablation studies for Part III in **Notebooks `18`–`23`** of the companion repository:

* **Companion Notebook Suite**: [Notebooks `18`–`23` on GitHub](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks)
  * **Notebook `18`**: Micro-autograd reverse-mode VJP engine from scratch, computational graph visualization, and MLP representation geometry.
  * **Notebook `19`**: Empirical variance propagation under `Xavier` vs. `Kaiming` initialization, `Adam` vs. `AdamW` weight-decay trajectories, and `WSD` schedules.
  * **Notebook `20`**: `BatchNorm` vs. `LayerNorm` vs. `RMSNorm` stress tests, `BF16` mixed-precision loops, global $L_2$ clipping, and `NaN` debugging drills.
  * **Notebook `21`**: Receptive field verification, depthwise-separable convolutions, `ResNet` residual blocks, and `ConvNeXt` modernization.
  * **Notebook `22`**: `RNN`, `LSTM`, and `GRU` BPTT gradient norm profiles alongside a selective `SSM` parallel scan implementation.
  * **Notebook `23`**: Contrastive `InfoNCE` metric learning (`SimCLR`/`CLIP`) and Gaussian `VAE` latent manifold interpolation with KL annealing.

---

**Navigation**: Previous: [Part II — Classical Machine Learning](../02-classical-ml/README.md) | Book Index: [Field Guide Home](../index.md) | Next Chapter: [3.1 Autodiff, Backprop & Optimization](./01-autodiff-backprop-and-optimization-dynamics.md) | Next Part: [Part IV — Transformers & LLMs](../04-transformers-and-llms/README.md)
