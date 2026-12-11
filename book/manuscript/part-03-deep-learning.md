# Part III: Deep Learning and Geometric Representations

Classical statistical learning across Part II operates either on domain-engineered coordinate tables,
axis-aligned recursive partitions, or fixed Reproducing Kernel Hilbert Spaces $K(\mathbf{x}, \mathbf{z})$
where optimization shapes a shallow decision boundary atop predetermined features.
While second-order gradient boosting and kernel methods excel on structured relational schemas,
fixed basis expansions fail catastrophically under high-dimensional distance concentration on raw
perceptual and physical signals—megapixel images, acoustic waveforms, three-dimensional molecular
conformers, and natural language sequences.
In those regimes, individual input coordinates carry negligible standalone semantic meaning;
task-relevant abstractions emerge only through deep, non-local, hierarchical compositions of
low-level measurements.

**Deep Learning** replaces hand-crafted feature maps with **end-to-end differentiable representation learning**,
parameterizing predictors as deep compositions of parameterized operators trained jointly from raw signals:

$$
f_{\boldsymbol{\theta}}(\mathbf{x}) = \left(f_L \circ f_{L-1} \circ \dots \circ f_1\right)(\mathbf{x})
$$

Depth unlocks exponential representational efficiency over shallow wide networks for compositional
functions, yet that theoretical advantage survives contact with silicon only when two structural
conditions hold simultaneously.
First, **forward primal activations and reverse-mode backward adjoints must remain spectrally and
numerically well-conditioned** across dozens or hundreds of composed layers.
Sustaining healthy signal propagation demands variance-preserving initializations, Maximal Update
Parameterization ($\mu\text{P}$) across model widths, decoupled matrix preconditioners (`AdamW`, `Muon`),
additive residual identity highways, scale-invariant normalizations (`RMSNorm`, `QK-Norm`), and
dynamic-range-aware reduced-precision arithmetic (`BF16`, `FP8`) fused inside on-chip accelerator SRAM.

Second, unconstrained dense layers over high-dimensional perceptual domains suffer prohibitive sample
complexity and parameter variance unless weight sharing respects the **underlying symmetry group
$\mathfrak{G}$ of the signal domain $\Omega$**.
Under the **Geometric Deep Learning** blueprint (Bronstein et al., 2021), neural network families
unify according to the transformations $g \in \mathfrak{G}$ under which their operators remain
**equivariant**—satisfying $f(g \cdot \mathbf{x}) = g' \cdot f(\mathbf{x})$—or **invariant**,
satisfying $f(g \cdot \mathbf{x}) = f(\mathbf{x})$.
Stronger geometric priors compress hypothesis variance when locality holds, whereas relaxing rigid
spatial grids in favor of content-addressed routing unlocks cross-modal generality at web scale:

| Architecture Family | Signal Domain $\Omega$ | Symmetry Group & Equivariance $\mathfrak{G}$ | Receptive Field & Per-Layer Time Complexity | Primary Modality & Core Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **Dense MLP / SwiGLU** | Vector $\mathbb{R}^d$ | None (unconstrained affine mixing) | Global immediately; $O(d_{\mathrm{in}} d_{\mathrm{out}})$ | Channel-mixing FFNs, tabular embeddings; overfits spatial grids without priors. |
| **ConvNet (`ConvNeXt`)** | Grid $\mathbb{Z}^2, \mathbb{Z}^3$ | Spatial translation group $\mathbb{T}(n)$ | Local $K \times K$ stencil; $O(H W K^2 C_{\mathrm{in}} C_{\mathrm{out}})$ | Vision, medical volumes, spectrograms; finite per-layer receptive horizon. |
| **Selective SSM (`Mamba-2`)** | 1D causal stream | Discretized state dynamics / SSD duality | Global causal scan in state $\mathbf{h}_t$; $O(L d_{\mathrm{state}} d)$ | Ultra-long sequences, audio, hybrid LLMs; fixed state capacity bounds exact recall. |
| **Graph & Geometric GNN** | Graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ | Permutation $\Sigma_{\lvert\mathcal{V}\rvert}$ (+ 3D $E(3)/SE(3)$) | $1$-hop message passing; $O(\lvert\mathcal{E}\rvert d + \lvert\mathcal{V}\rvert d^2)$ | Molecules, recommender graphs, 3D physics; faces over-smoothing & over-squashing. |
| **Transformer** | Token set + `RoPE` | Permutation $\Sigma_L$ (prior to position) | All-to-all $O(1)$ path; $O(L^2 d + L d^2)$ | Web-scale language, code, multimodal tokens; quadratic $O(L^2)$ prefill compute. |

```mermaid
flowchart LR
    A["Ch 8: Reverse-Mode VJP, AdamW, Muon & muP"] -->|"Stable Gradients & Width Transfer"| B["Ch 9: Residual Highways, RMSNorm, FP8 & Fusion"]
    B -->|"Hardware-Stable Deep Backbones"| C["Ch 10: ConvNets, Mamba-2 SSD, SSL & VAEs"]
    C -->|"Relational & 3D Euclidean Symmetries"| D["Ch 11: Message-Passing GNNs & E(3) Equivariance"]
    D -->|"Content Routing at Trillion-Token Scale"| E["Part IV: Transformers & Large Language Models"]
```

Part III develops these mathematical, numerical, and geometric foundations across Chapters 8 through 11.
**Chapter 8** establishes reverse-mode automatic differentiation (`VJP`s), modern gated activations
(`GELU`, `SiLU`, `SwiGLU`), exact `Xavier` and `Kaiming` variance recurrences, zero-shot $\mu\text{P}$
width transfer, decoupled `AdamW`, Frobenius-normalized Newton-Schulz momentum orthogonalization
(`Muon`), and `WSD` learning-rate schedules.
**Chapter 9** analyzes descending Jacobian chains, residual identity highways, `BatchNorm` versus
`LayerNorm` and `BF16`-preserving `RMSNorm`, `RoPE`-invariant `QK-Norm` logit ceilings,
`FP16`/`BF16`/`FP8` mixed-precision arithmetic, `torch.compile` Triton SRAM kernel fusion, and a
deterministic `NaN` triage playbook.
**Chapter 10** introduces spatial, sequential, self-supervised, and continuous-latent priors—spanning
depthwise-separable convolutions, `ConvNeXt`, `LSTM` cell highways, `Mamba-2` State-Space Duality
(`SSD`), `InfoNCE`/`SigLIP`/`DINOv2`, and Variational Autoencoders (`VAE`s)—before **Chapter 11**
extends representation learning to non-Euclidean graphs (`GCN`, `GraphSAGE`, `GATv2`), the
1-Weisfeiler-Leman expressivity boundary, and $E(3)$-equivariant 3D message passing (`EGNN`),
forming the direct architectural substrate for Large Language Models in Part IV.
