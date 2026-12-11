# Chapter 20: Score Diffusion, Rectified Flow Matching, and Spatiotemporal Video Transformers

A single geometric insight unified modern image, audio-latent, and spatiotemporal video synthesis between 2022 and 2026:
generating a sample from pure Gaussian noise is a continuous transport problem across Euclidean latent space, and the runtime cost of solving that differential equation at inference time is governed almost entirely by the *curvature* of its marginal velocity trajectories.
Early Denoising Diffusion Probabilistic Models (`DDPM`) routed samples along variance-preserving trigonometric schedules whose curved semi-elliptical paths demanded fifty to several hundred neural function evaluations (`NFE`) to prevent discretization drift.
By reformulating generation as **Conditional Flow Matching** along straight-line chords—and untangling chord intersections through **Mini-Batch Optimal Transport** and **iterative `Reflow` straightening**—modern visual generators integrate nearly constant velocity vectors across unit time, collapsing fifty curved stochastic denoising passes into four deterministic Euler steps.

Translating that continuous-time transport geometry into web-scale production models required an equally decisive architectural shift.
Isotropic **Diffusion Transformers (`DiT`)** stabilized with zero-initialized adaptive normalization gates (`adaLN-Zero`) replaced heuristic convolutional U-Nets,
**Joint Multimodal `DiT`s (`MM-DiT`)** fused text and visual patch tokens inside shared bidirectional self-attention with modality-isolated projections,
and **temporally causal 3D Video VAEs** compressed high-definition video volumes by $256\times$ to $1024\times$ into shared image-video latent manifolds indexed by axial `3D-RoPE` coordinates.
This chapter derives the complete mathematical progression from discrete Markov diffusion chains to straightened rectified flows and sizes the attention and memory budgets of production 3D spatiotemporal video Transformers.

## 20.1 Score-Based Diffusion Unification: DDPM, Tweedie's Identity, SDEs, and DDIM

### Discrete Forward Markov Corruption and Tweedie Score Equivalence

**Denoising Diffusion Probabilistic Models (`DDPM`)** progressively corrupt a clean data vector $\mathbf{x}_0 \sim p_{\mathrm{data}}(\mathbf{x})$ across $T$ discrete steps according to a variance-preserving Gaussian schedule $\{\beta_t\}_{t=1}^T$ with $\beta_t \in (0, 1)$.
Defining per-step signal retention $\alpha_t = 1 - \beta_t$ and cumulative product $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$, the closure of Gaussian convolutions allows any intermediate noisy state $\mathbf{x}_t$ to be drawn in closed form without iterating through steps $1 \dots t-1$:

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right), \qquad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

Minimizing the variational upper bound on negative log-likelihood $-\ln p_\theta(\mathbf{x}_0)$ (paralleling the hierarchical `VAE` `ELBO` derivation in Chapter 10) reduces—once time-dependent SNR prefactors are reweighted to allocate model capacity uniformly across coarse semantic layout and fine perceptual detail—to Ho, Jain, and Abbeel's **noise-prediction MSE objective**:

$$
\mathcal{L}_{\mathrm{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1, T\},\, \mathbf{x}_0 \sim p_{\mathrm{data}},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}\!\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2\right]
$$

**Tweedie's posterior expectation formula** reveals why predicting Gaussian noise $\boldsymbol{\epsilon}$ enables generative transport.
For any Gaussian observation $\mathbf{x}_t \sim \mathcal{N}(\boldsymbol{\mu}, \sigma_t^2 \mathbf{I})$ with prior $\boldsymbol{\mu} \sim p_\mu$, the Bayes-optimal posterior mean satisfies $\mathbb{E}[\boldsymbol{\mu} \mid \mathbf{x}_t] = \mathbf{x}_t + \sigma_t^2 \nabla_{\mathbf{x}_t} \ln q_t(\mathbf{x}_t)$, where $q_t(\mathbf{x}_t) = \int q(\mathbf{x}_t \mid \mathbf{x}_0)p_{\mathrm{data}}(\mathbf{x}_0)\,d\mathbf{x}_0$ is the smoothed marginal density at step $t$.
Substituting $\boldsymbol{\mu} = \sqrt{\bar{\alpha}_t}\mathbf{x}_0$ and $\sigma_t^2 = 1 - \bar{\alpha}_t$ proves that an $L_2$-optimal noise predictor $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \approx \mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]$ parameterizes both the **Stein score function** $\nabla_{\mathbf{x}_t} \ln q_t(\mathbf{x}_t)$ and the denoised posterior clean estimate $\hat{\mathbf{x}}_0(\mathbf{x}_t, t)$:

$$
\nabla_{\mathbf{x}_t} \ln q_t(\mathbf{x}_t) \approx -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{1 - \bar{\alpha}_t}}, \qquad \hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}
$$

Near pure noise ($\bar{\alpha}_t \to 0$), dividing by $\sqrt{\bar{\alpha}_t}$ in $\hat{\mathbf{x}}_0$ severely amplifies small $\boldsymbol{\epsilon}_\theta$ errors, while predicting $\mathbf{x}_0$ directly loses gradient sensitivity near $t \to 0$ ($\bar{\alpha}_t \to 1$).
Production variance-preserving schedules therefore frequently adopt angular **$\mathbf{v}$-prediction**, regressing $\mathbf{v}_t = \sqrt{\bar{\alpha}_t}\,\boldsymbol{\epsilon} - \sqrt{1 - \bar{\alpha}_t}\,\mathbf{x}_0$ so target variance and reconstruction conditioning remain uniform across the entire SNR spectrum.

### Continuous-Time SDEs, Probability-Flow ODEs, and DDIM

Taking the continuum limit $T \to \infty$ over $t \in [0, 1]$ embeds discrete Markov chains into an Itô Stochastic Differential Equation $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}$ driven by standard Wiener motion $\mathbf{w}$.
By Anderson's time-reversal theorem, running this diffusion backward from $t = 1$ to $t = 0$ yields a **Reverse-Time SDE** alongside a deterministic **Probability-Flow ODE** deduced directly from the Fokker-Planck equation—both sharing the *exact same time-marginal densities* $q_t(\mathbf{x})$ at every instant $t$:

$$
d\mathbf{x} = \left[\mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \ln q_t(\mathbf{x})\right]dt + g(t)\,d\bar{\mathbf{w}} \quad (\text{SDE}), \qquad \frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}} \ln q_t(\mathbf{x}) \quad (\text{ODE})
$$

**Denoising Diffusion Implicit Models (`DDIM`)** arise directly as a first-order strided numerical integrator of this variance-preserving Probability-Flow ODE.
Without retraining a single `DDPM` weight, setting stochastic variance $\sigma_t = 0$ turns sampling into a deterministic map permitting $20\text{–}50$ step strided integration and exact invertible latent encoding ($\mathbf{x}_0 \leftrightarrow \mathbf{x}_T$) for semantic image editing.
Nevertheless, because variance-preserving coefficients $(\sqrt{\bar{\alpha}_t}, \sqrt{1 - \bar{\alpha}_t})$ trace circular arcs in signal-noise space, their ODE trajectories exhibit persistent non-zero acceleration ($\frac{d^2\mathbf{x}_t}{dt^2} \neq \mathbf{0}$), causing rapid local truncation blur whenever step budgets drop below roughly fifteen evaluations.

## 20.2 Flow Matching, Optimal-Transport Coupling, and Iterative `Reflow`

**Flow Matching** and **Rectified Flows** discard stochastic noise schedules and Fokker-Planck drift coefficients altogether.
Adopting the modern flow convention where $t = 0$ represents pure Gaussian source noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $t = 1$ represents clean target data $\mathbf{x}_1 \sim p_{\mathrm{data}}$, we seek a continuous velocity field $\mathbf{v}_\theta(\mathbf{x}_t, t) : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ whose ordinary differential equation $\frac{d\mathbf{x}_t}{dt} = \mathbf{v}_\theta(\mathbf{x}_t, t)$ transports $\mathcal{N}(\mathbf{0}, \mathbf{I})$ onto $p_{\mathrm{data}}$.
Connecting any coupled endpoint pair $(\mathbf{x}_0, \mathbf{x}_1) \sim \pi(\mathbf{x}_0, \mathbf{x}_1)$ via a constant-speed straight **conditional** chord $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ yields an exact conditional velocity $\frac{d\mathbf{x}_t}{dt} = \mathbf{x}_1 - \mathbf{x}_0$, motivating the **Conditional Flow Matching (`CFM`)** regression loss:

$$
\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\, (\mathbf{x}_0, \mathbf{x}_1) \sim \pi(\mathbf{x}_0, \mathbf{x}_1)}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\|_2^2\right]
$$

### Crossing Conditional Chords vs. Straightened Marginal ODEs

A frequent conceptual error in generative modeling tutorials conflates *straight conditional training chords* with *straight marginal inference trajectories*.
Differentiating between the two explains why base Rectified Flow models (`Stable Diffusion 3`, `Flux-dev`) still require $16\text{–}28$ steps while distilled `Reflow` variants succeed in $1\text{–}4$:

1. **Independent Coupling ($\pi = \mathcal{N}(\mathbf{0}, \mathbf{I}) \otimes p_{\mathrm{data}}$) Still Produces Curved Marginal ODEs:** When noise $\mathbf{x}_0$ and data $\mathbf{x}_1$ are paired independently at random during training, distinct straight chords $(\mathbf{x}_0, \mathbf{x}_1)$ and $(\mathbf{x}_0', \mathbf{x}_1')$ frequently **intersect** at interior spacetime points $(\mathbf{x}_t, t)$ with $t \in (0, 1)$. Because a deterministic Markovian velocity network $\mathbf{v}_\theta(\mathbf{x}_t, t)$ depends only on current position $\mathbf{x}_t$ and time $t$—with no memory of which chord generated $\mathbf{x}_t$—it cannot point along two intersecting directions simultaneously. Minimizing the conditional $L_2$ loss $\mathcal{L}_{\mathrm{CFM}}(\theta)$ converges uniquely to the conditional expectation over all chords passing through $(\mathbf{x}_t, t)$:

$$
\frac{d\mathbf{x}_t}{dt} = \mathbf{v}^*(\mathbf{x}_t, t) = \mathbb{E}\!\left[\mathbf{x}_1 - \mathbf{x}_0 \,\middle|\, \mathbf{x}_t\right]
$$

   By the continuity equation $\partial_t p_t + \nabla \cdot (p_t \mathbf{v}^*) = 0$, integrating $\mathbf{v}^*(\mathbf{x}_t, t)$ still reproduces the exact target distribution $p_{\mathrm{data}}$ at $t = 1$, because fluid trajectories re-route smoothly around chord intersections rather than crossing. However, averaging crossing velocities bends the resulting **marginal ODE trajectories** ($\frac{d^2\mathbf{x}_t}{dt^2} \neq \mathbf{0}$). Although substantially straighter than variance-preserving `DDPM` arcs, independent-coupling 1-Rectified Flows still require $12\text{–}28$ Euler or Heun steps for artifact-free synthesis.

2. **Mini-Batch Optimal Transport (`OT-CFM`) Coupling:** Rather than pairing $\mathbf{x}_0$ and $\mathbf{x}_1$ independently, `OT-CFM` solves an entropy-regularized Sinkhorn or exact Earth-Mover linear assignment across each mini-batch of $B$ samples to approximate the quadratic Wasserstein-2 coupling $\pi_{\mathrm{OT}}$ minimizing $\mathbb{E}[\|\mathbf{x}_1 - \mathbf{x}_0\|_2^2]$. By Monge-Kantorovich cyclic monotonicity, optimal-transport couplings eliminate chord crossings in the infinite-batch limit and markedly reduce conditional velocity variance $\mathrm{Var}(\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t)$ within finite batches prior to a single gradient update.

3. **Iterative `Reflow` (`2-Rectified Flow`) Straightening:** Liu, Gong, and Liu observed that once a `1-Rectified Flow` velocity field $\mathbf{v}_\theta^{(1)}$ is trained, integrating its deterministic ODE from synthetic noise draws $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ produces deterministic endpoint pairs $(\mathbf{z}_0, \hat{\mathbf{z}}_1 = \mathrm{ODE}_1(\mathbf{z}_0))$ whose target marginal matches $p_{\mathrm{data}}$. By **Picard-Lindelöf ODE uniqueness**, integral curves of a smooth Lipschitz vector field *never intersect* in spacetime. Training a **`2-Rectified Flow`** $\mathbf{v}_\theta^{(2)}$ on linear interpolants $(1 - t)\mathbf{z}_0 + t\hat{\mathbf{z}}_1$ between these non-crossing coupled pairs actively drives transport straightness error $S(\mathbf{v}) = \int_0^1 \mathbb{E}[\|\mathbf{x}_1 - \mathbf{x}_0 - \mathbf{v}(\mathbf{x}_t, t)\|_2^2]\,dt \to 0$, straightening marginal paths so $1\text{–}4$ Euler steps (often finalized with adversarial or distribution-matching distillation) achieve crisp perceptual fidelity.

### Exact Zero-Terminal-SNR and Resolution-Shifted Logit-Normal Timesteps

Linear flow interpolation $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ automatically enforces an exact **Zero-Terminal-SNR** boundary at $t = 0$:
$\mathbf{x}_0$ is pure standard normal noise with zero residual low-frequency DC mean leakage, permanently curing the washed-out medium-grey contrast ceiling that afflicted legacy $\bar{\alpha}_T > 0$ `DDPM` schedules when asked to synthesize pitch-black nights or pure-white studio backdrops.

Furthermore, uniform timestep sampling $t \sim \mathcal{U}(0, 1)$ wastes compute at $t \approx 0$ and $t \approx 1$ where predicting $\mathbf{x}_1 - \mathbf{x}_0$ is nearly trivial.
Modern trainers draw $u \sim \mathcal{N}(m, 1)$ and set $t_{\mathrm{base}} = \sigma(u)$ (**logit-normal sampling**) to concentrate gradient updates around the structurally decisive mid-trajectory transition $t \approx 0.5$.
Crucially, a $1024 \times 1024$ image or multi-second 3D video contains $s^2\times$ more spatially and temporally correlated tokens per physical object than a $256 \times 256$ baseline:
averaging across denser correlated patches preserves global low-frequency silhouette SNR at $t = 0.5$, starving high-resolution training of true global-layout corruption.
Scaling a **resolution-dependent shift** $s = \sqrt{L_{\mathrm{tokens}} / L_{\mathrm{base}}} > 1$ warps both training timesteps and inference Euler grids toward $t \to 0$ (stronger noise):

$$
t_{\mathrm{shifted}} = \frac{t_{\mathrm{base}}}{t_{\mathrm{base}} + s(1 - t_{\mathrm{base}})}
$$

## 20.3 Latent Diffusion, `DiT` (`adaLN-Zero`), Joint `MM-DiT`, and Spatial Control

Running dense self-attention directly over $1024 \times 1024 \times 3$ raw pixels ($L > 10^6$ spatial positions) is computationally prohibitive.
**Latent Diffusion** first compresses images through a perceptual KL-regularized convolutional autoencoder—downsampling spatial dimensions by $8\times$ or $16\times$ into $16\text{–}32$ continuous channels trained jointly under $L_1$ reconstruction, perceptual `LPIPS`, and adversarial `PatchGAN` objectives—shrinking sequence length $L$ by $64\times$ to $256\times$ while delegating imperceptible high-frequency pixel statistics to the decoder.

Within this continuous latent space, Peebles and Xie's **Diffusion Transformer (`DiT`)** patchifies latent feature maps ($2 \times 2$ patches) into an isotropic Transformer stack exhibiting clean power-law `FID` improvement with training GFLOPs.
Conditioning on scalar flow time $t$ and pooled vector embeddings $\mathbf{c}_{\mathrm{vec}}$ uses **Adaptive LayerNorm-Zero (`adaLN-Zero`)**, where an MLP regresses per-block scale $\boldsymbol{\gamma}$, shift $\boldsymbol{\beta}$, and **zero-initialized residual gate $\boldsymbol{\alpha}$**:

$$
\mathbf{h}' = \mathbf{h} + \boldsymbol{\alpha}_{\mathrm{attn}} \odot \mathrm{Attention}\!\left(\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}_1\right), \qquad \mathbf{h}_{\mathrm{out}} = \mathbf{h}' + \boldsymbol{\alpha}_{\mathrm{mlp}} \odot \mathrm{MLP}\!\left(\boldsymbol{\gamma}_2 \odot \mathrm{LN}(\mathbf{h}') + \boldsymbol{\beta}_2\right)
$$

Initializing the final linear layer predicting $(\boldsymbol{\alpha}_{\mathrm{attn}}, \boldsymbol{\alpha}_{\mathrm{mlp}})$ to exact zeros ensures every block acts as a pure identity highway at Step 0 (Chapter 9), stabilizing optimization across $30\text{–}60$ Transformer layers.

**Joint Multimodal Diffusion Transformers (`MM-DiT`)** upgrade asymmetric cross-attention by concatenating frozen text-encoder token representations ($\mathbf{h}_{\mathrm{txt}} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d}$) and `2D-RoPE` visual patch tokens ($\mathbf{h}_{\mathrm{img}} \in \mathbb{R}^{B \times L_{\mathrm{img}} \times d}$) into a single sequence of length $L_{\mathrm{txt}} + L_{\mathrm{img}}$ processed via bidirectional self-attention.
Because frozen language hidden states and evolving noisy latent patches carry incompatible variance profiles, `MM-DiT` maintains **separate modality-specific QKV, `RMSNorm` (`QK-Norm`), and `SwiGLU` FFN weights** for the text and visual streams, fusing them exclusively inside the parameter-free scaled dot-product attention kernel.
That bidirectional coupling allows visual patches to disambiguate compositional spatial bindings ("a red cube resting *beneath* a blue sphere") and render crisp multi-word typography.

At inference time, **Classifier-Free Guidance (`CFG`)** sharpens prompt adherence without an external classifier.
During training, conditioning $\mathbf{c}$ is replaced with a learned null embedding $\varnothing$ with probability $p_{\mathrm{drop}} \in [0.10, 0.20]$; during sampling, the integrator extrapolates velocity along the conditional-minus-unconditional contrast vector with guidance weight $w > 1$:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_t, t, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_t, t, \varnothing) + w\Big(\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_t, t, \varnothing)\Big)
$$

Because aggressive guidance ($w > 7$) drives Euler steps outside the high-density latent manifold—causing clipped neon highlights—production samplers restrict `CFG` to mid-trajectory intervals $t \in [0.15, 0.85]$ (reverting to $w = 1$ near endpoints).
When applications demand exact geometric layout adherence (depth maps, Canny edges, human pose skeletons), **ControlNet** attaches a trainable clone of encoder blocks bridged back into the frozen backbone via zero-initialized $1 \times 1$ projections, while rank-decomposed **LoRA** adapters (Chapter 14) and decoupled cross-attention **IP-Adapters** inject custom artistic styles or reference subject identities.

## 20.4 3D Spatiotemporal Causal Video VAEs and Video `DiT`s

```mermaid
flowchart LR
    Clips["Raw Video (1 + 4k) x H x W + Single Images"] --> CVAE["3D Causal Video VAE Encoder (4x8x8 or 4x16x16 Stride)"]
    CVAE --> Patch["3D Patchify + Axial (t, h, w) 3D-RoPE"]
    Prompt["Text Prompt + Reference Keyframe Latents"] --> MMDiT["Joint 3D Spatiotemporal MM-DiT (adaLN-Zero + QK-Norm)"]
    Patch --> MMDiT
    MMDiT -->|"Shifted Rectified Flow Euler / Heun ODE"| Dec["3D Causal VAE Decoder (Cached Streaming Chunks)"]
```

Encoding video frame-by-frame with a 2D image VAE leaves inter-frame temporal redundancy completely uncompressed and introduces severe high-frequency **temporal flicker** because independent per-frame latent quantizations oscillate across adjacent frames.
Modern video generators instead compress $(T_{\mathrm{frames}} \times H \times W)$ volumes jointly through a **3D Spatiotemporal Causal Video VAE** with stride $4 \times 8 \times 8 = 256\times$ or $4 \times 16 \times 16 = 1024\times$ into $32\text{–}48$ continuous latent channels:

1. **Temporal Causality and Unified `(1 + 4k)` Image-Video Indexing:** Every 3D temporal convolution pads *strictly into the past* so latent slice $t$ depends only on frames $\le t$. Frame `0` is encoded independently with zero-padded history into a $1 \times \frac{H}{S} \times \frac{W}{S}$ slice while subsequent groups of four frames compress $4\!:\!1$, mapping $T_{\mathrm{frames}} = 1 + 4k$ video frames to $T_{\mathrm{lat}} = 1 + k$ latent slices. Consequently, a single photograph ($k = 0 \implies T_{\mathrm{lat}} = 1$) lives in the *exact same latent space* as multi-second video clips, unlocking joint image-video co-training and zero-shot first-frame-to-video animation. During long-clip decoding, caching causal convolution states across temporal windows prevents brightness popping at $4k$-frame boundaries, while corrupting historical conditioning frames with independent noise levels during training (**Diffusion Forcing**) suppresses autoregressive exposure drift.
2. **Full 3D Spatiotemporal Attention with Axial `3D-RoPE` vs. Factorized `2D + 1D`:** Early video backbones alternated `2D` spatial attention with `1D` temporal attention restricted to identical $(h, w)$ coordinates across frames—an approximation that collapses whenever fast object motion or a camera pan translates an entity diagonally across spatial patches. Frontier Video `DiT`s execute **full 3D self-attention** indexed by axial `(t, h, w)` **`3D-RoPE`** (partitioning head dimension $d_h$ into temporal, vertical, and horizontal rotary frequency bands, Chapter 12), accelerated via `FlashAttention-3`, local-global **Sliding Tile Attention**, and multi-GPU Ring **Context Parallelism** (Chapter 13) so every spacetime patch $(t_2, h_2, w_2)$ attends directly to its displaced physical ancestor $(t_1, h_1, w_1)$ for consistent 3D parallax, shadow permanence, and occlusion recovery.

### Worked Numerical Example 20.1 — 3D Causal Video VAE Compression and Attention FLOPs

Consider synthesizing a $5\text{-second}$, $24\text{-fps}$ high-definition video clip of shape $T_{\mathrm{frames}} \times H \times W = 121 \times 720 \times 1280$ ($111{,}513{,}600$ spacetime pixel locations) using a $40$-layer Video `MM-DiT` with hidden dimension $d = 3072$ ($24$ heads of width $d_h = 128$):

- **Under a `4x8x8` 3D Causal Video VAE + `1x2x2` `DiT` Patchifier:** Temporal compression maps $121 \to 1 + \frac{120}{4} = 31$ latent slices, while $8\times$ spatial compression maps $720 \times 1280 \to 90 \times 160$ ($446{,}400$ latent cells). Applying a $1 \times 2 \times 2$ `DiT` patchify projection yields $L_1 = 31 \times 45 \times 80 = \mathbf{111{,}600\text{ visual tokens}}$. At $B = 1$, a single layer's self-attention matrix multiplications ($\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{P}\mathbf{V}$) require $4 L_1^2 d = 4 \times (111{,}600)^2 \times 3072 \approx \mathbf{153.04\text{ TFLOPs}}$. Across $N_{\mathrm{layers}} = 40$ layers and $25$ `CFG`-guided Euler steps ($50$ forward evaluations), attention alone consumes $50 \times 40 \times 153.04\text{ TFLOPs} \approx \mathbf{306.1\text{ PFLOPs}}$.
- **Upgrading to a `4x16x16` 3D Causal Video VAE + `Reflow` Distillation:** Doubling spatial VAE compression to $16\times$ (increasing latent channels from $16$ to $32\text{–}48$ to preserve perceptual `PSNR`) maps $121 \times 720 \times 1280 \to 31 \times 45 \times 80 = 111{,}600$ latent cells directly; padding height by one row ($45 \to 46$) before $1 \times 2 \times 2$ patching reduces sequence length by $3.91\times$ to $L_2 = 31 \times 23 \times 40 = \mathbf{28{,}520\text{ tokens}}$ ($\approx 27{,}900$ unpadded). Because self-attention scales quadratically with $L$, per-layer attention drops by $15.3\times$ to $4 \times (28{,}520)^2 \times 3072 \approx \mathbf{10.00\text{ TFLOPs}}$, cutting a $25$-step `CFG` generation from $306.1\text{ PFLOPs}$ down to $\mathbf{20.0\text{ PFLOPs}}$. Pairing that `4x16x16` tokenizer with `Reflow` + guidance distillation ($4$ `CFG`-free steps $= 4$ `NFE`) slashes total attention compute another $12.5\times$ to $\mathbf{1.60\text{ PFLOPs}}$—under two seconds on a single `8xH100` `FP8` node.

| Architecture Paradigm | Transport Coupling & Path Geometry | Typical `NFE` Steps | Dominant Compute Scaling ($L$ Tokens) | Primary Production Strength & Trade-Off |
| :--- | :--- | :---: | :---: | :--- |
| **`DDPM` / `DDIM` U-Net** | Variance-preserving curved ODE / SDE | $25\text{–}50$ | $O(L)$ conv + mid-res attn | Strong local inductive bias; saturates on GFLOP scaling & text layout |
| **Independent-Coupling `MM-DiT`** | Linear chords; curved marginal $\mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t]$ | $16\text{–}28$ | $O(B L^2 d)$ joint 2D attn | Crisp typography & composition (`Flux`, `SD3`); multi-step latency |
| **`Reflow` / Distilled Flow `DiT`** | Uncrossed `2-RF` + distribution distillation | **$1\text{–}4$** | $O(B L^2 d)$ ($\le 4$ passes) | Sub-150ms interactive image synthesis; mild tail-diversity compression |
| **3D Causal Video `MM-DiT`** | Resolution-shifted Flow Matching + 3D Causal VAE | $20\text{–}40$ ($4\text{–}8$ distilled) | $O(B L_{\mathrm{vid}}^2 d)$ (`3D-RoPE`) | Coherent 3D physics & occlusion; requires Context Parallelism + `FP8` |

## 20.5 Reference Implementation: Batch-Safe Rectified Flow and Shifted-Grid CFG Sampler

Listing 20.1 implements resolution-shifted Conditional Flow Matching alongside a shifted-grid Classifier-Free Guidance Euler ODE sampler, shaping the `CFG` dropout mask dynamically across `cond.ndim` so 1D class IDs, 2D pooled vectors, and 3D `(B, L_txt, d)` text token sequences drop entire batch examples cleanly.

### Listing 20.1 — Resolution-Shifted Rectified Flow Loss with Rank-Safe CFG Dropout and Euler ODE Sampler

```python
# Listing 20.1: Resolution-shifted Rectified Flow loss with rank-safe CFG dropout and Euler ODE sampler
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_rectified_flow_loss(
    model: nn.Module,
    x1_data: torch.Tensor,
    cond: torch.Tensor,
    null_cond: torch.Tensor,
    cfg_dropout: float = 0.10,
    time_shift: float = 1.0,
) -> torch.Tensor:
    """Conditional Flow Matching loss with resolution shift and rank-agnostic CFG batch dropout."""
    if time_shift <= 0:
        raise ValueError("time_shift must be positive")
    if cond.shape != null_cond.shape:
        raise ValueError(f"cond shape {cond.shape} must match null_cond shape {null_cond.shape}")
    bsz = x1_data.shape[0]
    dev = x1_data.device

    # Logit-normal timestep sampling with high-resolution/video SNR shift (time_shift >= 1.0)
    t_base = torch.sigmoid(torch.randn(bsz, device=dev))
    t = t_base / (t_base + time_shift * (1.0 - t_base))
    t_broadcast = t.view(bsz, *([1] * (x1_data.ndim - 1)))

    x0_noise = torch.randn_like(x1_data)
    xt = (1.0 - t_broadcast) * x0_noise + t_broadcast * x1_data
    target_v = x1_data - x0_noise

    # Reshape strictly to (bsz, 1, ..., 1) matching cond.ndim so 1D labels, 2D vectors,
    # and 3D (bsz, L_txt, d) token sequences drop entire batch examples cleanly
    drop = (torch.rand(bsz, device=dev) < cfg_dropout).view(bsz, *([1] * (cond.ndim - 1)))
    active_cond = torch.where(drop, null_cond, cond)

    pred_v = model(xt, t, active_cond)
    return F.mse_loss(pred_v, target_v)


@torch.no_grad()
def euler_cfg_flow_sample(
    model: nn.Module,
    latent_shape: tuple[int, ...],
    cond: torch.Tensor,
    null_cond: torch.Tensor,
    num_steps: int = 24,
    cfg_scale: float = 4.5,
    time_shift: float = 1.0,
) -> torch.Tensor:
    """Integrates dx/dt = v_theta(x_t, t) from t=0 (Gaussian noise) to t=1 (clean latent)."""
    if time_shift <= 0:
        raise ValueError("time_shift must be positive")
    dev = cond.device
    xt = torch.randn(latent_shape, device=dev)
    bsz = latent_shape[0]
    u_grid = torch.linspace(0.0, 1.0, num_steps + 1, device=dev)
    t_grid = u_grid / (u_grid + time_shift * (1.0 - u_grid))

    for i in range(num_steps):
        t_cur = t_grid[i]
        dt = t_grid[i + 1] - t_cur
        t_batch = torch.full((bsz,), float(t_cur), device=dev)
        v_uncond, v_cond = model(
            torch.cat([xt, xt], dim=0),
            torch.cat([t_batch, t_batch], dim=0),
            torch.cat([null_cond, cond], dim=0),
        ).chunk(2, dim=0)
        v_guided = v_uncond + cfg_scale * (v_cond - v_uncond)
        xt = xt + dt * v_guided

    return xt


if __name__ == "__main__":
    class _ToyFlowNet(nn.Module):
        def forward(self, xt: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return xt * 0.1 + c.mean(dim=(1, 2)).view(xt.shape[0], 1, 1, 1) * (1.0 - t.view(-1, 1, 1, 1))

    toy = _ToyFlowNet()
    c_tok = torch.randn(4, 16, 32)
    c_null = torch.zeros_like(c_tok)
    loss = compute_rectified_flow_loss(toy, torch.randn(4, 4, 8, 8), c_tok, c_null, time_shift=2.0)
    sampled = euler_cfg_flow_sample(toy, (4, 4, 8, 8), c_tok, c_null, num_steps=4, time_shift=2.0)
    assert loss.ndim == 0 and sampled.shape == (4, 4, 8, 8)
```

> **Production Postmortem — Silent Batch-Axis Mask Corruption in 3D Text-Conditioned CFG Dropout:**
> During an upgrade from a 2D pooled-vector `DiT` (`cond` shape `(B, d)`) to a joint `MM-DiT` consuming 3D text token sequences (`cond` shape `(B, L_txt, d)` with `L_txt = 64`), a training pipeline retained a legacy 2D dropout mask `drop = (torch.rand(B, device=dev) < 0.10).unsqueeze(1)` of shape `(B, 1)`.
> Under right-aligned tensor broadcasting on micro-batches of size `B = 64`, `(64, 1)` aligned against the *trailing* `(L_txt, d) = (64, 4096)` axes as `(1, 64, 1)` rather than `(64, 1, 1)`.
> Instead of replacing $10\%$ of batch examples entirely with `null_cond`, `torch.where` masked the exact same $10\%$ of individual word positions across *every* prompt in the batch.
> Training loss decreased smoothly for $120{,}000$ steps with zero shape exceptions because masked-token interpolation remained easily predictable, yet the network never observed a genuine all-null prompt $\varnothing$.
> At inference time, evaluating $\mathbf{v}_\theta(\mathbf{x}_t, t, \varnothing)$ inside Classifier-Free Guidance queried an out-of-distribution conditioning state, producing extreme neon oversaturation and scrambled spatial composition whenever $w > 1.5$.
> Enforcing rank-explicit batch reshaping `drop.view(bsz, *([1] * (cond.ndim - 1)))` (Listing 20.1), asserting full-row null equality in unit tests, and tracking standalone unconditional validation `MSE` permanently eliminated the defect.

## Key Engineering Takeaways

1. **Marginal Curvature Dictates Generative Latency:** Conditional Flow Matching trains on straight linear chords $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\mathbf{x}_1$, yet independent noise-data pairing yields curved marginal ODEs $\mathbf{v}^*(\mathbf{x}_t, t) = \mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t]$ wherever chords cross ($12\text{–}28$ steps); Mini-Batch Optimal Transport and Picard-Lindelöf-unique `Reflow` couplings untangle crossings to unlock $1\text{–}4$ step Euler synthesis.
2. **Zero-Terminal-SNR and Resolution-Shifted Grids Are Mandatory at Scale:** Starting strictly from $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ eliminates low-frequency contrast leakage, while warping timesteps by $s = \sqrt{L_{\mathrm{tokens}} / L_{\mathrm{base}}}$ prevents global layout collapse on high-resolution images and 3D videos.
3. **3D Causal Video VAEs and Axial `3D-RoPE` Anchor Spatiotemporal Coherence:** Compressing `(1 + 4k)` volumes via past-padded `4x8x8` or `4x16x16` causal 3D convolutions eliminates inter-frame flicker and unifies images and videos in one shared latent manifold, while full `3D-RoPE` attention tracks diagonal motion and occlusion across spacetime.

Having established continuous probability-flow transport for high-dimensional visual synthesis, Chapter 21 turns to the inverse and closed-loop challenge:
building unified omni-modal foundation models that perceive arbitrary-resolution documents, converse over simultaneous full-duplex audio streams, and drive continuous $50\text{-Hz}$ physical robotic actuators via flow-matching action heads and latent world models.

## Exercises

**Exercise 20.1 (Tweedie Posterior Identity and Angular Velocity Parameterization):** Under the variance-preserving forward kernel $q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t}\mathbf{x}_0, (1 - \bar{\alpha}_t)\mathbf{I})$,
(a) differentiate the marginal integral $q_t(\mathbf{x}_t) = \int q(\mathbf{x}_t \mid \mathbf{x}_0)p_{\mathrm{data}}(\mathbf{x}_0)\,d\mathbf{x}_0$ with respect to $\mathbf{x}_t$ to prove Tweedie's identity $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t] = \frac{1}{\sqrt{\bar{\alpha}_t}}\left(\mathbf{x}_t + (1 - \bar{\alpha}_t)\nabla_{\mathbf{x}_t}\ln q_t(\mathbf{x}_t)\right)$ and $\nabla_{\mathbf{x}_t}\ln q_t(\mathbf{x}_t) = -\frac{\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t]}{\sqrt{1 - \bar{\alpha}_t}}$.
(b) Parameterizing $\sqrt{\bar{\alpha}_t} = \cos\phi_t$, $\sqrt{1 - \bar{\alpha}_t} = \sin\phi_t$, and angular velocity $\mathbf{v}_t = \cos\phi_t\,\boldsymbol{\epsilon} - \sin\phi_t\,\mathbf{x}_0$, invert the $2 \times 2$ orthogonal transformation between $(\mathbf{x}_0, \boldsymbol{\epsilon})$ and $(\mathbf{x}_t, \mathbf{v}_t)$ to express $\hat{\mathbf{x}}_0(\mathbf{x}_t, \hat{\mathbf{v}}_t)$ without any division by $\cos\phi_t$, explaining why $\mathbf{v}$-prediction remains numerically well-conditioned as $\bar{\alpha}_t \to 0$.

**Exercise 20.2 (Crossing Conditional Chords in 1-Rectified Flow vs. Optimal Transport and Reflow):** Consider a 1D generative problem transporting source distribution $X_0 \sim \frac{1}{2}\delta_{-1} + \frac{1}{2}\delta_{+1}$ at $t = 0$ onto target distribution $X_1 \sim \frac{1}{2}\delta_{-2} + \frac{1}{2}\delta_{+2}$ at $t = 1$ via linear interpolation $X_t = (1 - t)X_0 + tX_1$.
(a) Under independent coupling $\pi_{\mathrm{ind}} = p_0 \otimes p_1$, write all four equally likely chords $(x_0, x_1)$, solve for the interior spacetime point $(x^*, t^*)$ with $t^* \in (0, 1)$ where two distinct chords cross, and evaluate the Bayes-optimal velocity $v^*(x^*, t^*) = \mathbb{E}[X_1 - X_0 \mid X_{t^*} = x^*]$.
(b) Compare the 1-step Euler update $\hat{X}_1 = X_0 + 1 \cdot v^*(X_0, 0)$ under $\pi_{\mathrm{ind}}$ against the Monge Optimal-Transport coupling $\pi_{\mathrm{OT}}$ pairing $(-1 \to -2)$ and $(+1 \to +2)$, and explain how `Reflow` on smooth continuous perturbations around $\pm 1$ eliminates crossings via Picard-Lindelöf uniqueness.

**Exercise 20.3 (Resolution-Shifted Timesteps and 3D Video DiT Context Parallelism):** A 3D Causal Video VAE (`4x16x16` compression stride) followed by a `1x2x2` `DiT` patchifier encodes a $T_{\mathrm{frames}} = 129$-frame video at $1024 \times 1024$ spatial resolution, compared against a baseline $256 \times 256$ single-image `DiT` ($T_{\mathrm{frames}} = 1$) using the identical VAE and patchifier.
(a) Compute the exact visual token counts $L_{\mathrm{base}}$ and $L_{\mathrm{vid}}$, the resolution shift factor $s = \sqrt{L_{\mathrm{vid}} / L_{\mathrm{base}}}$, and the shifted timestep $t_{\mathrm{shifted}}$ corresponding to median logit-normal draw $t_{\mathrm{base}} = 0.5$.
(b) For a $48$-layer Video `DiT` using full MHA ($n_{\mathrm{kv}} d_h = d = 4096$) in `BF16` ($2$ bytes/element) sharded across $N_{\mathrm{CP}} = 8$ GPUs via Ring Context Parallelism, compute the per-GPU sequence chunk length $L_{\mathrm{local}}$ and the per-layer KV tensor bytes received by each rank across the $N_{\mathrm{CP}} - 1$ ring communication steps.
