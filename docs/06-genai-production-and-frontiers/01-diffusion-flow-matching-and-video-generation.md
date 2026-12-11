# Chapter 6.1: Diffusion, Flow Matching & Spatiotemporal Video Generation

Autoregressive language models factorize discrete distributions over 1D token sequences, whereas high-fidelity image, audio-latent, and video synthesis require transporting continuous high-dimensional probability densities across space and time.
Modern visual generation unifies four mathematical and architectural pillars:
**score-based diffusion SDEs and probability-flow ODEs**, **Optimal-Transport Flow Matching and iterative `Reflow` straightening**, **Latent Diffusion Transformers (`DiT` & `MM-DiT`)**, and **3D spatiotemporal causal video architectures**.

---

## 1. Score-Based Diffusion Unification: DDPM, SDEs & DDIM

### Discrete DDPM Forward Chain & Tweedie Score Equivalence

**Denoising Diffusion Probabilistic Models (DDPM)** progressively corrupt a clean data vector $\mathbf{x}_0 \sim p_{\mathrm{data}}(\mathbf{x})$ over $T$ steps using a variance-preserving Gaussian Markov schedule $\{\beta_t\}_{t=1}^T$.
With $\alpha_t = 1 - \beta_t$ and cumulative signal retention $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$, any intermediate noisy state $\mathbf{x}_t$ is sampled in closed form:

$$
q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}\!\left(\mathbf{x}_t;\; \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right), \qquad \mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

Minimizing the variational upper bound on $-\ln p_\theta(\mathbf{x}_0)$ reduces—after reweighting time-step prefactors to emphasize perceptual structure—to the **noise-prediction MSE objective**:

$$
\mathcal{L}_{\mathrm{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1, T\},\, \mathbf{x}_0 \sim p_{\mathrm{data}},\, \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})}\!\left[\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\|_2^2\right]
$$

By **Tweedie's formula** ($\mathbb{E}[\boldsymbol{\mu} \mid \mathbf{x}_t] = \mathbf{x}_t + \sigma_t^2 \nabla_{\mathbf{x}_t} \ln q_t(\mathbf{x}_t)$), predicting $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$ is algebraically equivalent to estimating the **Stein score function** of the smoothed marginal density $q_t(\mathbf{x}_t)$ and the denoised posterior expectation $\hat{\mathbf{x}}_0(\mathbf{x}_t, t)$:

$$
\nabla_{\mathbf{x}_t} \ln q_t(\mathbf{x}_t) \approx -\frac{\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{1 - \bar{\alpha}_t}}, \qquad \hat{\mathbf{x}}_0(\mathbf{x}_t, t) = \frac{\mathbf{x}_t - \sqrt{1 - \bar{\alpha}_t}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)}{\sqrt{\bar{\alpha}_t}}
$$

At near-zero signal-to-noise ratios ($\bar{\alpha}_t \to 0$), dividing by $\sqrt{\bar{\alpha}_t}$ amplifies estimation variance; production diffusion schedules therefore often parameterize angular **$\mathbf{v}$-prediction** ($\mathbf{v}_t = \sqrt{\bar{\alpha}_t}\,\boldsymbol{\epsilon} - \sqrt{1 - \bar{\alpha}_t}\,\mathbf{x}_0$) for uniform gradient conditioning across all noise levels.

### Continuous-Time SDEs, Probability-Flow ODEs & DDIM

In the continuous limit $T \to \infty$ ($t \in [0, 1]$), forward corruption obeys an Itô Stochastic Differential Equation $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\,dt + g(t)\,d\mathbf{w}$.
By Anderson's theorem, reversing diffusion in time yields a **Reverse-Time SDE** alongside a deterministic **Probability-Flow ODE** that shares the *exact same time-marginal densities* $q_t(\mathbf{x})$:

$$
d\mathbf{x} = \left[\mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \ln q_t(\mathbf{x})\right]dt + g(t)\,d\bar{\mathbf{w}} \quad (\text{SDE}), \qquad \frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla_{\mathbf{x}} \ln q_t(\mathbf{x}) \quad (\text{ODE})
$$

**DDIM (Denoising Diffusion Implicit Models)** corresponds directly to a first-order strided integrator of the variance-preserving Probability-Flow ODE: reusing frozen DDPM weights with zero stochastic noise ($\sigma_t = 0$) enables $20\text{–}50$ step deterministic sampling and exact semantic latent inversion ($\mathbf{x}_0 \leftrightarrow \mathbf{x}_T$).
However, variance-preserving $\sqrt{\bar{\alpha}_t}$ trig schedules trace **curved semi-elliptical trajectories**, causing severe Euler discretization truncation error below $\sim 15$ steps.

---

## 2. Flow Matching, Optimal-Transport Coupling & Iterative `Reflow`

**Flow Matching** and **Rectified Flows** dispense with stochastic noise schedules altogether, directly regressing a continuous-time velocity field $\mathbf{v}_\theta(\mathbf{x}_t, t) : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$ whose ODE $\frac{d\mathbf{x}_t}{dt} = \mathbf{v}_\theta(\mathbf{x}_t, t)$ transports pure Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ at $t = 0$ onto target data $\mathbf{x}_1 \sim p_{\mathrm{data}}$ at $t = 1$ along linear **conditional** chords:

$$
\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1, \qquad \mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t \sim p(t),\, (\mathbf{x}_0, \mathbf{x}_1) \sim \pi(\mathbf{x}_0, \mathbf{x}_1)}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\|_2^2\right]
$$

### Crucial Distinction: Crossing Conditional Chords vs. Straightened Marginal ODEs

A pervasive misconception conflates *straight conditional chords* with *straight marginal ODE trajectories*:

1. **Independent Coupling ($\pi = \mathcal{N}(\mathbf{0}, \mathbf{I}) \otimes p_{\mathrm{data}}$) Still Produces Curved Marginal ODEs**:
   When $\mathbf{x}_0$ and $\mathbf{x}_1$ are paired independently at random, distinct chords $(\mathbf{x}_0, \mathbf{x}_1)$ and $(\mathbf{x}_0', \mathbf{x}_1')$ **intersect** at interior spacetime points $(\mathbf{x}_t, t)$.
   Because a deterministic Markovian vector field $\mathbf{v}_\theta(\mathbf{x}_t, t)$ cannot point in two directions simultaneously at $\mathbf{x}_t$, the unique $L_2$-optimal Bayes predictor averages over all crossing chords passing through $\mathbf{x}_t$:

$$
\frac{d\mathbf{x}_t}{dt} = \mathbf{v}^*(\mathbf{x}_t, t) = \mathbb{E}\!\left[\mathbf{x}_1 - \mathbf{x}_0 \,\middle|\, \mathbf{x}_t\right]
$$

   Averaging intersecting chords induces **curved marginal ODE paths** ($\frac{d^2\mathbf{x}_t}{dt^2} \neq \mathbf{0}$)—far less curved than DDPM schedules, yet still requiring **$12\text{–}28$ Euler/Heun function evaluations (`NFE`)** in standard Rectified Flow models (`SD3`, `Flux-dev`).
2. **Mini-Batch Optimal Transport (`OT-CFM`) Coupling**:
   Replaces independent pairing $\mathcal{N} \otimes p_{\mathrm{data}}$ within each training batch by solving an entropy-regularized Sinkhorn / Earth-Mover coupling $\pi_{\mathrm{OT}}(\mathbf{x}_0, \mathbf{x}_1)$ minimizing $\mathbb{E}[\|\mathbf{x}_1 - \mathbf{x}_0\|_2^2]$.
   By Monge-Kantorovich cyclic monotonicity, optimal-transport assignments untangle geometric chord crossings prior to gradient updates, lowering path variance and Euler error.
3. **Iterative `Reflow` (`2-Rectified Flow`) & Few-Step Distillation (Liu, Gong & Liu)**:
   Given a trained 1-Rectified Flow $\mathbf{v}^{(1)}_\theta$, integrating its deterministic ODE from $\mathbf{z}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ generates coupled endpoints $(\mathbf{z}_0, \hat{\mathbf{z}}_1 = \mathrm{ODE}_1(\mathbf{z}_0))$.
   By **Picard-Lindelöf ODE uniqueness**, trajectories of a smooth deterministic ODE *never cross*; retraining a `2-Rectified Flow` $\mathbf{v}^{(2)}_\theta$ on linear chords $(1 - t)\mathbf{z}_0 + t\hat{\mathbf{z}}_1$ actively collapses marginal transport straightness error $S(\mathbf{v}) = \int_0^1 \mathbb{E}[\|\mathbf{x}_1 - \mathbf{x}_0 - \mathbf{v}(\mathbf{x}_t, t)\|_2^2]\,dt \to 0$, unlocking crisp **$1\text{–}4$ step** Euler synthesis (especially when paired with distribution-matching or adversarial distillation).

### Exact Zero-Terminal-SNR & Resolution-Shifted Logit-Normal Timesteps

- **Zero-Terminal-SNR Boundary**: At $t = 0$, $\mathbf{x}_0 = 1\cdot\mathbf{x}_0 + 0\cdot\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ contains **zero residual low-frequency signal leakage**, eliminating the washed-out medium-grey contrast bias of legacy $\bar{\alpha}_T > 0$ DDPM schedules.
- **Logit-Normal & Resolution-Shifted Sampling**: Base mid-trajectory concentration draws $u \sim \mathcal{N}(m, 1)$, $t_{\mathrm{base}} = \sigma(u)$ around $t \approx 0.5$. Because higher-resolution images and 3D videos possess $s^2\times$ more correlated pixels per object (requiring stronger noise corruption to destroy global layout), modern trainers apply a **resolution-dependent shift** ($s = \sqrt{L_{\mathrm{tokens}} / L_{\mathrm{base}}} > 1$) toward $t \to 0$ (noise):

$$
t_{\mathrm{shifted}} = \frac{t_{\mathrm{base}}}{t_{\mathrm{base}} + s(1 - t_{\mathrm{base}})}
$$

---

## 3. Latent Diffusion, `DiT` (`adaLN-Zero`), Joint `MM-DiT` & Spatial Control

Executing global attention over $1024 \times 1024 \times 3$ raw pixels ($>1\text{M}$ spatial positions) is intractable.
**Latent Diffusion** maps images through a perceptual KL-regularized autoencoder ($8\times$ or $16\times$ spatial downsample into $16\text{–}32$ continuous channels trained with $L_1$ + LPIPS perceptual + PatchGAN losses), shrinking sequence length $L$ by $64\text{–}256\times$.

- **Diffusion Transformers (`DiT`) & `adaLN-Zero`**:
  Patchifies latent grids ($2\times 2$ patches) into an isotropic Transformer backbone exhibiting clean power-law GFLOP scaling.
  Timestep $t$ and pooled vector conditioning $\mathbf{c}_{\mathrm{vec}}$ regress per-block scale $\boldsymbol{\gamma}$, shift $\boldsymbol{\beta}$, and **zero-initialized residual gate $\boldsymbol{\alpha}$**:

$$
\mathbf{h}' = \mathbf{h} + \boldsymbol{\alpha}_{\mathrm{attn}} \odot \mathrm{Attention}\!\left(\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{h}) + \boldsymbol{\beta}_1\right), \qquad \mathbf{h}_{\mathrm{out}} = \mathbf{h}' + \boldsymbol{\alpha}_{\mathrm{mlp}} \odot \mathrm{MLP}\!\left(\boldsymbol{\gamma}_2 \odot \mathrm{LN}(\mathbf{h}') + \boldsymbol{\beta}_2\right)
$$

  Initializing $\boldsymbol{\alpha} = \mathbf{0}$ turns every block into an exact identity map at Step 0, stabilizing $30\text{–}60$ layer (`N_layers`) training.
- **Joint Multimodal `DiT` (`MM-DiT`)**:
  Replaces asymmetric cross-attention by concatenating frozen text-encoder tokens ($\mathbf{h}_{\mathrm{txt}} \in \mathbb{R}^{B \times L_{\mathrm{txt}} \times d}$) and 2D-RoPE visual patch tokens ($\mathbf{h}_{\mathrm{img}} \in \mathbb{R}^{B \times L_{\mathrm{img}} \times d}$) into **one bidirectional self-attention sequence** while maintaining separate modality-specific QKV, `RMSNorm` (`QK-Norm`), and SwiGLU FFN projections so text and visual feature statistics never collide.
- **Classifier-Free Guidance (`CFG`) & Spatial Control**:
  Training drops conditioning $\mathbf{c} \to \varnothing$ with probability $p_{\mathrm{drop}} \in [0.10, 0.20]$; inference extrapolates velocity with guidance weight $w > 1$:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_t, t, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_t, t, \varnothing) + w\Big(\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_t, t, \varnothing)\Big)
$$

  **ControlNet** attaches trainable encoder clones bridged via zero-initialized $1\times 1$ projections to enforce pixel-aligned depth, Canny edge, or skeletal pose maps without disturbing base weights, while **LoRA** and **IP-Adapter** inject lightweight style/identity conditioning.

---

## 4. 3D Spatiotemporal Causal Video VAEs & Video `DiT`s

```mermaid
flowchart LR
    Clips["Raw Video (1 + 4k) x H x W + Single Images"] --> CVAE["3D Causal Video VAE Encoder (4x8x8 or 4x16x16 Stride)"]
    CVAE --> Patch["3D Patchify + Factorized (t, h, w) 3D-RoPE"]
    Prompt["Text Prompt + Reference Keyframe Latents"] --> MMDiT["Joint 3D Spatiotemporal MM-DiT (adaLN-Zero + QK-Norm)"]
    Patch --> MMDiT
    MMDiT -->|"Rectified Flow Euler / Heun ODE"| Dec["3D Causal VAE Decoder (Streaming Temporal Chunks)"]
```

1. **3D Spatiotemporal Causal Video VAEs (`4x8x8` & `4x16x16` Compression)**:
   Applying a 2D image VAE frame-by-frame leaves temporal redundancy uncompressed and causes severe high-frequency **inter-frame flicker**.
   Modern video generators compress $(T_{\mathrm{frames}} \times H \times W)$ volumes jointly by $4 \times 8 \times 8 = 256\times$ (or $4 \times 16 \times 16 = 1024\times$ with $32\text{–}48$ latent channels) using **temporally causal 3D convolutions**:
   - Every temporal kernel pads *only into the past* (frame $t$ depends strictly on frames $\le t$), preventing future-frame information leakage and enabling constant-memory streaming decode of long clips.
   - Frame `0` is encoded with zero-padded history as an independent $1 \times \frac{H}{8} \times \frac{W}{8}$ slice while subsequent $(4k)$ frames compress $4\!:\!1$, mapping **single images ($T_{\mathrm{frames}} = 1$) and videos ($T_{\mathrm{frames}} = 1 + 4k$) into one shared latent space** for joint image-video co-training.
2. **Factorized `2D + 1D` vs. Full `3D` Spatiotemporal Attention**:
   A $5$-second $24\text{-fps}$ $720\text{p}$ clip ($121 \times 720 \times 1280$) yields $31 \times 45 \times 80 = 111{,}600$ latent cells ($L \approx 27{,}900$ tokens after $2\times 2$ spatial patching).
   - *Factorized `2D Spatial + 1D Temporal` Attention* restricts temporal heads to identical $(h, w)$ pixel coordinates across frames—breaking down whenever camera pans or fast object motion translate an entity diagonally across spatial patches!
   - *Full `3D` Self-Attention with Axial `(t, h, w)` `3D-RoPE`* splits head dimensions across temporal, vertical, and horizontal rotary frequencies (accelerated via `FlashAttention-3` or local-global **Sliding Tile Attention**), enabling every patch $(t_2, h_2, w_2)$ to attend directly to its displaced physical ancestor $(t_1, h_1, w_1)$ for consistent 3D parallax, lighting, and occlusion permanence.

| Architecture Paradigm | Transport Coupling & Path Geometry | Typical `NFE` Steps | Dominant Compute Scaling ($L$ Tokens) | Key Production Strength / Limitation |
| :--- | :--- | :---: | :---: | :--- |
| **DDPM / DDIM U-Net** | Variance-preserving curved ODE/SDE | $25\text{–}50$ | $O(L)$ conv + mid-res attn | Mature spatial inductive bias; saturates on scaling & text layout |
| **Independent-Coupling `MM-DiT`** | Linear chords; curved marginal $\mathbb{E}[\mathbf{x}_1-\mathbf{x}_0\mid \mathbf{x}_t]$ | $16\text{–}28$ | $O(B L^2 d)$ joint 2D attn | Strong typography & composition (`Flux`, `SD3`); multi-step latency |
| **`Reflow` / Distilled Flow `DiT`** | Uncrossed `2-RF` + distribution distillation | **$1\text{–}4$** | $O(B L^2 d)$ ($\le 4$ passes) | Sub-150ms interactive image synthesis; slight diversity compression |
| **3D Causal Video `MM-DiT`** | Resolution-shifted Flow Matching + 3D Causal VAE | $20\text{–}40$ | $O(B L_{\mathrm{vid}}^2 d)$ (`3D-RoPE`) | Coherent physics & occlusion; requires Context Parallelism + `FP8` |

---

## 5. Reference Implementation: Batch-Safe Rectified Flow Loss & CFG Sampler

```python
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
    if cond.shape != null_cond.shape:
        raise ValueError(f"cond shape {cond.shape} must match null_cond shape {null_cond.shape}")
    bsz = x1_data.shape[0]
    dev = x1_data.device

    # Logit-normal timestep sampling with optional high-resolution/video SNR shift (time_shift >= 1.0)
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
```

---

## 6. Production Failure Modes & Diagnostics

- **High-CFG Off-Manifold Oversaturation**:
  Large guidance weights ($w > 7\text{–}9$) push Euler steps outside the high-density latent support, manifesting as clipped neon highlights and structural artifacts.
  *Fix*: Restrict CFG active intervals to mid-trajectory $t \in [0.15, 0.85]$ (setting $w = 1$ near $t \to 0$ and $t \to 1$) or apply orthogonal/norm-clamped velocity projection.
- **High-Resolution / Video Layout Collapse from Unshifted Timesteps**:
  Training or sampling a $1024^2$ image or $31$-frame video volume with unshifted $s = 1.0$ leaves strong low-frequency spatial correlation at $t = 0.5$, starving global composition of high-noise steps and producing duplicated limbs or fragmented scenes.
  *Fix*: Scale timestep shift $s = \sqrt{L / L_{\mathrm{base}}}$ proportionally to latent token count (e.g., $s \approx 3.0\text{–}5.0$ for HD video `DiT`s).
- **Temporal Chunk-Boundary Popping & Autoregressive Physics Drift**:
  Decoding long videos in disjoint non-overlapping causal VAE slices creates visible brightness pops every $4k$ frames, while long autoregressive video rollouts diverge via compounding exposure bias.
  *Fix*: Cache causal conv states across streaming decode chunks (or blend $2\text{–}4$ overlapping latent frames) and corrupt conditioning history frames with independent noise levels during training (**Diffusion Forcing**).

---

**Previous:** [Part VI Overview: GenAI Production & Multimodal Frontiers](./README.md) | **Part Index:** [Part VI Overview](./README.md) | **Next:** [Chapter 6.2: Multimodal Foundation Models — VLMs, Speech, VLA & World Models](./02-multimodal-foundation-models-voice-vla-and-world-models.md)
