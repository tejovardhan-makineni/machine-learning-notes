# Diffusion, Flow Matching, Multimodal & World Models

Frontier generative AI unifies discrete autoregressive sequence modeling with continuous-time probability transport over visual, acoustic, and physical world states.
Mastering modern multimodal and generative architectures requires connecting five core paradigms:
**DDPM score-based diffusion**, **straight-line Flow Matching & Rectified Flows**, **Diffusion Transformers (`DiT`)**, **late- vs. early-fusion multimodal transformers**, and **3D spatiotemporal action-conditioned world models**.

---

## 1. Generative Modeling Unification: DDPM, Score Matching & DDIM

**Denoising Diffusion Probabilistic Models (DDPM)** corrupt a clean data sample $x_0 \sim p_{\mathrm{data}}(x)$ across $T$ discrete steps via a variance-preserving Gaussian Markov chain with schedule $\{\beta_t\}_{t=1}^T$.
Defining $\alpha_t = 1 - \beta_t$ and cumulative signal retention $\bar{\alpha}_t = \prod_{s=1}^t \alpha_s$,
any noisy marginal $x_t$ admits closed-form single-step sampling:

$$
q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar{\alpha}_t}\,x_0,\; (1 - \bar{\alpha}_t)\mathbf{I}\right), \qquad x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \quad \epsilon \sim \mathcal{N}(0, \mathbf{I})
$$

Maximizing the variational lower bound (ELBO) on $\ln p_\theta(x_0)$ simplifies—after dropping time-dependent likelihood weights to prioritize perceptual fidelity—to the **noise-prediction MSE objective**:

$$
\mathcal{L}_{\mathrm{simple}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}\{1, T\},\, x_0 \sim p_{\mathrm{data}},\, \epsilon \sim \mathcal{N}(0, \mathbf{I})}\!\left[\|\epsilon - \epsilon_\theta(x_t, t)\|_2^2\right]
$$

By Tweedie's formula, predicting noise $\epsilon_\theta(x_t, t)$ directly estimates the scaled **Stein score function** of the perturbed density:
$\nabla_{x_t} \ln q_t(x_t) \approx -\epsilon_\theta(x_t, t) / \sqrt{1 - \bar{\alpha}_t}$.

- **DDIM (Denoising Diffusion Implicit Models)**:
  Constructs non-Markovian reverse processes sharing identical marginals $q(x_t \mid x_0)$—reusing trained DDPM weights without modification.
  Setting reverse stochasticity $\sigma_t = 0$ yields a **deterministic probability-flow ODE**,
  enabling $20\text{–}50$ step strided trajectory integration and exact latent inversion ($x_0 \leftrightarrow x_T$),
  though curved variance-preserving trajectories still suffer discretization error below $\sim 15$ steps.

---

## 2. Flow Matching & Rectified Flows

**Flow Matching** and **Rectified Flows** replace stochastic Markov chains by learning a deterministic continuous-time velocity vector field $v_\theta(x_t, t) : \mathbb{R}^d \times [0, 1] \to \mathbb{R}^d$
whose Ordinary Differential Equation $\frac{dx_t}{dt} = v_\theta(x_t, t)$ transports Gaussian noise $x_0 \sim \mathcal{N}(0, \mathbf{I})$ at $t = 0$ directly onto data $x_1 \sim p_{\mathrm{data}}$ at $t = 1$.

Under **Optimal-Transport Conditional Flow Matching**, paired draws $(x_0, x_1)$ travel along **straight-line constant-velocity paths**:

$$
x_t = (1 - t)x_0 + t x_1, \qquad \mathcal{L}_{\mathrm{FM}}(\theta) = \mathbb{E}_{t \sim p(t),\, x_0 \sim \mathcal{N}(0,\mathbf{I}),\, x_1 \sim p_{\mathrm{data}}}\!\left[\|v_\theta(x_t, t) - (x_1 - x_0)\|_2^2\right]
$$

### Why Flux, Stable Diffusion 3 & Modern Video Generators Converge in Far Fewer Steps

1. **Zero-Curvature Paths & Low Euler Truncation Error**:
   Because conditional interpolants have zero acceleration ($\frac{d^2 x_t}{dt^2} = 0$),
   explicit Euler/Heun ODE steps ($x_{t + \Delta t} = x_t + \Delta t\, v_\theta(x_t, t)$) remain accurate with coarse step sizes—converging in $12\text{–}28$ native steps,
   and $1\text{–}4$ steps after iterative **Reflow** straightening or consistency/adversarial distillation.
2. **Exact Zero-Terminal-SNR Boundary**:
   Linear interpolation reaches exact pure Gaussian noise $x_0 \sim \mathcal{N}(0, \mathbf{I})$ at $t=0$ with zero residual signal leakage,
   eliminating washed-out contrast and medium-grey brightness bias common in legacy DDPM $\beta_t$ schedules.
3. **Logit-Normal Timestep Sampling**:
   Sampling $t = \sigma(\mathcal{N}(m, s^2))$ concentrates training compute near mid-trajectory $t \approx 0.5$,
   where global spatial layout transitions into fine structural geometry.

---

## 3. Latent Diffusion, Diffusion Transformers (DiT) & Guidance

Running dense self-attention directly over $1024 \times 1024 \times 3$ pixel grids is computationally prohibitive.
**Latent Diffusion** first compresses images via a perceptual KL-regularized autoencoder ($8\times$ spatial stride into $128 \times 128 \times 16$ continuous latents),
reducing token count by $64\times$ while preserving crisp high-frequency textures through patch-GAN + LPIPS decoder losses.

- **Diffusion Transformers (`DiT`) & `adaLN-Zero`**:
  Replaces convolutional U-Nets with isotropic patchified Transformer blocks obeying predictable GFLOP scaling laws.
  Timestep $t$ and pooled conditioning vector $c$ modulate every block via **Adaptive LayerNorm-Zero (`adaLN-Zero`)**,
  regressing scale $\gamma$, shift $\beta$, and residual gate $\alpha$ initialized to $\mathbf{0}$:

$$
h_{\mathrm{out}} = h + \alpha_{\mathrm{attn}} \odot \mathrm{Attention}\!\left(\gamma_1 \odot \mathrm{LN}(h) + \beta_1\right)
$$

  Zero-initializing $\alpha$ makes every DiT block an exact identity function at step $0$, stabilizing $30\text{–}60$ layer optimization.
  **Multimodal DiT (`MM-DiT`)** concatenates text tokens and 2D-RoPE image tokens into one joint bidirectional self-attention sequence with separate modality QKV/FFN weights.

- **Classifier-Free Guidance (CFG)**:
  Drops conditioning $c \to \varnothing$ on $10\text{–}20\%$ of training updates and extrapolates along the conditional direction at inference with scale $w > 1$:

$$
\tilde{\epsilon}_\theta(x_t, t, c) = \epsilon_\theta(x_t, t, \varnothing) + w\left(\epsilon_\theta(x_t, t, c) - \epsilon_\theta(x_t, t, \varnothing)\right)
$$

- **ControlNet & Spatial Adapters**:
  **ControlNet** freezes base backbone weights and attaches trainable encoder clones bridged via zero-initialized $1\times 1$ convolutions to enforce pixel-exact depth, pose, or Canny edge constraints;
  **IP-Adapter** and **LoRA** inject lightweight subject or style adapters into cross-attention layers.

---

## 4. Multimodal Architectures: Late-Fusion VLMs vs. Early-Fusion Omni Models

```mermaid
flowchart TD
    subgraph LateVLM["Late-Fusion Vision-Language Model (VLM)"]
        Tiles["Dynamic High-Res Image Tiles"] --> SigLIP["Vision Transformer (SigLIP / CLIP)"]
        SigLIP --> Conn["PixelShuffle MLP / Perceiver Projector"]
        Conn --> Backbone["Autoregressive LLM Backbone"]
        Prompt["Text BPE Tokens"] --> Backbone
    end
    subgraph EarlyOmni["Native Early-Fusion Any-to-Any & World Generation"]
        Stream["Interleaved Text + Image Tokens + RVQ Audio Codecs"] --> Unified["Unified Multimodal Transformer"]
        Unified -->|"Discrete Autoregression"| Duplex["Low-Latency Speech & Text"]
        Unified -->|"Continuous Latent Context"| Flow3D["3D Causal VAE + Spatiotemporal Flow DiT"]
    end
```

- **Vision Transformers (`ViT`) & Dynamic Tiling**:
  Standard ViTs slice images into $P \times P$ patches ($P \in \{14, 16\}$).
  Modern VLMs preserve fine typography and wide aspect ratios via **native variable-resolution patch packing (`NaViT` + 2D RoPE)** or dynamic tile grids combined with $2\times 2$ pixel-shuffle token compression ($256\text{–}1024$ visual tokens/image).
- **Late-Fusion VLMs (`SigLIP` + Projector + LLM)**:
  Bridge a pretrained contrastive/sigmoid vision backbone to a pretrained LLM via an MLP or Perceiver Resampler.
  Powers **OCR-free document understanding** (mapping complex PDFs, tables, and charts straight to structured JSON)
  and **GUI Computer-Use Agents** emitting grounded screen coordinates (`click(x, y)`, `type`, `scroll`) over live desktop framebuffers.
- **Native Early-Fusion Any-to-Any Models**:
  Train one unified Transformer from scratch across interleaved text BPE, visual patch/VQ tokens, and **Residual Vector Quantization (`RVQ`)** neural audio codec streams ($12.5\text{–}50\text{ Hz}$).
  Native acoustic token modeling retains speaker emotion, interruptions, and sub-300ms duplex latency lost by `ASR -> LLM -> TTS` cascades.

---

## 5. Video Generation & Action-Conditioned World Models

1. **3D Spatiotemporal Causal VAEs & Temporal Attention**:
   Video generators compress $(T \times H \times W)$ volumes jointly (typically $4 \times 8 \times 8 = 256\times$ reduction) using **causal temporal convolutions** (frame $t$ depends only on frames $\le t$),
   unifying single images ($T=1$) and video clips inside one latent space.
   Full **3D spatiotemporal self-attention** with 3D-RoPE preserves physical motion and occlusion permanence far better than factorized `2D Spatial + 1D Temporal` attention.
2. **Interactive World Models (Pixel/Latent Generation vs. JEPA)**:
   Action-conditioned world models simulate environment transitions $z_{t+1} \sim p_\theta(z_{t+1} \mid z_{\le t}, a_t)$ for robotics planning and embodied simulation:
   - **Autoregressive-Diffusion World Models** synthesize explicit visual frames conditioned on continuous actions (ideal for human-in-the-loop simulators and visual inspection, at heavy FLOP cost).
   - **JEPA (Joint-Embedding Predictive Architectures)** predict future representations directly in abstract latent space—avoiding wasting model capacity reconstructing unpredictable pixel noise (water ripples, foliage motion) while using EMA target encoders and variance-covariance regularization to prevent representation collapse.

---

## 6. Reference Implementation: PyTorch Rectified Flow Loss & CFG Euler Sampler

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
) -> torch.Tensor:
    """Straight-line Optimal-Transport Flow Matching objective with logit-normal t sampling."""
    bsz = x1_data.shape[0]
    dev = x1_data.device

    # Logit-normal timestep distribution concentrates compute near mid-trajectory t ~ 0.5
    t = torch.sigmoid(torch.randn(bsz, device=dev))
    t_broadcast = t.view(bsz, *([1] * (x1_data.ndim - 1)))

    x0_noise = torch.randn_like(x1_data)
    xt = (1.0 - t_broadcast) * x0_noise + t_broadcast * x1_data
    target_v = x1_data - x0_noise

    drop = torch.rand(bsz, 1, device=dev) < cfg_dropout
    active_cond = torch.where(drop, null_cond, cond)

    pred_v = model(xt, t, active_cond)
    return F.mse_loss(pred_v, target_v)


@torch.no_grad()
def euler_cfg_flow_sample(
    model: nn.Module,
    latent_shape: tuple[int, ...],
    cond: torch.Tensor,
    null_cond: torch.Tensor,
    num_steps: int = 20,
    cfg_scale: float = 4.5,
) -> torch.Tensor:
    """Integrates dx/dt = v_theta(x_t, t) from t=0 (Gaussian prior) to t=1 (clean latent)."""
    dev = cond.device
    xt = torch.randn(latent_shape, device=dev)
    dt = 1.0 / num_steps
    bsz = latent_shape[0]

    for i in range(num_steps):
        t = torch.full((bsz,), i * dt, device=dev)
        v_uncond, v_cond = model(
            torch.cat([xt, xt], dim=0),
            torch.cat([t, t], dim=0),
            torch.cat([null_cond, cond], dim=0),
        ).chunk(2, dim=0)
        v_guided = v_uncond + cfg_scale * (v_cond - v_uncond)
        xt = xt + dt * v_guided

    return xt
```

---

## 7. Production Failure Modes & Mitigations

- **High-CFG Manifold Burn**:
  Guidance scales $w > 8\text{–}10$ push intermediate latents off the training manifold, causing clipped neon contrast and structural distortion;
  confine CFG to mid-trajectory intervals $t \in [0.2, 0.85]$ or apply dynamic norm rescaling.
- **Dense-Text OCR Hallucination in Fixed-Grid VLMs**:
  Downsampling a full-page financial table into one $336\times 336$ ViT grid aliases digits below patch resolution, causing the LLM prior to fabricate numbers;
  enforce dynamic aspect-ratio high-resolution tiling (`AnyRes` / `NaViT`).
- **Closed-Loop World-Model Rollout Divergence**:
  Autoregressive video rollouts accumulate small latent errors over $50+$ steps (`exposure bias`);
  inject independent noise augmentation onto conditioning history frames during training (**Diffusion Forcing**) so the world model self-stabilizes imperfect histories.

---

**Previous:** [Chapter 6.1: Inference Optimization, KV-Cache & Quantization](./01-inference-optimization-kv-cache-and-quantization.md) | **Part Index:** [Part VI Overview](../06-genai-production-and-frontiers/README.md) | **Next:** [Chapter 6.3: MLOps, LLMOps, Drift Monitoring & Governance](./03-mlops-llmops-drift-monitoring-and-governance.md)
