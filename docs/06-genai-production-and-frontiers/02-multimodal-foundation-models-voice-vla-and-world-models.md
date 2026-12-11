# Chapter 6.2: Multimodal Foundation Models — VLMs, Full-Duplex Speech, VLA & World Models

Extending foundation models beyond text requires mapping heterogeneous physical signals—variable-aspect high-DPI imagery, overlapping human speech waveforms, live desktop GUIs, $50\text{-Hz}$ robot joint trajectories, and causal physical dynamics—into unified sequence and flow representations.
Modern multimodal engineering rests on four architectural pillars:
**dynamic-resolution vision encoders & active visual reasoning**, **discrete `RVQ` audio codecs & full-duplex speech-language models**, **grounded GUI & flow-matching Vision-Language-Action (`VLA`) policies**, and **action-conditioned latent vs. generative World Models**.

---

## 1. Vision Encoders, Multimodal Fusion & Active Visual Reasoning

### `ViT` Patchification, Dynamic `NaViT` Packing & `SigLIP` Contrastive Alignment

A standard Vision Transformer (`ViT`) partitions an image $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$ into non-overlapping $P \times P$ patches ($P \in \{14, 16\}$), producing $L_{\mathrm{vis}} = \frac{HW}{P^2}$ patch embeddings.
Forcing arbitrary widescreen screenshots or dense financial PDFs into a fixed $336 \times 336$ grid destroys aspect geometry and aliases small typography below the Nyquist patch limit.
Production Vision-Language Models (`VLMs`) preserve native optical detail through two mechanisms:

1. **Native Variable-Resolution Patch Packing (`NaViT` + 2D-RoPE) & Pixel-Shuffle Compression**:
   `NaViT` packs variable-aspect patch grids directly into token sequences indexed by axial `(row, col)` **2D-RoPE** coordinates (or slices high-resolution inputs into dynamic tile grids plus a global thumbnail).
   Before entering the LLM backbone, a **$2 \times 2$ Pixel-Shuffle connector** concatenates each $2 \times 2$ spatial block of $d_v$-dim ViT tokens channel-wise ($4d_v \to d_{\mathrm{model}}$ via a 2-layer GELU MLP), slashing LLM prefill sequence length $L$ and KV-cache footprint ([Chapter 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) by $4\times$ without sacrificing OCR resolution.
2. **`SigLIP` Pairwise Sigmoid Contrastive Pretraining vs. `CLIP`**:
   Across a distributed batch of $B$ L2-normalized image-text embedding pairs $\{(\mathbf{u}_i, \mathbf{v}_i)\}_{i=1}^B$, **`CLIP`** optimizes bidirectional softmax `InfoNCE`—requiring global `AllGather` denominator synchronization across all GPUs and suffering gradient instability at very large batch sizes.
   **`SigLIP`** decouples batch normalization into $B^2$ independent **pairwise binary logistic losses** with labels $z_{ij} = +1$ ($i = j$) and $z_{ij} = -1$ ($i \neq j$), learnable scale $t = e^{t'}$, and negative-imbalance bias $b$ (initialized to $b \approx -10$ so initial loss stays bounded despite the $1 : (B - 1)$ positive-to-negative ratio):

$$
\mathcal{L}_{\mathrm{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \ln \frac{1}{1 + \exp\!\left(-z_{ij}\left(t\,\mathbf{u}_i^\top \mathbf{v}_j + b\right)\right)}
$$

### Late-Fusion Connectors vs. Native Early-Fusion Omni Transformers

- **Late-Fusion VLMs (`SigLIP` + MLP / Perceiver Resampler + Pretrained LLM)**:
  Graft a pretrained vision encoder onto a pretrained language model via a lightweight spatial MLP or fixed-query cross-attention Perceiver.
  Highly modular and sample-efficient for **OCR-free document parsing** and visual patch retrieval (`ColPali`, [Chapter 4.4](../04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md)), though cross-modal gradients cannot reshape low-level sensory tokenization unless unlocked end-to-end.
- **Native Early-Fusion Any-to-Any Omni-Modal Transformers**:
  Pretrain a single unified decoder (with modality-specific `QK-Norm` stabilizing mixed-entropy attention logits) from Step 0 over interleaved text BPE, continuous/VQ visual tokens, and discrete neural audio streams—unlocking direct cross-modal reasoning, native audio prosody understanding, and low-latency multimodal emission.
- **Active Visual Test-Time Reasoning ("Thinking with Images")**:
  Even a $2048 \times 2048$ ViT pass can miss a $6\text{-px}$ resistor label inside an engineering schematic.
  Post-trained multimodal reasoning models ([Chapter 4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)) execute **interleaved visual tool calls inside `<think>` trajectories**: emitting Python `crop(x1, y1, x2, y2)`, zoom re-renders, contrast enhancement, or geometric overlays, inspecting the newly appended high-DPI crop tokens in working memory, and self-correcting spatial hypotheses before answering.

---

## 2. Discrete Audio Codecs & Full-Duplex Speech-Language Models

Traditional voice assistants chain three lossy modules (`ASR -> Text LLM -> TTS`), discarding paralinguistic signals (tone, urgency, sarcasm, hesitation) and incurring $1.2\text{–}3.0\text{ s}$ turn-taking lag gated by brittle Voice Activity Detection (`VAD`) silence thresholds.

### Residual Vector Quantization (`RVQ` — `SoundStream` / `EnCodec` / `Mimi`)

Neural audio codecs compress $24\text{ kHz}$ PCM waveforms via a causal strided encoder into low-rate continuous frames $\mathbf{z}_t \in \mathbb{R}^d$ at $f_s \in [12.5, 25]\text{ Hz}$ ($40\text{–}80\text{ ms}$ per frame).
Representing high-fidelity audio with a single codebook at $1.5\text{–}3\text{ kbps}$ would require an impossible $2^{120}$ entries; **`RVQ`** instead cascades $N_q$ hierarchical codebooks $\{\mathcal{C}^{(q)}\}_{q=1}^{N_q}$ (each of size $N_c \in [1024, 2048]$, typically $N_q = 8$), iteratively quantizing residual error $\mathbf{r}_t^{(1)} = \mathbf{z}_t$:

$$
k_t^{(q)} = \arg\min_{k \in \{1,\dots,N_c\}} \left\|\mathbf{r}_t^{(q)} - \mathbf{e}_k^{(q)}\right\|_2^2, \qquad \mathbf{r}_t^{(q+1)} = \mathbf{r}_t^{(q)} - \mathbf{e}_{k_t^{(q)}}^{(q)}, \qquad \hat{\mathbf{z}}_t = \sum_{q=1}^{N_q} \mathbf{e}_{k_t^{(q)}}^{(q)}
$$

Gradients bypass non-differentiable `argmin` selection via the **Straight-Through Estimator (`STE`)** $\hat{\mathbf{z}}_t = \mathbf{z}_t + \mathrm{sg}(\hat{\mathbf{z}}_t - \mathbf{z}_t)$ paired with commitment regularization $\beta_{\mathrm{vq}}\sum_{q=1}^{N_q} \|\mathbf{r}_t^{(q)} - \mathrm{sg}(\mathbf{e}_{k_t^{(q)}}^{(q)})\|_2^2$ and multi-scale mel-spectrogram adversarial losses.
Modern speech-LLM codecs (**`Mimi`**) enforce **split semantic-acoustic disentanglement**: distilling self-supervised phonetic structure (`WavLM`) exclusively into codebook $q = 1$, while codebooks $q = 2 \dots N_q$ refine speaker timbre and room acoustics.

### Multi-Stream Delay Patterns & Zero-`VAD` Full-Duplex Modeling

Unrolling $N_q = 8$ codebooks sequentially at $25\text{ Hz}$ would swell context rate to $200\text{ tok/s}$.
Architectures such as **`Moshi`**, **`GPT-4o` Realtime**, and **`Gemini Live`** keep the main Transformer stepping at **$12.5\text{–}25\text{ Hz}$** using either diagonal **Acoustic Delay Patterns** or a **Temporal-Depth Hierarchy**:

1. At each $80\text{ ms}$ frame $t$, the large Temporal Transformer emits hidden state $\mathbf{h}_t$ plus time-aligned **Inner Monologue** text token $w_t$ (anchoring linguistic reasoning accuracy), while a tiny $N_q$-step **Depth Transformer** autoregressively predicts $(k_t^{(1)}, \dots, k_t^{(N_q)})$ conditioned on $\mathbf{h}_t$.
2. **Simultaneous Dual-Stream Full-Duplex**: Rather than alternating half-duplex user/assistant turns, the model ingests user input codes $\mathbf{k}_{t,\mathrm{user}}^{(1:N_q)}$ and emits assistant output codes $\mathbf{k}_{t,\mathrm{asst}}^{(1:N_q)}$ *jointly on every clock tick* (emitting silence tokens while listening)—enabling natural backchanneling, overlapping speech comprehension, and `< 200 ms` zero-`VAD` barge-in interruption.

---

## 3. Computer-Use GUI Agents & Vision-Language-Action (`VLA`) Robotics

```mermaid
flowchart LR
    subgraph Inputs["Multimodal Sensory & Proprioceptive Streams"]
        Img["Dynamic High-Res Tiles (NaViT + 2D-RoPE)"]
        Aud["Full-Duplex User RVQ Audio (12.5-25 Hz)"]
        Prop["Robot Joint State q_t & Task Prompt"]
    end
    Img --> Omni["Omni-Modal Backbone Transformer (Shared KV Cache)"]
    Aud --> Omni
    Prop --> Omni
    Omni -->|"Inner Monologue + Depth Transformer"| SpeechOut["Streaming Assistant RVQ Speech (< 200ms)"]
    Omni -->|"Grounded [0, 1000] Screen Coords"| GUI["Sandboxed GUI / Browser Action Loop"]
    Omni -->|"KV Context -> Flow-Matching Action Expert"| VLA["Continuous 50-Hz Action Chunk A_{t:t+H}"]
```

| Modality & Interface | Physical Sampling Rate | Token / Latent Representation | Backbone Sequence Rate | Primary Systems / Fidelity Bottleneck |
| :--- | :---: | :--- | :---: | :--- |
| **Text (`BBPE`)** | Discrete stream | $128\text{k}\text{–}256\text{k}$ subword IDs | $\sim 3\text{–}5\text{ tok/word}$ | HBM bandwidth during decode ([Ch. 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) |
| **High-Res Image / Document** | Static $1\text{K}\text{–}4\text{K}$ | `NaViT` patches + $2\times 2$ Pixel-Shuffle | $256\text{–}1{,}536\text{ tok/image}$ | Small-font aliasing if downsampled to fixed grid |
| **Full-Duplex Speech** | $24\text{ kHz}$ PCM $\times 2$ | $N_q = 8$ `RVQ` codebooks (`Mimi`) | **$12.5\text{–}25\text{ steps/s}$** | Acoustic echo feedback & `< 80 ms` frame budget |
| **Computer-Use GUI** | $1\text{–}5\text{ Hz}$ screenshots | High-DPI tiles + pruned A11y/DOM metadata | $800\text{–}2{,}000\text{ tok/step}$ | Coordinate grounding drift across DPI scaling |
| **`VLA` Robot Control ($\pi_0$)** | $30\text{ Hz}$ RGB + $50\text{ Hz}$ joints | VLM KV cache + continuous $H \times d_a$ chunk | $5\text{–}10\text{ Hz}$ chunk replan | Multi-modal trajectory averaging under pure MSE |

- **Computer-Use GUI Agents**:
  Map raw desktop/browser screenshots to normalized `[0, 1000]` screen coordinates (`click(x, y)`, `drag`, `scroll`, `type`) inside a closed-loop state verifier (`OSWorld`, [Chapter 5.3](../05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md)), operating legacy enterprise software lacking REST or MCP APIs.
- **Vision-Language-Action (`VLA`) Policies (`OpenVLA` Discrete Bins vs. $\pi_0$ Flow-Matching Action Chunks)**:
  Embodied robot policies map multi-view camera frames $\mathbf{I}_t$, natural-language task $u$, and proprioceptive joint vector $\mathbf{q}_t \in \mathbb{R}^{d_q}$ to physical motor commands $\mathbf{a}_t \in \mathbb{R}^{d_a}$.
  - *Discrete Autoregressive `VLA`s (`RT-2`, `OpenVLA`)* discretize each action dimension into $256$ quantile tokens decoded sequentially—capping control throughput near $3\text{–}5\text{ Hz}$ and introducing quantization chatter during fine insertion tasks.
  - *Continuous Flow-Matching Action-Chunk `VLA`s ($\pi_0$)* couple a pretrained VLM semantic backbone to a compact $300\text{M}$-parameter **Action Expert** via shared blockwise cross-attention over cached VLM Keys/Values $(\mathbf{K}_{\mathrm{VLM}}, \mathbf{V}_{\mathrm{VLM}})$.
    Integrating $5\text{–}10$ fast Euler steps over flow time $\tau \in [0, 1]$ synthesizes a smooth **$H$-step continuous trajectory chunk** $\mathbf{A}_t = \mathbf{a}_{t:t+H-1} \in \mathbb{R}^{H \times d_a}$ (e.g., $H = 50$ steps at $50\text{ Hz}$) capable of representing sharp multimodal action distributions (reaching left *or* right around an obstacle without colliding through the mean):

$$
\mathbf{A}_t^{(\tau)} = (1 - \tau)\mathbf{A}_t^{(0)} + \tau \mathbf{A}_t^{(1)}, \qquad \mathcal{L}_{\mathrm{VLA}}(\theta) = \mathbb{E}_{\tau,\, \mathbf{A}_t^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\, \mathbf{A}_t^{(1)}}\!\left[\left\|\mathbf{v}_\theta\!\left(\mathbf{A}_t^{(\tau)}, \tau \mid \mathbf{K}_{\mathrm{VLM}}, \mathbf{V}_{\mathrm{VLM}}, \mathbf{q}_t\right) - \left(\mathbf{A}_t^{(1)} - \mathbf{A}_t^{(0)}\right)\right\|_2^2\right]
$$

---

## 4. Action-Conditioned World Models: `JEPA` vs. Generative Simulators

World models learn environment transition dynamics $\mathbf{x}_{t+1} \sim p(\cdot \mid \mathbf{x}_{\le t}, \mathbf{a}_t)$ so embodied agents can evaluate candidate action plans internally before mutating physical reality:

1. **Joint-Embedding Predictive Architectures (`JEPA` — `I-JEPA` / `V-JEPA`)**:
   Generative pixel/VAE models expend massive capacity predicting high-entropy nuisance details (rustling leaves, carpet texture, water ripples) irrelevant to control.
   **`JEPA`** predicts future state **strictly in abstract representation space** using an online encoder $\mathbf{z}_t = f_\theta(\mathbf{x}_t)$, action-conditioned predictor $f_{\mathrm{pred}}(\mathbf{z}_t, \mathbf{a}_t)$, and stop-gradient exponential-moving-average (`EMA`, $\bar{\theta} \leftarrow \mu\bar{\theta} + (1 - \mu)\theta$) target encoder:

$$
\mathcal{L}_{\mathrm{JEPA}}(\theta, \phi) = \left\|f_{\mathrm{pred}}\!\left(f_\theta(\mathbf{x}_t), \mathbf{a}_t\right) - \mathrm{sg}\!\left(f_{\bar{\theta}}(\mathbf{x}_{t+1})\right)\right\|_2^2
$$

   - **Preventing Trivial Collapse**: Without negative pairs, $f_\theta(\mathbf{x}) \equiv \mathbf{c}$ achieves zero loss! `JEPA` prevents collapse either dynamically via asymmetric predictor + `EMA` stop-gradient dynamics or explicitly via **`VICReg` Variance-Covariance Regularization**—penalizing per-feature standard deviation below $\gamma$ ($\sum_j \max(0, \gamma - \sqrt{\mathrm{Var}(z_j) + \epsilon_{\mathrm{std}}})$) and driving off-diagonal feature covariances to zero.
   - **Planning via Latent Model Predictive Control (`MPC`)**: Given goal observation $\mathbf{z}_g = f_\theta(\mathbf{x}_g)$, Cross-Entropy Method (`CEM`) or gradient search optimizes $\mathbf{a}_{t:t+H-1}^* = \arg\min_{\mathbf{a}} \|\hat{\mathbf{z}}_{t+H}(\mathbf{a}) - \mathbf{z}_g\|_2^2$ entirely in compact latent space (thousands of rollouts per second on one GPU), executing the first action and replanning closed-loop.
2. **Generative Interactive World Simulators (`Genie` / Causal Video Diffusion)**:
   Synthesize explicit visual frames conditioned on continuous or latent actions ([Chapter 6.1](./01-diffusion-flow-matching-and-video-generation.md)).
   Though orders of magnitude heavier per rollout than `JEPA`, pixel/VAE world simulators are indispensable for **closed-loop synthetic policy evaluation**, rare safety-edge-case generation, and human-inspectable counterfactual debugging.

---

## 5. Reference Implementation: `RVQ` Audio Quantizer & Flow-Matching `VLA` Head

```python
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualVectorQuantizer(nn.Module):
    """Multi-stage RVQ audio quantizer with out-of-loop Straight-Through Estimator (STE) & commitment loss."""

    def __init__(self, num_quantizers: int = 8, codebook_size: int = 1024, dim: int = 256) -> None:
        super().__init__()
        self.codebooks = nn.ModuleList([nn.Embedding(codebook_size, dim) for _ in range(num_quantizers)])
        for cb in self.codebooks:
            nn.init.uniform_(cb.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z: torch.Tensor, commitment_weight: float = 0.25) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: (B, L, d) continuous encoder frames at 12.5-25 Hz
        residual = z
        quantized_sum = torch.zeros_like(z)
        commit_loss = torch.zeros((), device=z.device, dtype=z.dtype)
        codes: list[torch.Tensor] = []

        for cb in self.codebooks:
            # ||r - e||^2 = ||r||^2 + ||e||^2 - 2 r @ e^T
            r_flat = residual.reshape(-1, residual.shape[-1])
            dists = (
                r_flat.pow(2).sum(dim=-1, keepdim=True)
                + cb.weight.pow(2).sum(dim=-1).unsqueeze(0)
                - 2.0 * (r_flat @ cb.weight.t())
            )
            idx = dists.argmin(dim=-1).view(z.shape[0], z.shape[1])
            e_q = cb(idx)

            # Commitment loss + 0.5 * codebook loss
            commit_loss = commit_loss + F.mse_loss(residual, e_q.detach()) + 0.5 * F.mse_loss(e_q, residual.detach())
            quantized_sum = quantized_sum + e_q.detach()
            residual = residual - e_q.detach()
            codes.append(idx)

        # Apply STE once outside the loop so d(quantized_ste)/dz = I (1x, never N_q x)
        quantized_ste = z + (quantized_sum - z).detach()
        return quantized_ste, torch.stack(codes, dim=1), commitment_weight * commit_loss


class FlowMatchingVLAActionHead(nn.Module):
    """pi_0-style Conditional Flow-Matching Action Expert predicting (B, H, d_a) 50-Hz trajectories."""

    def __init__(self, vlm_dim: int = 512, proprio_dim: int = 14, action_dim: int = 7, horizon: int = 50) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.action_in = nn.Linear(action_dim + 2, vlm_dim)  # Action + Fourier flow-time [sin(pi*tau), cos(pi*tau)]
        self.proprio_proj = nn.Linear(proprio_dim, vlm_dim)
        self.step_pos = nn.Parameter(torch.randn(1, horizon, vlm_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(embed_dim=vlm_dim, num_heads=8, batch_first=True)
        self.norm1 = nn.LayerNorm(vlm_dim)
        self.ffn = nn.Sequential(nn.LayerNorm(vlm_dim), nn.Linear(vlm_dim, vlm_dim * 2), nn.SiLU(), nn.Linear(vlm_dim * 2, action_dim))

    def predict_velocity(self, noisy_actions: torch.Tensor, tau: torch.Tensor, vlm_kv: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        # noisy_actions: (B, H, d_a), tau: (B,), vlm_kv: (B, L_vlm, d), proprio: (B, d_q)
        tau_feat = torch.stack([torch.sin(math.pi * tau), torch.cos(math.pi * tau)], dim=-1)
        tau_expanded = tau_feat.unsqueeze(1).expand(-1, self.horizon, -1)
        h = self.action_in(torch.cat([noisy_actions, tau_expanded], dim=-1)) + self.step_pos
        context = torch.cat([vlm_kv, self.proprio_proj(proprio).unsqueeze(1)], dim=1)
        norm_h = self.norm1(h)
        kv = torch.cat([context, norm_h], dim=1)
        attn_out, _ = self.cross_attn(query=norm_h, key=kv, value=kv, need_weights=False)
        return self.ffn(h + attn_out)

    def compute_loss(self, gt_actions: torch.Tensor, vlm_kv: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        bsz = gt_actions.shape[0]
        tau = torch.rand(bsz, device=gt_actions.device, dtype=gt_actions.dtype)
        tau_view = tau.view(bsz, 1, 1)
        noise = torch.randn_like(gt_actions)
        a_tau = (1.0 - tau_view) * noise + tau_view * gt_actions
        pred_v = self.predict_velocity(a_tau, tau, vlm_kv, proprio)
        return F.mse_loss(pred_v, gt_actions - noise)

    @torch.no_grad()
    def sample_action_chunk(self, vlm_kv: torch.Tensor, proprio: torch.Tensor, num_steps: int = 8) -> torch.Tensor:
        bsz = vlm_kv.shape[0]
        actions = torch.randn(bsz, self.horizon, self.action_dim, device=vlm_kv.device, dtype=vlm_kv.dtype)
        dt = 1.0 / num_steps
        for step in range(num_steps):
            tau = torch.full((bsz,), step * dt, device=vlm_kv.device, dtype=vlm_kv.dtype)
            actions = actions + dt * self.predict_velocity(actions, tau, vlm_kv, proprio)
        return actions


if __name__ == "__main__":
    rvq = ResidualVectorQuantizer(num_quantizers=8, codebook_size=64, dim=32)
    z_test = torch.randn(2, 5, 32, requires_grad=True)
    quantized_ste, codes, vq_loss = rvq(z_test)
    quantized_ste.sum().backward()
    assert z_test.grad is not None and torch.allclose(z_test.grad, torch.ones_like(z_test))
    assert codes.shape == (2, 8, 5) and vq_loss.ndim == 0

    vla = FlowMatchingVLAActionHead(vlm_dim=64, proprio_dim=14, action_dim=7, horizon=50)
    chunk = vla.sample_action_chunk(torch.randn(2, 16, 64), torch.randn(2, 14), num_steps=4)
    assert chunk.shape == (2, 50, 7)
```

---

## 6. Production Failure Modes & Diagnostics

- **Hallucinated Financial/Clinical OCR Digits under Fixed-Grid ViT Resizing**:
  Squashing a $300\text{-DPI}$ invoice into a single $384 \times 384$ grid blurs `3`, `6`, and `8` into indistinguishable sub-patch averages, causing the LLM language prior to confabulate plausible numbers.
  *Fix*: Enable `NaViT` / dynamic high-res tiling and configure `<think>` visual zoom-crop verification on dense numeric regions.
- **Acoustic Echo Feedback Loops in Full-Duplex Speech Agents**:
  Without hardware/WebRTC Acoustic Echo Cancellation (`AEC`), loudspeaker assistant output bleeds back into the user microphone stream, causing the full-duplex model to falsely detect user barge-in and interrupt itself infinitely.
  *Fix*: Enforce client-side WebRTC `AEC` reference subtraction and train the duplex input stream with synthetic room-impulse-response (`RIR`) echo augmentation.
- **Open-Loop Covariate Shift & Chunk-Boundary Jerk in `VLA` Robotics**:
  Executing all $H = 50$ open-loop steps blindly drifts under contact slip, while abrupt switching between consecutive chunks causes torque spikes.
  *Fix*: Re-query the Action Expert in **receding-horizon** fashion every $k = 10\text{–}15$ steps and blend overlapping chunk predictions with exponential temporal weights $w_i = \exp(-m \cdot i)$.
- **Silent Dimensional Collapse in `JEPA` World Models**:
  Latent embeddings can partially collapse onto a low-rank subspace while still decreasing prediction MSE.
  *Fix*: Continuously monitor the **effective singular-value rank** $\mathrm{erank}(\mathbf{Z}) = \exp\!\left(-\sum_i p_i \ln p_i\right)$ ($p_i = \sigma_i / \sum_j \sigma_j$) across validation batches and enforce `VICReg` variance floors.

---

**Previous:** [Chapter 6.1: Diffusion, Flow Matching & Video Generation](./01-diffusion-flow-matching-and-video-generation.md) | **Part Index:** [Part VI Overview](./README.md) | **Next:** [Chapter 6.3: MLOps, LLMOps, Drift Monitoring & Governance](./03-mlops-llmops-drift-monitoring-and-governance.md)
