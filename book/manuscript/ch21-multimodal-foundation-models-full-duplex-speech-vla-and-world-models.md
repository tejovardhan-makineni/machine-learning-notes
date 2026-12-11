# Chapter 21: Omni-Modal Foundation Models, Full-Duplex Speech, VLA Robotics, and World Models

The boundary where foundation models leave pure text behind is defined by three relentless physical constraints:
optical fidelity across variable-aspect visual layouts, zero-lag conversational concurrency over live audio waveforms, and continuous real-time control of physical actuators.
A language model reading a downsampled $336 \times 336$ thumbnail cannot distinguish a `3` from an `8` inside a $300\text{-DPI}$ clinical lab report;
a cascaded `ASR -> LLM -> TTS` voice pipeline gated by silence detection introduces two seconds of awkward turn-taking delay while stripping speaker urgency and hesitation;
and an autoregressive robot controller emitting discrete tokenized joint bins at $4\text{ Hz}$ chatters and stalls during contact-rich assembly.

Overcoming these barriers transformed multimodal AI from bolted-on adapter wrappers into native **omni-modal perception-and-action architectures**.
Dynamic-resolution vision encoders (`NaViT` paired with `SigLIP` pairwise alignment and `2x2` pixel-shuffle compression) preserve native document geometry while post-trained models execute **active visual reasoning**—cropping and zooming schematics mid-thought inside `<think>` trajectories.
Hierarchical **Residual Vector Quantization (`RVQ`)** audio codecs (`Mimi`) feed simultaneous dual-stream full-duplex Transformers (`Moshi`, `GPT-4o` Realtime, `Gemini Live`) that listen and speak on every $40\text{–}80\text{ ms}$ clock tick.
Finally, shared multimodal KV caches drive grounded desktop GUI agents, **$\pi_0$-style continuous flow-matching Vision-Language-Action (`VLA`)** robotics policies emitting smooth $50\text{-Hz}$ motor trajectories, and **Joint-Embedding Predictive Architecture (`JEPA`)** world models that plan thousands of rollouts per second in abstract latent space.

## 21.1 Vision Encoders, Multimodal Fusion, and Active Visual Reasoning

### Dynamic `NaViT` Patch Packing, Pixel-Shuffle Connectors, and `SigLIP` Alignment

A standard Vision Transformer (`ViT`, Chapter 10) partitions an RGB image $\mathbf{I} \in \mathbb{R}^{H \times W \times 3}$ into non-overlapping $P \times P$ patches ($P \in \{14, 16\}$), yielding $L_{\mathrm{vis}} = \frac{HW}{P^2}$ patch tokens.
Warping arbitrary widescreen desktop screenshots or tall multi-column financial statements into a square $336 \times 336$ input grid distorts aspect ratios and aliases fine glyph strokes below the Nyquist sampling threshold of a $14\text{-px}$ patch.
Production Vision-Language Models (`VLMs`) retain native optical resolution while bounding LLM KV-cache growth through two coupled mechanisms:

1. **Native Variable-Resolution Packing (`NaViT` + `2D-RoPE`) and `2x2` Pixel-Shuffle Compression:** `NaViT` packs variable-aspect patch grids directly into variable-length token sequences indexed by axial `(row, col)` **`2D-RoPE`** coordinates (or decomposes ultra-high-resolution pages into dynamic high-DPI tiles paired with a global layout thumbnail). Before feeding visual embeddings into the language backbone, a **`2x2` Pixel-Shuffle connector** folds each $2 \times 2$ spatial neighborhood of $d_v$-dimensional `ViT` tokens into a single $4d_v$ channel vector projected to $d_{\mathrm{model}}$ through a two-layer `GELU` MLP—slashing LLM prefill FLOPs and KV-cache VRAM (Chapter 16) by $4\times$ without discarding sub-patch `OCR` features extracted in the vision tower.
2. **`SigLIP` Pairwise Sigmoid Contrastive Pretraining vs. `CLIP`:** Across a distributed batch of $B$ $L_2$-normalized image-text pairs $\{(\mathbf{u}_i, \mathbf{v}_i)\}_{i=1}^B$, **`CLIP`** optimizes bidirectional softmax `InfoNCE` (Chapter 10), which requires cluster-wide `AllGather` denominator synchronization across every GPU and suffers numerical gradient saturation at massive batch sizes. **`SigLIP`** replaces global batch normalization with $B^2$ independent **pairwise binary logistic losses** using targets $z_{ij} = +1$ for matched pairs ($i = j$) and $z_{ij} = -1$ for unmatched pairs ($i \neq j$), learnable temperature $t = e^{t'}$, and a learnable negative-imbalance bias $b$:

$$
\mathcal{L}_{\mathrm{SigLIP}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \ln \frac{1}{1 + \exp\!\left(-z_{ij}\left(t\,\mathbf{u}_i^\top \mathbf{v}_j + b\right)\right)}
$$

   Because a batch of size $B$ contains $B(B - 1)$ negative pairs for only $B$ positives, initializing $b = 0$ would flood Step-0 updates with massive negative-class gradients; initializing $b \approx -10$ starts predicted positive probabilities near $e^{-10}$, bounding initial loss and unlocking stable asynchronous chunked computation across arbitrary cluster topologies.

### Late-Fusion Connectors vs. Early-Fusion Omni Transformers and Active Visual Reasoning

Architecturally, multimodal foundation models divide along when cross-modal attention begins:

- **Late-Fusion Modular VLMs (`SigLIP` + Spatial MLP / Perceiver + Pretrained LLM):** Graft a frozen or lightly unlocked vision encoder onto a strong pretrained language model via a pixel-shuffle MLP or fixed-query cross-attention Perceiver. Late fusion excels in sample efficiency, modular encoder upgrades, **OCR-free document understanding**, and late-interaction visual patch retrieval (`ColPali`, Chapter 15), though sensory tokenization remains fixed unless trained end-to-end.
- **Native Early-Fusion Any-to-Any Omni-Modal Transformers:** Pretrain one unified causal/prefix-LM backbone from Step 0 over interleaved subword text (`BBPE`), continuous or vector-quantized visual patches, and discrete neural audio streams. Equipping every attention layer with modality-aware **`QK-Norm`** (Chapter 9) prevents high-norm visual or audio queries from destabilizing mixed-entropy attention logits, enabling direct cross-modal reasoning over vocal prosody and interleaved multimodal generation.
- **Active Visual Test-Time Reasoning ("Thinking with Images"):** Even a $2048 \times 2048$ single-pass encoding can miss a $6\text{-px}$ resistor tolerance code tucked inside a dense circuit diagram. Post-trained multimodal reasoning models (Chapter 14) transform vision from passive single-shot encoding into an **active closed-loop perceptual policy**: inside `<think>` trajectories, the model emits Python tool calls (`crop(x1, y1, x2, y2)`, high-DPI zoom re-renders, contrast equalization, or coordinate rulers), appends the newly rendered high-resolution crop tokens to its working context, and verifies fine-grained visual evidence before producing its final answer.

## 21.2 Neural Audio Codecs (`RVQ`) and Full-Duplex Speech-Language Models

Legacy voice interfaces chain three separate models (`Streaming ASR -> Text LLM -> Neural TTS`).
Beyond compounding transcription errors and erasing paralinguistic cues—pitch contours, vocal urgency, laughter, sarcasm, and hesitant pauses—half-duplex pipelines depend on Voice Activity Detection (`VAD`) silence timers ($500\text{–}900\text{ ms}$) that push conversational turn-taking latency to $1.2\text{–}3.0\text{ seconds}$.

### Residual Vector Quantization (`RVQ` — `SoundStream`, `EnCodec`, and `Mimi`)

Native speech-language models tokenize raw $24\text{ kHz}$ PCM waveforms directly through a causal strided convolutional/Transformer encoder into continuous latent frames $\mathbf{z}_t \in \mathbb{R}^d$ at a low frame rate $f_s \in [12.5, 25]\text{ Hz}$ ($40\text{–}80\text{ ms}$ stride).
Encoding studio-grade speech at $1.1\text{–}2.2\text{ kbps}$ with a single vector quantizer would require an intractable codebook of $2^{88}$ vectors.
**Residual Vector Quantization (`RVQ`)** instead cascades $N_q$ hierarchical codebooks $\{\mathcal{C}^{(q)}\}_{q=1}^{N_q}$ (typically $N_q = 8$, each containing $N_c \in \{1024, 2048\}$ embeddings $\mathbf{e}_k^{(q)} \in \mathbb{R}^d$), initializing $\mathbf{r}_t^{(1)} = \mathbf{z}_t$ and iteratively quantizing the remaining residual error:

$$
k_t^{(q)} = \arg\min_{k \in \{1,\dots,N_c\}} \left\|\mathbf{r}_t^{(q)} - \mathbf{e}_k^{(q)}\right\|_2^2, \qquad \mathbf{r}_t^{(q+1)} = \mathbf{r}_t^{(q)} - \mathbf{e}_{k_t^{(q)}}^{(q)}, \qquad \hat{\mathbf{z}}_t = \sum_{q=1}^{N_q} \mathbf{e}_{k_t^{(q)}}^{(q)}
$$

Because nearest-neighbor `argmin` selection has zero gradient almost everywhere, backpropagation routes decoder reconstruction gradients through the **Straight-Through Estimator (`STE`)** $\hat{\mathbf{z}}_t = \mathbf{z}_t + \mathrm{sg}(\hat{\mathbf{z}}_t - \mathbf{z}_t)$ (where $\mathrm{sg}(\cdot)$ denotes stop-gradient), coupled with a commitment penalty $\beta_{\mathrm{vq}}\sum_{q=1}^{N_q} \|\mathbf{r}_t^{(q)} - \mathrm{sg}(\mathbf{e}_{k_t^{(q)}}^{(q)})\|_2^2$ and multi-scale mel-spectrogram adversarial discriminators.
Speech-LLM codecs such as **`Mimi`** further enforce **semantic-acoustic disentanglement**: self-supervised phonetic targets (`WavLM`) are distilled exclusively into the first codebook ($q = 1$), while residual codebooks ($q = 2 \dots N_q$) capture speaker timbre, prosody, and acoustic environment.

### Temporal-Depth Hierarchies, Inner Monologue, and Simultaneous Dual-Stream Full-Duplex

Flattening $N_q = 8$ codebooks sequentially at $25\text{ Hz}$ would inflate autoregressive generation to $200\text{ tok/s}$ per speaker, exhausting KV memory within minutes and breaking real-time budgets.
Full-duplex speech architectures (**`Moshi`**, **`GPT-4o` Realtime**, **`Gemini Live`**) keep the large semantic backbone stepping at the native **$12.5\text{–}25\text{ Hz}$** frame clock via diagonal **Acoustic Delay Patterns** or an explicit **Temporal-Depth Hierarchy**:

1. **Temporal Backbone + Inner Monologue + Depth Transformer:** On each $80\text{ ms}$ frame $t$ ($12.5\text{ Hz}$), the multi-billion-parameter Temporal Transformer emits contextual hidden vector $\mathbf{h}_t$ alongside a time-aligned **Inner Monologue** text token $w_t$ (preserving deep factual and linguistic reasoning accuracy), after which a lightweight $N_q$-step **Depth Transformer** autoregressively samples $(k_t^{(1)}, \dots, k_t^{(N_q)})$ conditioned on $\mathbf{h}_t$ and $w_t$ in a few milliseconds.
2. **Zero-`VAD` Dual-Stream Full-Duplex:** Rather than alternating user and assistant turns, the Temporal Transformer ingests live user audio codes $\mathbf{k}_{t,\mathrm{user}}^{(1:N_q)}$ and emits assistant audio codes $\mathbf{k}_{t,\mathrm{asst}}^{(1:N_q)}$ *simultaneously on every clock tick*—emitting learned silence/breath tokens while listening, interjecting natural backchannels ("mm-hmm"), parsing overlapping speech, and yielding the floor within `< 200 ms` on user barge-in without any external `VAD` gate.

## 21.3 Grounded GUI Agents and Flow-Matching `VLA` Robotics Policies

```mermaid
flowchart LR
    subgraph Inputs["Multimodal Sensory & Proprioceptive Streams"]
        Img["Dynamic High-Res Tiles (NaViT + 2D-RoPE + Pixel-Shuffle)"]
        Aud["Full-Duplex User RVQ Audio (12.5-25 Hz)"]
        Prop["Robot Joint State q_t & Language Goal"]
    end
    Img --> Omni["Omni-Modal Backbone Transformer (Shared KV Cache)"]
    Aud --> Omni
    Prop --> Omni
    Omni -->|"Inner Monologue + Depth Transformer"| SpeechOut["Streaming Assistant RVQ Speech (< 200ms)"]
    Omni -->|"Grounded [0, 1000] Screen Coords"| GUI["Sandboxed GUI / Browser Action Loop"]
    Omni -->|"Cached VLM KV -> Flow-Matching Action Expert"| VLA["Continuous 50-Hz Action Chunk A_{t:t+H}"]
```

| Modality & Embodied Interface | Physical Sampling Rate | Token or Latent Representation | Backbone Step Rate | Dominant Systems or Fidelity Bottleneck |
| :--- | :---: | :--- | :---: | :--- |
| **Subword Text (`BBPE`)** | Discrete stream | $128\text{k}\text{–}256\text{k}$ vocabulary IDs | $\sim 3\text{–}5\text{ tok/word}$ | HBM bandwidth during $B=1$ decode (Chapter 16) |
| **High-Res Document / Image** | Static $1\text{K}\text{–}4\text{K}$ | `NaViT` patches + `2x2` Pixel-Shuffle | $256\text{–}1{,}536\text{ tok/page}$ | Small-glyph aliasing under fixed-grid resizing |
| **Full-Duplex Speech** | $24\text{ kHz}$ PCM $\times 2$ | $N_q = 8$ `RVQ` codebooks (`Mimi`) | **$12.5\text{–}25\text{ steps/s}$** | Loudspeaker acoustic echo & `< 80 ms` frame ceiling |
| **Computer-Use GUI Agent** | $1\text{–}5\text{ Hz}$ frames | High-DPI tiles + pruned A11y metadata | $800\text{–}2{,}000\text{ tok/step}$ | Coordinate grounding drift across OS DPI scaling |
| **`VLA` Robot Control ($\pi_0$)** | $30\text{ Hz}$ RGB + $50\text{ Hz}$ joints | VLM KV cache + continuous $H \times d_a$ chunk | $5\text{–}10\text{ Hz}$ chunk replan | Trajectory mode-averaging under naive MSE cloning |

**Computer-Use GUI Agents** ground perception directly into desktop and browser operating loops (`OSWorld`, Chapter 19), mapping native-aspect screenshots and pruned accessibility trees to resolution-independent `[0, 1000]` coordinates (`click(x, y)`, `drag`, `scroll`, `type`) inside containerized sandboxes to automate legacy enterprise workflows lacking programmatic `MCP` or REST APIs (Chapter 18).

In physical robotics, **Vision-Language-Action (`VLA`)** policies map multi-camera RGB frames $\mathbf{I}_t$, natural-language instructions, and proprioceptive joint angles $\mathbf{q}_t \in \mathbb{R}^{d_q}$ to continuous motor commands $\mathbf{a}_t \in \mathbb{R}^{d_a}$.
First-generation **discrete autoregressive `VLA`s (`RT-2`, `OpenVLA`)** quantized each continuous actuator axis into $256$ discrete vocabulary tokens decoded one dimension at a time—limiting control rates to $3\text{–}7\text{ Hz}$ and introducing quantization jitter during sub-millimeter insertion tasks.
Conversely, naive deterministic MSE regression averages across multimodal human demonstrations (for instance, averaging left-hand and right-hand obstacle-avoidance trajectories directly into a collision through the obstacle's center).

**$\pi_0$-Style Continuous Flow-Matching `VLA`s** resolve both bottlenecks simultaneously.
A pretrained VLM backbone encodes visual and language context into cached Keys and Values $(\mathbf{K}_{\mathrm{VLM}}, \mathbf{V}_{\mathrm{VLM}})$, while a compact ($\sim 300\text{M}$-parameter) **Flow-Matching Action Expert** cross-attends to $(\mathbf{K}_{\mathrm{VLM}}, \mathbf{V}_{\mathrm{VLM}})$ and proprioception $\mathbf{q}_t$ across $5\text{–}10$ fast Euler steps over flow time $\tau \in [0, 1]$ (Chapter 20) to generate an entire **$H$-step continuous action chunk** $\mathbf{A}_t = \mathbf{a}_{t:t+H-1} \in \mathbb{R}^{H \times d_a}$:

$$
\mathbf{A}_t^{(\tau)} = (1 - \tau)\mathbf{A}_t^{(0)} + \tau \mathbf{A}_t^{(1)}, \qquad \mathcal{L}_{\mathrm{VLA}}(\theta) = \mathbb{E}_{\tau,\, \mathbf{A}_t^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),\, \mathbf{A}_t^{(1)}}\!\left[\left\|\mathbf{v}_\theta\!\left(\mathbf{A}_t^{(\tau)}, \tau \mid \mathbf{K}_{\mathrm{VLM}}, \mathbf{V}_{\mathrm{VLM}}, \mathbf{q}_t\right) - \left(\mathbf{A}_t^{(1)} - \mathbf{A}_t^{(0)}\right)\right\|_2^2\right]
$$

### Worked Numerical Example 21.1 — `RVQ` Duplex Bitrate and $50\text{-Hz}$ `VLA` Latency Budget

- **Full-Duplex `RVQ` Bitrate & Conversational Latency:** Raw $24\text{ kHz}$, $16$-bit mono PCM audio demands $24{,}000 \times 16 = \mathbf{384.0\text{ kbps}}$. An $N_q = 8$-stage `Mimi` `RVQ` codec with $N_c = 2048$ ($11\text{ bits/code}$) stepping at $f_s = 12.5\text{ Hz}$ ($80\text{ ms}$ frame window, $1920\times$ temporal stride) compresses speech $349\times$ to $12.5 \times 8 \times 11 = \mathbf{1.10\text{ kbps}}$ ($2.00\text{ kbps}$ at $f_s = 25\text{ Hz}, N_c = 1024$). Because the Depth Transformer resolves all $8$ acoustic tokens inside each $80\text{ ms}$ tick, the $7\text{B}$ Temporal Transformer executes only **$12.5\text{ steps/s}$** ($18\text{ ms}$ Temporal pass $+ 4\text{ ms}$ $8$-step Depth pass $+ 6\text{ ms}$ causal codec decode $= 28\text{ ms}$ compute), achieving **$148\text{ ms}$** end-to-end ear-to-mouth barge-in latency ($80\text{ ms}$ frame buffer $+ 28\text{ ms}$ GPU $+ 40\text{ ms}$ WebRTC transport).
- **$50\text{-Hz}$ Bimanual `VLA` Control Budget:** Driving a $d_a = 14$-DoF bimanual arm ($2 \times 6$ joints $+ 2$ grippers) at $50\text{ Hz}$ requires a smooth command every $\mathbf{20.0\text{ ms}}$. A discrete $7\text{B}$ autoregressive `VLA` decoding $14$ tokens sequentially at $8\text{ ms/token}$ plus $28\text{ ms}$ vision prefill consumes $140\text{ ms/step}$ ($\mathbf{7.1\text{ Hz}}$, violating real-time servo stability). By contrast, a $\pi_0$-style controller prefills two $384\text{p}$ camera views ($512$ pixel-shuffled tokens) through a $3\text{B}$ VLM in **$22.0\text{ ms}$**, then integrates **$8$ Euler steps** of the $300\text{M}$ Flow-Matching Action Expert over an $H = 50$-step ($1.0\text{ s}$) chunk $\mathbf{A}_t \in \mathbb{R}^{50 \times 14}$ at $1.8\text{ ms/step}$ ($\mathbf{14.4\text{ ms}}$), completing a full chunk replan in **$38.0\text{ ms}$** (including $1.6\text{ ms}$ IPC). Replanning closed-loop every $k = 10$ steps ($200\text{ ms}$, $5\text{ Hz}$) while streaming blended commands from the local queue sustains jitter-free **$50\text{-Hz}$** actuation.

## 21.4 Action-Conditioned World Models: `JEPA` vs. Generative Simulators

Embodied agents capable of zero-shot physical planning require internal **World Models** predicting environment transitions $\mathbf{x}_{t+1} \sim p(\cdot \mid \mathbf{x}_{\le t}, \mathbf{a}_t)$ before committing irreversible torques to hardware:

1. **Joint-Embedding Predictive Architectures (`JEPA` — `I-JEPA` & `V-JEPA`):** Pixel- and VAE-level video predictors expend the vast majority of their parameters modeling stochastic high-entropy nuisance details—rustling foliage, carpet grain, specular water ripples—irrelevant to task control. **`JEPA`** predicts future state **strictly in abstract representation space** using an online encoder $\mathbf{z}_t = f_\theta(\mathbf{x}_t)$, an action-conditioned latent predictor $f_{\mathrm{pred}}(\mathbf{z}_t, \mathbf{a}_t)$, and a stop-gradient Exponential Moving Average (`EMA`, $\bar{\theta} \leftarrow \mu\bar{\theta} + (1 - \mu)\theta$) target encoder:

$$
\mathcal{L}_{\mathrm{JEPA}}(\theta, \phi) = \left\|f_{\mathrm{pred}}\!\left(f_\theta(\mathbf{x}_t), \mathbf{a}_t\right) - \mathrm{sg}\!\left(f_{\bar{\theta}}(\mathbf{x}_{t+1})\right)\right\|_2^2
$$

   Because a constant encoder $f_\theta(\mathbf{x}) \equiv \mathbf{c}$ trivially achieves zero prediction error in the absence of contrastive negatives, `JEPA` prevents collapse dynamically via asymmetric predictor + `EMA` stop-gradient dynamics and explicitly via **`VICReg` variance-covariance regularization** (enforcing per-dimension standard deviation $\ge \gamma$ and penalizing off-diagonal feature covariances), monitored continuously via the **effective singular-value rank** $\mathrm{erank}(\mathbf{Z}) = \exp(-\sum_i p_i \ln p_i)$ where $p_i = \sigma_i / \sum_j \sigma_j$. Given an encoded goal observation $\mathbf{z}_g = f_\theta(\mathbf{x}_g)$, **Latent Model Predictive Control (`MPC`)** optimizes $\mathbf{a}_{t:t+H-1}^* = \arg\min_{\mathbf{a}} \|\hat{\mathbf{z}}_{t+H}(\mathbf{a}) - \mathbf{z}_g\|_2^2$ via the Cross-Entropy Method (`CEM`) across thousands of parallel latent rollouts per second on a single GPU.
2. **Generative Interactive World Simulators (`Genie` & Action-Conditioned Causal Video `DiT`s):** Synthesize explicit visual frames conditioned on continuous or inferred latent actions (Chapter 20). Although two to three orders of magnitude more compute-intensive per rollout than `JEPA`, generative world simulators remain indispensable for **closed-loop synthetic `VLA` policy benchmarking**, rare safety-hazard synthesis, and human-auditable counterfactual failure replay.

## 21.5 Reference Implementation: `RVQ` Audio Quantizer and Flow-Matching `VLA` Head

Listing 21.1 provides a multi-stage `RVQ` audio tokenizer applying the Straight-Through Estimator once across the summed residual codebooks (preserving exact unit Jacobian $\partial\hat{\mathbf{z}}_{\mathrm{STE}}/\partial\mathbf{z} = \mathbf{I}$ rather than multiplying reconstruction gradients by $N_q$) alongside a $\pi_0$-style Conditional Flow-Matching `VLA` Action Expert whose $H = 50$ action-horizon tokens attend jointly to cached VLM features, proprioception, and one another to prevent independent per-step bimodal chatter.

### Listing 21.1 — Multi-Stage `RVQ` Audio Quantizer with Out-of-Loop `STE` and Flow-Matching `VLA` Action Head

```python
# Listing 21.1: Multi-stage RVQ audio quantizer with out-of-loop STE and pi_0-style Flow-Matching VLA Action Head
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
            r_flat = residual.reshape(-1, residual.shape[-1])
            dists = (
                r_flat.pow(2).sum(dim=-1, keepdim=True)
                + cb.weight.pow(2).sum(dim=-1).unsqueeze(0)
                - 2.0 * (r_flat @ cb.weight.t())
            )
            idx = dists.argmin(dim=-1).view(z.shape[0], z.shape[1])
            e_q = cb(idx)

            # Commitment loss + 0.5 * codebook loss (0.5 factor matches Exercise 21.2(b) analytical gradients)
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
        self.ffn = nn.Sequential(
            nn.LayerNorm(vlm_dim),
            nn.Linear(vlm_dim, vlm_dim * 2),
            nn.SiLU(),
            nn.Linear(vlm_dim * 2, action_dim),
        )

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

> **Production Postmortem — Acoustic Echo Barge-In Loops and Sim-to-Real Action Covariate Shift:**
> Two field deployments highlight why continuous multimodal loops fail at physical hardware boundaries even when offline benchmarks excel.
> First, when a simultaneous dual-stream full-duplex speech agent (`12.5 Hz` `RVQ`) rolled out from headset-wearing testers to mobile speakerphone users whose browsers disabled WebRTC Acoustic Echo Cancellation (`AEC`), loudspeaker assistant audio bled back into the microphone `RVQ` stream $120\text{ ms}$ later; classifying its own echoed voice as user barge-in, the model interrupted itself every $300\text{ ms}$ in an infinite stutter loop until client-side WebRTC `AEC` reference subtraction and room-impulse-response (`RIR`) echo pretraining were enforced.
> Second, a $\pi_0$-style `VLA` manipulation policy achieved $96\%$ sim success executing entire $H = 50$-step ($1.0\text{ s}$) open-loop chunks, but dropped $38\%$ of physical connectors under real contact slip and suffered violent joint-torque spikes at $50$-step chunk boundaries; switching to receding-horizon replanning every $k = 10$ steps ($200\text{ ms}$) and blending overlapping trajectory predictions with exponential temporal weights $w_i = \exp(-0.15\, i)$ restored smooth compliant insertion.

## Key Engineering Takeaways

1. **Preserve Native Optical Geometry Before Compressing Sequence Length:** Pair dynamic variable-aspect patching (`NaViT` + `2D-RoPE`) and `SigLIP` alignment with `2x2` pixel-shuffle connectors ($4\times$ KV reduction) and `<think>` visual crop-zoom tool calls for dense documents and schematics.
2. **Hierarchy Unlocks Zero-`VAD` Full-Duplex Speech:** Cascaded `RVQ` codecs (`Mimi`) combined with a $12.5\text{–}25\text{ Hz}$ Temporal-Depth + Inner Monologue hierarchy deliver `< 200 ms` simultaneous dual-stream conversation without flattening $200\text{ tok/s}$ acoustic sequences onto the main LLM.
3. **Decouple Semantic Reasoning from High-Rate Continuous Control and Latent Planning:** Cross-attending a compact Flow-Matching Action Expert over cached VLM KV states and intra-chunk action tokens emits multimodal $50\text{-Hz}$ robot trajectory chunks without discretization jitter, while `JEPA` world models enable rapid latent `MPC` free from pixel-level nuisance reconstruction.

Every capability engineered across Chapters 1 through 21—calibrated tabular ensembles, long-context LLMs, ACL-safe hybrid RAG, tool-using multi-agent sandboxes, and real-time multimodal controllers—ultimately faces live, non-stationary production traffic.
Chapter 22 closes this book by synthesizing the operational MLOps, LLMOps observability, statistical drift detection, and end-to-end architecture playbooks required to run these systems reliably at scale.

## Exercises

**Exercise 21.1 (`SigLIP` Negative-Imbalance Initialization and Dynamic Pixel-Shuffle KV Compression):**
(a) In `SigLIP` pretraining across a distributed batch of $B = 32{,}768$ normalized image-text pairs where Step-0 dot products satisfy $\mathbf{u}_i^\top \mathbf{v}_j \approx 0$ for all $(i, j)$, evaluate the exact Step-0 loss $\mathcal{L}_{\mathrm{SigLIP}}$ and the per-negative-pair probability $\sigma(t\,\mathbf{u}_i^\top \mathbf{v}_j + b)$ when bias $b = 0$ versus $b = -10$, explaining why $b = 0$ overwhelms early updates with negative-pair gradients.
(b) A $1792 \times 1344$ financial filing is encoded at native resolution by a $P = 14$ `NaViT` tower and compressed through a `2x2` pixel-shuffle MLP into a $32$-layer GQA LLM ($n_{\mathrm{kv}} = 8$ KV heads, $d_h = 128$, `BF16` KV cache). Compute the exact pre- and post-pixel-shuffle visual token counts and the `BF16` KV-cache MiB saved per page.

**Exercise 21.2 (`RVQ` Bitrate, Temporal-Depth Compute Savings, and `STE` Gradient Flow):**
A full-duplex speech-language model processes $24\text{ kHz}$ $16$-bit mono PCM audio via an $N_q = 8$-stage `RVQ` codec (`Mimi`) with codebook size $N_c = 2048$ at frame rate $f_s = 12.5\text{ Hz}$, modeling $1$ Inner Monologue text token plus $8$ user and $8$ assistant audio tokens per frame.
(a) Compute the assistant audio stream bitrate in $\text{kbps}$, its compression factor relative to raw PCM, and the reduction in main Temporal Transformer sequence length across a $60$-second dialogue compared with flattening all $17$ per-frame tokens sequentially onto one autoregressive backbone.
(b) For single-stage vector quantization $\hat{\mathbf{z}}_{\mathrm{STE}} = \mathbf{z} + \mathrm{sg}(\mathbf{e}_{k^*} - \mathbf{z})$ under objective $\mathcal{L} = \mathcal{L}_{\mathrm{rec}}(\hat{\mathbf{z}}_{\mathrm{STE}}) + \beta_{\mathrm{vq}}\|\mathbf{z} - \mathrm{sg}(\mathbf{e}_{k^*})\|_2^2 + \frac{1}{2}\beta_{\mathrm{vq}}\|\mathbf{e}_{k^*} - \mathrm{sg}(\mathbf{z})\|_2^2$, derive the exact analytical gradients $\nabla_{\mathbf{z}}\mathcal{L}$ and $\nabla_{\mathbf{e}_{k^*}}\mathcal{L}$.

**Exercise 21.3 (Multimodal Obstacle Avoidance in Flow-Matching `VLA`s and `JEPA` Effective Rank):**
(a) Expert robot demonstrations navigating around a cylindrical obstacle centered at $\mathbf{a}_{\mathrm{obs}} = (0, 1)^\top$ pass equally often to the left at $\mathbf{a}_L = (-1, 1)^\top$ and to the right at $\mathbf{a}_R = (+1, 1)^\top$ from identical visual state $\mathbf{s}$. Prove that a deterministic MSE behavioral-cloning policy $\pi^*(\mathbf{s}) = \arg\min_{\mathbf{a}} \mathbb{E}[\|\mathbf{a} - \mathbf{A}\|_2^2 \mid \mathbf{s}]$ collides directly with $\mathbf{a}_{\mathrm{obs}}$, whereas the Bayes-optimal Conditional Flow-Matching velocity field $\mathbf{v}^*(\mathbf{a}^{(\tau)}, \tau \mid \mathbf{s})$ transports $\mathbf{a}^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ cleanly into $\{(-1, 1)^\top, (+1, 1)^\top\}$ by symmetry breaking across the $a_1 = 0$ hyperplane for all $\tau \in (0, 1)$.
(b) Compute the effective singular-value rank $\mathrm{erank}(\mathbf{Z}) = \exp(-\sum_i p_i \ln p_i)$ for two $16$-dimensional `JEPA` validation representation matrices having singular-value spectra $\boldsymbol{\sigma}^{(A)} = (10, 0, \dots, 0)$ and $\boldsymbol{\sigma}^{(B)} = (2, 2, 2, 2, 2, 0, \dots, 0)$, explaining how $\mathrm{erank}$ exposes partial subspace collapse invisible to training MSE.
