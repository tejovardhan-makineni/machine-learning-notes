# Chapter 10: Inductive Biases — Convolutions, State-Space Duality, Contrastive SSL, and Latent Variables

An unconstrained dense layer $\mathbf{y} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$ treats its input $\mathbf{x} \in \mathbb{R}^d$ as an unstructured coordinate list. Permuting the pixels of a natural image by a fixed random matrix leaves a multi-layer perceptron mathematically indifferent: it possesses the same representational capacity before and after the scramble, yet it must expend millions of labeled examples rediscovering that adjacent pixels correlate and that a cat in the upper-left corner obeys the same visual statistics as a cat in the lower-right. An architectural **inductive bias** resolves this statistical inefficiency by embedding known physical or structural symmetries directly into the weight parameterization. Baking two-dimensional translation equivariance into convolutional filter banks or continuous-time causal state dynamics into selective state-space recurrences deliberately restricts the hypothesis space, trading raw universal flexibility for dramatic gains in sample efficiency on spatial grids and $O(L)$ linear memory scaling across hundred-thousand-token streams.

Even in an era dominated by attention backbones (Part IV), these domain-aligned priors remain indispensable building blocks of frontier systems. Modern hybrid vision-language and reasoning architectures routinely pair depthwise-separable convolutional stems with `Mamba-2` state-space layers, pretrain visual encoders via `InfoNCE`, `SigLIP`, or latent self-distillation (`DINOv2`, `I-JEPA`), and compress continuous sensory manifolds into reparameterized variational latent spaces that underpin score diffusion and flow matching (Chapter 20). This chapter derives each of those four pillars from first principles and translates their invariants into production-hardened PyTorch modules.

## 10.1 Spatial Equivariance, Receptive Fields, and Modern ConvNets

Given a multi-channel spatial tensor $\mathbf{X} \in \mathbb{R}^{C_{\mathrm{in}} \times H_{\mathrm{in}} \times W_{\mathrm{in}}}$ and a learnable four-dimensional filter bank $\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K \times K}$, a two-dimensional convolutional layer computes discrete cross-correlation under stride $S \ge 1$, dilation $D \ge 1$, and symmetric zero-padding $P \ge 0$:

$$
Y_{o, u, v} = b_o + \sum_{c=1}^{C_{\mathrm{in}}} \sum_{p=0}^{K-1} \sum_{q=0}^{K-1} W_{o, c, p, q} \, X_{c,\, u S + p D - P,\, v S + q D - P}
$$

Two structural constraints distinguish this operator from a general linear map. First, **local connectivity** ($K \ll H_{\mathrm{in}}$) restricts each output activation to a bounded spatial neighborhood. Second, **spatial weight sharing** applies the exact same kernel tensor $W_{o, c, p, q}$ at every spatial location $(u, v)$. Consequently, unit-stride convolution ($S = 1$) commutes exactly with the two-dimensional integer shift operator $[T_{\Delta}\mathbf{X}]_{c, u, v} = X_{c, u - \Delta_u, v - \Delta_v}$ (up to boundary padding):

$$
\mathrm{Conv}\!\left(T_{\Delta}\mathbf{X}; \mathbf{W}\right) = T_{\Delta}\mathrm{Conv}\!\left(\mathbf{X}; \mathbf{W}\right)
$$

This **translation equivariance** slashes parameter count from $O(H_{\mathrm{in}}^2 W_{\mathrm{in}}^2 C_{\mathrm{in}} C_{\mathrm{out}})$ to $O(K^2 C_{\mathrm{in}} C_{\mathrm{out}})$ while ensuring that an edge or texture detector learned in one region transfers instantaneously across the entire visual field. Care is required whenever spatial resolution changes: strided downsampling ($S > 1$) aliases high-frequency spatial signals and breaks sub-grid shift equivariance unless preceded by low-pass anti-aliasing blur filters, while learned upsampling via transposed convolutions (`ConvTranspose2d`) introduces periodic checkerboard artifacts whenever $K$ is not an integer multiple of $S$ (such as $K = 3, S = 2$), making bilinear or nearest-neighbor interpolation followed by a unit-stride $3 \times 3$ convolution the safer production choice.

Along either spatial axis, an input extent $H_{\mathrm{in}}$ produces an output extent governed by floor-division lattice counting:

$$
H_{\mathrm{out}} = \left\lfloor \frac{H_{\mathrm{in}} + 2P - D(K - 1) - 1}{S} \right\rfloor + 1
$$

Setting $P = D(K - 1) / 2$ for odd $K$ and unit stride $S = 1$ preserves resolution ($H_{\mathrm{out}} = H_{\mathrm{in}}$). Across an $L$-layer convolutional hierarchy, let $J_l = \prod_{m=1}^{l} S_m$ denote the cumulative stride at depth $l$ ($J_0 = 1$) and $R_l$ denote the **effective receptive field** width measured in input pixels ($R_0 = 1$). Appending layer $l$ expands each output unit's input span by its dilated kernel footprint $D_l(K_l - 1)$ scaled by the incoming pixel lattice spacing $J_{l-1}$:

$$
R_l = R_{l-1} + D_l (K_l - 1) J_{l-1} = 1 + \sum_{m=1}^{l} D_m (K_m - 1) \prod_{i=1}^{m-1} S_i
$$

This recurrence explains two classical architectural rules. Under **small-kernel factorization**, stacking two unit-stride $3 \times 3$ convolutions reaches the same $R_2 = 1 + 2 + 2 = 5$ pixel span as a single $5 \times 5$ kernel while consuming $2(9C^2) = 18C^2$ parameters instead of $25C^2$ and inserting an extra intermediate nonlinearity. Under **exponential dilation**, keeping $S_l = 1$ and setting $D_l = 2^{l-1}$ grows the receptive field exponentially as $R_L = 1 + (K - 1)(2^L - 1)$ without sacrificing full-resolution spatial grids—an essential design pattern for dense semantic segmentation and raw audio synthesis.

Standard $K \times K$ convolution entangles spatial aggregation and cross-channel mixing inside a single tensor contraction costing $H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}} C_{\mathrm{out}}$ multiply-accumulates (MACs). **Depthwise-separable convolution** decouples these roles into two sequential stages: a $K \times K$ **depthwise convolution** (`groups = C_in`) applying one independent spatial filter per input channel ($H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}}$ MACs), followed by a $1 \times 1$ **pointwise convolution** mixing channels linearly at every pixel ($H_{\mathrm{out}} W_{\mathrm{out}} C_{\mathrm{in}} C_{\mathrm{out}}$ MACs). Forming the exact arithmetic ratio reveals why wide separable kernels are computationally inexpensive:

$$
\frac{\mathrm{FLOPs}_{\mathrm{DW\text{-}Sep}}}{\mathrm{FLOPs}_{\mathrm{Standard}}} = \frac{H_{\mathrm{out}} W_{\mathrm{out}} C_{\mathrm{in}}\left(K^2 + C_{\mathrm{out}}\right)}{H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}} C_{\mathrm{out}}} = \frac{1}{C_{\mathrm{out}}} + \frac{1}{K^2}
$$

**`ConvNeXt`** exploited this $1/K^2$ decoupling to modernize classical `ResNet` backbones using design choices pioneered by Vision Transformers: a non-overlapping $4 \times 4$ stride-$4$ patchify stem, inverted bottleneck residual blocks ($C \to 4C \to C$) led by wide $7 \times 7$ depthwise convolutions, `GELU` nonlinearities, a single `LayerNorm` per block, and dedicated $2 \times 2$ stride-$2$ spatial downsampling stages.

### Worked Numerical Example 10.1 — ConvNeXt Receptive-Field Growth and Depthwise-Separable Arithmetic

To ground both formulas numerically, consider a $224 \times 224$ RGB input entering a `ConvNeXt` stage. The $4 \times 4$ stride-$4$ stem ($K_1 = 4, S_1 = 4, D_1 = 1, P_1 = 0$) maps the grid to $H_{\mathrm{out}} = \lfloor(224 - 4)/4\rfloor + 1 = 56$, establishing $R_1 = 1 + 1(4 - 1)(1) = 4$ pixels and cumulative stride $J_1 = 4$. Stacking three unit-stride $7 \times 7$ depthwise blocks ($K = 7, S = 1, D = 1, P = 3$) maintains the $56 \times 56$ grid while expanding the receptive field by $6 \times 4 = 24$ pixels per block: $R_2 = 28$, $R_3 = 52$, and $R_4 = 76$ input pixels. Appending one $2 \times 2$ stride-$2$ downsampler ($K_5 = 2, S_5 = 2$) advances $R_5 = 76 + 1(2 - 1)(4) = 80$ pixels with $J_5 = 8$, so a single subsequent $7 \times 7$ block reaches $R_6 = 80 + 6(8) = 128$ pixels—spanning over half the image width. Now compare the arithmetic cost of a $7 \times 7$ spatial operator on the $56 \times 56$ grid at channel width $C_{\mathrm{in}} = C_{\mathrm{out}} = 384$. A dense $7 \times 7$ convolution executes $56 \times 56 \times 49 \times 384 \times 384 = 22{,}658{,}678{,}784$ MACs ($\approx 22.66\text{ GMACs}$, or $45.32\text{ GFLOPs}$). Factorizing into a $7 \times 7$ depthwise plus $1 \times 1$ pointwise stage requires $3{,}136 \times 384 \times (49 + 384) = 521{,}428{,}992$ MACs ($\approx 0.521\text{ GMACs}$), achieving the exact ratio $\frac{1}{384} + \frac{1}{49} = \frac{433}{18{,}816} \approx 0.02301$—a $43.45\times$ compute reduction.

## 10.2 Recurrent Jacobians, Gated Highways, and State-Space Duality

Sequential streams—audio waveforms, physiological telemetry, and autoregressive language—require causal operators whose state summarizes arbitrarily long histories. A vanilla Recurrent Neural Network updates hidden state $\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b})$. Under **Backpropagation Through Time (BPTT)** across $T - \tau$ steps, the state sensitivity chains $T - \tau$ non-commuting step Jacobians in strictly descending temporal order (whose reverse-mode column-gradient VJP evaluates $\left(\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau}\right)^\top \nabla_{\mathbf{h}_T}\mathcal{L} = \mathbf{J}_{\tau+1}^\top \mathbf{J}_{\tau+2}^\top \cdots \mathbf{J}_T^\top \nabla_{\mathbf{h}_T}\mathcal{L}$; compare Chapter 8):

$$
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau} = \mathbf{J}_T \mathbf{J}_{T-1} \cdots \mathbf{J}_{\tau+1}, \qquad \mathbf{J}_k = \mathrm{diag}\!\left(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k\right)\mathbf{W}_{hh}
$$

Because $1 - h_{k,i}^2 \in (0, 1]$ implies $\|\mathrm{diag}(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k)\|_2 \le 1$, spectral norm submultiplicativity bounds sensitivity by $\left\|\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau}\right\|_2 \le (\sigma_{\max}(\mathbf{W}_{hh}))^{T - \tau}$. The resulting stability conditions are deliberately asymmetric: $\sigma_{\max}(\mathbf{W}_{hh}) < 1$ is strictly **sufficient** to force exponential **gradient vanishing** within $20\text{--}50$ timesteps, whereas $\sigma_{\max}(\mathbf{W}_{hh}) > 1$ is a **necessary** (though not sufficient, because $\tanh$ saturation or rotating singular subspaces can damp expansion) condition for **gradient explosion** along unsaturated trajectories ($\mathbf{h}_k \approx \mathbf{0}$) aligned with the dominant singular directions of $\mathbf{W}_{hh}$.

**Long Short-Term Memory (`LSTM`)** breaks this multiplicative decay by introducing an additive cell highway $\mathbf{c}_t$ regulated by sigmoidal forget ($\mathbf{f}_t$), input ($\mathbf{i}_t$), and output ($\mathbf{o}_t$) gates computed over concatenated context $\mathbf{u}_t = [\mathbf{h}_{t-1}; \mathbf{x}_t]$:

$$
\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{u}_t + \mathbf{b}_f), \quad \mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{u}_t + \mathbf{b}_i), \quad \mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{u}_t + \mathbf{b}_o), \quad \tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c \mathbf{u}_t + \mathbf{b}_c)
$$

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

Because $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \mathrm{diag}(\mathbf{f}_t)$ along the direct highway (plus indirect gate terms), initializing the forget-gate bias to $\mathbf{b}_f = +\mathbf{1}$ holds $\mathbf{f}_t \approx \mathbf{1}$ at initialization, creating an unattenuated **Constant Error Carousel** across hundreds of steps. The **Gated Recurrent Unit (`GRU`)** simplifies this topology into a single state vector via reset gate $\mathbf{r}_t$ and convex interpolation gate $\mathbf{z}_t$: $\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$. Yet both `LSTM` and `GRU` retain a severe systems bottleneck: because gates depend nonlinearly on $\mathbf{h}_{t-1}$, step $t$ cannot execute until step $t-1$ finishes, forcing $O(L)$ sequential kernel launches that starve wide Tensor Cores during pretraining.

**State-Space Models (SSMs)** unlock parallel sequence training by removing the nonlinear activation from the state-to-state transition. Starting from continuous-time linear dynamics $\dot{\mathbf{h}}(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}_t x(t)$ and readout $y(t) = \mathbf{C}_t^\top \mathbf{h}(t)$ over latent state $\mathbf{h}(t) \in \mathbb{R}^{d_{\mathrm{state}}}$, exact **Zero-Order Hold (ZOH)** discretization across step size $\Delta_t > 0$ yields discrete transition operators:

$$
\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A}), \qquad \bar{\mathbf{B}}_t = (\Delta_t \mathbf{A})^{-1}\!\left(\exp(\Delta_t \mathbf{A}) - \mathbf{I}\right)\Delta_t \mathbf{B}_t \approx \Delta_t \mathbf{B}_t
$$

$$
\mathbf{h}_t = \bar{\mathbf{A}}_t \mathbf{h}_{t-1} + \bar{\mathbf{B}}_t x_t, \qquad y_t = \mathbf{C}_t^\top \mathbf{h}_t
$$

Linear time-invariant SSMs (**`S4`**) hold $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$ fixed across all timesteps—initializing $\mathbf{A}$ with structured **HiPPO** matrices that project continuous history onto orthogonal polynomial bases—so training collapses to an $O(L \log L)$ parallel FFT convolution while inference runs in $O(1)$ recurrent state memory. Time invariance, however, prevents content-based filtering: an LTI recurrence cannot selectively ignore filler tokens or reset state at document boundaries. **`Mamba` (Selective SSM)** restores content selectivity over diagonal $\mathbf{A}$ by parameterizing $\Delta_t = \mathrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t)$, $\mathbf{B}_t = \mathbf{W}_B \mathbf{x}_t$, and $\mathbf{C}_t = \mathbf{W}_C \mathbf{x}_t$ directly from token $\mathbf{x}_t$ (applying the first-order Euler input discretization $\bar{\mathbf{B}}_t \approx \Delta_t \mathbf{B}_t$). When $\Delta_t$ spikes on a salient token, $\bar{\mathbf{A}}_t$ decays stale history and writes $\mathbf{x}_t$ strongly; as $\Delta_t \to 0$ on irrelevant tokens, $\bar{\mathbf{A}}_t \to \mathbf{I}$ preserves existing memory undisturbed. Although time-varying transitions invalidate FFT convolution, affine state updates compose via the associative binary operator $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1,\, a_2 b_1 + b_2)$, executing in $O(L d_{\mathrm{state}} d)$ total FLOPs and $O(\log L)$ parallel span via a fused SRAM **parallel prefix scan**.

**`Mamba-2`** goes one step further by establishing **State-Space Duality (`SSD`)**. Restricting the diagonal transition per head to a scalar-times-identity contraction $\bar{\mathbf{A}}_t = a_t \mathbf{I}_{d_{\mathrm{state}}}$ with $a_t \in (0, 1)$ makes the unrolled selective SSM algebraically identical to causal masked linear attention:

$$
\mathbf{y} = \left(\mathbf{L} \odot \left(\mathbf{C}\mathbf{B}^\top\right)\right)\mathbf{x}, \qquad L_{t, s} = \begin{cases} \prod_{k=s+1}^{t} a_k & \text{if } t \ge s \\ 0 & \text{if } t < s \end{cases}
$$

Here $\mathbf{L} \in \mathbb{R}^{L \times L}$ is a **1-semiseparable** lower-triangular matrix whose off-diagonal sub-blocks all have rank at most $1$. Partitioning sequence length $L$ into contiguous blocks of $Q = 64$ tokens decomposes SSD into four vectorized stages:
1. **Intra-chunk parallel attention**: Evaluate causal masked products $(\mathbf{L}_{c,c} \odot (\mathbf{C}_c \mathbf{B}_c^\top))\mathbf{X}_c$ inside each length-$Q$ chunk via dense `BF16` Tensor Core `GEMM`s in fast on-chip SRAM.
2. **Chunk-state compression**: Accumulate each chunk's decayed input contribution into a compact boundary state $\mathbf{s}_c \in \mathbb{R}^{d_{\mathrm{state}} \times d_{\mathrm{head}}}$ via a second `GEMM`.
3. **Inter-chunk state recurrence**: Propagate $\mathbf{s}_c$ sequentially across the $L / Q$ coarse chunk boundaries—reducing sequential recurrence steps by $64\times$.
4. **State-to-output projection**: Project the incoming chunk boundary state onto every intra-chunk query $\mathbf{C}_c$ via a final `GEMM`.

Because over $95\%$ of arithmetic now lands on matrix-multiply Tensor Cores rather than scalar CUDA registers, `Mamba-2` runs $2\times\text{--}8\times$ faster than `Mamba-1` while scaling state capacity from $d_{\mathrm{state}} = 16$ to $64\text{--}128$ (forming the recurrent half of modern hybrid decoders in Chapter 12).

| Architectural Paradigm | Built-In Structural Prior | Training Parallelism & Compute | Inference State Footprint | Primary Frontier Role |
| :--- | :--- | :--- | :--- | :--- |
| **`ConvNeXt` (DW-Sep Conv)** | 2D translation equivariance & local $K \times K$ support | 100% spatial parallel; $O(H W C(K^2 + C))$ | Stateless ($O(1)$ per frame) | High-resolution vision stems, edge perception, perceptual VAE stages |
| **`LSTM` / `GRU`** | Nonlinear gated additive memory highway | Sequential $O(L)$ kernel launches; $O(L d^2)$ | $O(d)$ vector $(\mathbf{h}_t, \mathbf{c}_t)$ | Low-latency streaming edge DSP & legacy control loops |
| **`Mamba-2` (`SSD`)** | Input-selective ZOH decay ($1$-semiseparable mask $\mathbf{L}$) | Chunked Tensor Core `GEMM`s; $O(L d_{\mathrm{state}} d)$ | Constant $O(d_{\mathrm{state}} d)$ state | Interleaved $7{:}1$ / $3{:}1$ hybrid long-context LLMs (Chapter 12) |
| **`CLIP` / `SigLIP`** | Hyperspherical dual-modality metric invariance | Dense ViT/Text `GEMM`s; `SigLIP` avoids global softmax sync | Stateless embedding $\mathbf{z} \in \mathbb{S}^{d-1}$ | Zero-shot retrieval & VLM vision encoders (`PaliGemma`, `SigLIP-2`) |
| **`DINOv2` / `I-JEPA`** | Multi-crop / masked latent prediction without pixel loss | Asymmetric visible/context ViT + `EMA` teacher | Stateless patch latents | Frozen dense geometric vision & robotics world models (Chapter 21) |
| **Gaussian `VAE`** | Smooth reparameterized latent manifold $\mathcal{N}(\mathbf{0}, \mathbf{I})$ | Parallel encoder-decoder; $O(D_{\mathrm{in}} d)$ | Compact latent grid $\mathbf{z}$ | Perceptual latent compression for `DiT` diffusion & Flow Matching (Chapter 20) |

## 10.3 Self-Supervised Geometry: InfoNCE, SigLIP, MAE, and Latent Distillation

Deterministic pixel autoencoders ($\min \|\mathbf{x} - g_\theta(f_\phi(\mathbf{x}))\|_2^2$) squander representational capacity reconstructing high-frequency sensor noise rather than high-level semantics. **Contrastive self-supervised learning** bypasses pixel generation by pulling positive semantic pairs $(\mathbf{z}_i, \mathbf{z}_i^+)$ together on the $L_2$-normalized hypersphere ($\|\mathbf{z}\|_2 = 1$) while repelling $B - 1$ in-batch negatives under the temperature-scaled **InfoNCE** loss ($\tau > 0$):

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{B}\sum_{i=1}^{B} \ln \frac{\exp\!\left(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_i^+) / \tau\right)}{\sum_{k=1}^{B} \exp\!\left(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k^+) / \tau\right)}, \qquad \mathrm{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}
$$

Minimizing $\mathcal{L}_{\mathrm{InfoNCE}}$ maximizes a variational lower bound on mutual information, $I(\mathbf{z}; \mathbf{z}^+) \ge \ln B - \mathcal{L}_{\mathrm{InfoNCE}}$, simultaneously optimizing **positive alignment** and **hyperspherical uniformity** while a sharp temperature $\tau \in [0.01, 0.07]$ concentrates gradient magnitude on hard negatives. **`SimCLR`** generates positive pairs from stochastic image crops and color jitter through a shared backbone and nonlinear MLP projection head at global batch sizes $B \ge 4{,}096$. **`CLIP`** extends symmetric bidirectional `InfoNCE` across dual image and text Transformers $(f_{\mathrm{img}}, f_{\mathrm{txt}})$ trained on $400\text{M}+$ web image-caption pairs, unlocking zero-shot visual classification and multimodal alignment (Chapter 21).

Because `CLIP`'s softmax denominator couples every pair in the global batch, distributed training must execute cross-node `all_gather` collectives across tens of thousands of embeddings per step. **`SigLIP`** replaces batch-coupled softmax normalization with independent pairwise binary logistic losses across all $B^2$ image-text pairs ($y_{ik} = +1$ for $i = k$, else $-1$):

$$
\mathcal{L}_{\mathrm{SigLIP}} = -\frac{1}{B}\sum_{i=1}^{B} \sum_{k=1}^{B} \ln \sigma\!\left(y_{ik}\!\left(t\,\mathbf{z}_i^{\mathrm{img}\top}\mathbf{z}_k^{\mathrm{txt}} + b\right)\right)
$$

Initializing learnable bias $b \approx -10$ prevents the $B(B - 1)$ negative terms from overwhelming early gradients. Decoupling pairs allows chunked ring accumulation without global denominator synchronization and improves representation quality at moderate batch sizes ($4\text{k}\text{--}32\text{k}$), making `SigLIP` and `SigLIP-2` the standard vision backbones of modern VLMs (`PaliGemma`, `Gemma-3`).

Two complementary non-contrastive families dominate dense spatial vision tasks. **Masked Autoencoders (`MAE`)** mask $75\%$ of image patches, feed *only* the $25\%$ visible tokens through a deep ViT encoder ($3\times\text{--}4\times$ pretraining wall-clock speedup), and reconstruct normalized masked pixels with a shallow decoder, excelling when fine-tuned end-to-end on object detection or segmentation. **`DINOv2` and `I-JEPA`** eliminate pixel reconstruction altogether by predicting target representations directly in **abstract latent space** against an Exponential Moving Average (`EMA`) momentum teacher. `DINOv2` combines global multi-crop self-distillation with patch-level `iBOT` latent masking and Sinkhorn-Knopp batch centering to prevent representation collapse without negative samples, whereas `I-JEPA` predicts masked target-block embeddings from surrounding spatial context blocks—yielding frozen dense geometric features that transfer cleanly to depth estimation, segmentation, and world modeling (Chapter 21).

## 10.4 Latent Generative Models: VAE ELBO Derivation and Bridge to Diffusion

```mermaid
flowchart LR
    subgraph Contrastive["Contrastive Dual-Encoder (CLIP / SigLIP)"]
        VA["Input View or Image x_A"] --> EA["Encoder f"] --> ZA["L2-Normalized z_A"]
        VB["Positive View or Text x_B"] --> EB["Encoder g"] --> ZB["L2-Normalized z_B"]
        ZA <-->|"InfoNCE or Pairwise Sigmoid Alignment"| ZB
    end
    subgraph Generative["Variational Autoencoder (Reparameterized ELBO)"]
        XG["Observed Data x"] --> ENC["Encoder q_phi(z | x)"] --> PAR["Gaussian Params mu_phi, sigma_phi"]
        NOISE["Noise eps ~ N(0, I)"] --> TRICK["Pathwise z = mu + sigma * eps"]
        PAR --> TRICK
        TRICK --> DEC["Decoder p_theta(x | z)"] --> OUT["ELBO = E_q(ln p(x | z)) - KL(q || p)"]
    end
```

To synthesize novel high-dimensional observations rather than solely discriminative embeddings, latent variable models posit an isotropic prior $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ paired with a neural conditional likelihood $p_\theta(\mathbf{x} \mid \mathbf{z})$. Direct maximum likelihood is blocked because the marginal integral $\ln p_\theta(\mathbf{x}) = \ln \int p_\theta(\mathbf{x} \mid \mathbf{z})p(\mathbf{z})\,d\mathbf{z}$ and exact posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$ are analytically intractable. **Variational Autoencoders (VAEs)** introduce a tractable amortized inference network $q_\phi(\mathbf{z} \mid \mathbf{x})$ and decompose $\ln p_\theta(\mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\ln p_\theta(\mathbf{x})]$ via Bayes' identity $p_\theta(\mathbf{x}) = p_\theta(\mathbf{x}, \mathbf{z}) / p_\theta(\mathbf{z} \mid \mathbf{x})$:

$$
\begin{aligned}
\ln p_\theta(\mathbf{x}) &= \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\ln \left(\frac{p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \cdot \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})}\right)\right] \\
&= \underbrace{\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\ln p_\theta(\mathbf{x} \mid \mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z})\right)}_{\mathrm{ELBO}(\theta, \phi; \mathbf{x})} + D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p_\theta(\mathbf{z} \mid \mathbf{x})\right)
\end{aligned}
$$

Because $D_{\mathrm{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p_\theta(\mathbf{z} \mid \mathbf{x})) \ge 0$ unconditionally (Chapter 2), dropping this intractable posterior gap yields the **Evidence Lower Bound (ELBO)**:

$$
\ln p_\theta(\mathbf{x}) \ge \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\ln p_\theta(\mathbf{x} \mid \mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z})\right)
$$

Choosing a diagonal Gaussian variational family $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \mathrm{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))$ reduces the prior regularizer to the exact closed-form sum $D_{\mathrm{KL}}(q_\phi \parallel p) = -\frac{1}{2}\sum_{j=1}^{d} (1 + \ln \sigma_j^2 - \mu_j^2 - \sigma_j^2)$. Differentiating the reconstruction expectation $\mathbb{E}_{\mathbf{z} \sim q_\phi}[\ln p_\theta(\mathbf{x} \mid \mathbf{z})]$ with respect to encoder weights $\phi$, however, cannot push reverse-mode adjoints directly through a stochastic sampling operator. The **reparameterization trick** externalizes stochasticity into parameter-free noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:

$$
\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

converting $\mathbf{z}$ into a differentiable deterministic transformation of $(\boldsymbol{\mu}_\phi, \ln \boldsymbol{\sigma}_\phi^2)$ with low-variance pathwise gradients.

Where single-step Gaussian VAEs trade sample crispness for exact likelihood lower bounds, vanilla Generative Adversarial Networks ($\min_G \max_D \mathbb{E}_{p_{\mathrm{data}}}[\ln D(\mathbf{x})] + \mathbb{E}_{p(\mathbf{z})}[\ln(1 - D(G(\mathbf{z})))]$) implicitly minimize Jensen-Shannon divergence $D_{\mathrm{JS}}(p_{\mathrm{data}} \parallel p_G)$—which saturates locally to $\ln 2$ with zero generator gradient and severe mode collapse whenever real and generated samples lie on thin, disjoint manifolds. **`WGAN-GP`** repairs gradient flow by optimizing the Kantorovich-Rubinstein dual of the **Wasserstein-1 optimal transport** distance under a $1$-Lipschitz interpolant gradient penalty $\lambda \mathbb{E}_{\hat{\mathbf{x}}}[(\|\nabla_{\hat{\mathbf{x}}} f_\psi(\hat{\mathbf{x}})\|_2 - 1)^2]$, yet adversarial minimax games remain fragile at web scale. Modern visual and audio synthesis resolves both limitations by extending the VAE into a **$T$-step hierarchical Markov chain** of fixed forward Gaussian noise transitions $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{1 - \beta_t}\,\mathbf{x}_{t-1}, \beta_t \mathbf{I})$ paired with learned reverse denoising conditionals $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$: expanding the multi-step ELBO reduces directly to step-wise score/noise matching (**`DDPM`**) and, in the continuous-time ODE limit $T \to \infty$, **Rectified Flow Matching** (derived in Chapter 20, where continuous VAEs serve as the perceptual latent tokenizer).

Listing 10.1 implements temperature-clamped symmetric `InfoNCE`, distributed-friendly `SigLIP` pairwise sigmoid loss, and a numerically guarded `ReparameterizedVAE` that enforces consistent feature-sum / batch-mean reductions.

### Listing 10.1 — Symmetric InfoNCE, Pairwise SigLIP, and Reparameterized Gaussian VAE

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def clip_symmetric_infonce(z_img: Tensor, z_txt: Tensor, log_inv_temp: Tensor) -> Tensor:
    """Bidirectional InfoNCE contrastive loss over dual embeddings of shape (B, D)."""
    z_img = F.normalize(z_img, p=2, dim=-1)
    z_txt = F.normalize(z_txt, p=2, dim=-1)
    inv_tau = log_inv_temp.exp().clamp(max=100.0)  # Cap 1/tau <= 100 to prevent logit overflow
    logits = inv_tau * (z_img @ z_txt.T)
    targets = torch.arange(z_img.size(0), device=z_img.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def siglip_pairwise_loss(z_img: Tensor, z_txt: Tensor, log_temp: Tensor, bias: Tensor) -> Tensor:
    """Batch-decoupled pairwise sigmoid contrastive loss (SigLIP) over (B, D) embeddings."""
    z_img = F.normalize(z_img, p=2, dim=-1)
    z_txt = F.normalize(z_txt, p=2, dim=-1)
    bsz = z_img.size(0)
    labels = 2.0 * torch.eye(bsz, device=z_img.device, dtype=z_img.dtype) - 1.0
    logits = log_temp.exp() * (z_img @ z_txt.T) + bias
    return -F.logsigmoid(labels * logits).sum() / bsz


class ReparameterizedVAE(nn.Module):
    """Gaussian VAE with clamped log-variance, free-bits floor, and matched ELBO reductions."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.SiLU())
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.encoder(x)
        # Clamp log-variance so exp(logvar) cannot overflow BF16/FP32 during early transient spikes
        return self.to_mu(h), self.to_logvar(h).clamp(min=-10.0, max=10.0)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(logvar)

    def forward(self, x: Tensor, beta: float = 1.0, free_bits: float = 0.0) -> dict[str, Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)

        # Sum both reconstruction NLL and KL across features; average strictly across batch B
        recon_nll = 0.5 * (x_hat - x).pow(2).sum(dim=-1).mean()
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        if free_bits > 0.0:
            kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
        kl_div = kl_per_dim.sum(dim=-1).mean()

        loss = recon_nll + beta * kl_div
        return {"loss": loss, "recon_nll": recon_nll.detach(), "kl_div": kl_div.detach(), "z": z}


if __name__ == "__main__":
    torch.manual_seed(42)
    z_a = torch.randn(16, 64, requires_grad=True)
    z_b = z_a.detach() + 0.1 * torch.randn(16, 64)
    z_b.requires_grad_(True)
    loss_nce = clip_symmetric_infonce(z_a, z_b, torch.tensor(2.659))
    loss_sig = siglip_pairwise_loss(z_a, z_b, torch.tensor(2.302), torch.tensor(-10.0))
    assert torch.isfinite(loss_nce) and torch.isfinite(loss_sig)
    (loss_nce + loss_sig).backward()
    assert z_a.grad is not None and z_b.grad is not None

    vae = ReparameterizedVAE(input_dim=48, hidden_dim=64, latent_dim=8)
    out_vae = vae(torch.randn(12, 48), beta=1.0, free_bits=0.25)
    out_vae["loss"].backward()
    assert float(out_vae["kl_div"]) >= 8 * 0.25 - 1e-5
    assert vae.to_mu.weight.grad is not None and torch.isfinite(vae.to_mu.weight.grad).all()
```

> **Production Postmortem — Posterior Collapse in Autoregressive-Decoder VAEs and Batch-Size Collapse in Contrastive SSL:** During pretraining of a multimodal catalog embedder and a companion sequence-VAE attribute generator, both jobs reported smooth training-loss convergence yet failed downstream retrieval and latent-interpolation benchmarks completely. Inside the sequence-VAE job, pairing a high-capacity autoregressive decoder with a Gaussian latent bottleneck—compounded by calling `F.mse_loss(x_hat, x, reduction="mean")` on continuous reconstructions while summing $D_{\mathrm{KL}}$ over latent coordinates—inflated the relative KL penalty by a factor of $D_{\mathrm{input}}$ and drove $D_{\mathrm{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \parallel p(\mathbf{z})) \to 0.00$ within $400$ steps. The encoder collapsed unconditionally to the prior $q_\phi(\mathbf{z} \mid \mathbf{x}) \equiv \mathcal{N}(\mathbf{0}, \mathbf{I})$, turning the latent code into dead random noise while the autoregressive decoder modeled outputs entirely via teacher-forced token history; enforcing feature-summed log-likelihoods, cyclical $\beta$-annealing ($\beta: 0 \to 1$), and a free-bits floor of $\lambda_{\mathrm{fb}} = 0.25\text{ nats/dim}$ restored active latent mutual information. Meanwhile, across the $32$-GPU `InfoNCE` vision run, linear-probe accuracy stalled $14$ points below baseline because unsynchronized per-GPU `BatchNorm` leaked intra-worker crop statistics as a trivial shortcut while a custom `torch.distributed.all_gather` wrapper omitted splicing the local rank's autograd-tracked tensor back into the gathered buffer—detaching off-rank gradients and shrinking the effective contrastive batch from $4{,}096$ to $128$. Replacing `BatchNorm` with `LayerNorm` (or `SyncBatchNorm`) and switching to autograd-preserving collectives—or adopting batch-decoupled `SigLIP`—eliminated both failure modes permanently.

## Key Engineering Takeaways

1. **Factorize wide spatial kernels via depthwise-separable convolutions:** Separating spatial filtering from $1 \times 1$ channel mixing shrinks arithmetic cost by $\frac{1}{C_{\mathrm{out}}} + \frac{1}{K^2}$ ($\approx 43\times$ at $K = 7, C_{\mathrm{out}} = 384$), enabling `ConvNeXt`-scale receptive fields without dense quadratic pixel attention.
2. **Exploit associative linear recurrences and State-Space Duality (`SSD`):** Replacing nonlinear state transitions with input-selective ZOH dynamics (`Mamba`) and scalar-identity $1$-semiseparable dual masks (`Mamba-2`) delivers $O(L)$ training FLOPs on Tensor Cores alongside constant $O(d_{\mathrm{state}} d)$ inference state memory.
3. **Match self-supervised objectives to downstream geometry and cluster topology:** Deploy `SigLIP` pairwise logistic alignment to eliminate global `all_gather` softmax bottlenecks in multimodal encoders, and prefer latent self-distillation (`DINOv2`, `I-JEPA`) over pixel MSE whenever frozen dense spatial features are required.
4. **Audit reduction axes and KL floors in variational latents:** Always sum reconstruction negative log-likelihood and KL divergence across feature and latent dimensions before batch averaging, clamp log-variances against `BF16`/`FP32` exponential overflow, and monitor per-dimension active units ($D_{\mathrm{KL}, j} > 0.1\text{ nats}$) to catch posterior collapse immediately.

Convolutions and state-space models excel whenever observations inhabit regular pixel lattices or ordered one-dimensional timelines. Many critical engineering domains—payment-fraud topologies, molecular structures, protein pockets, and knowledge networks—possess no canonical grid or sequence order at all, motivating the permutation- and $E(3)$-equivariant graph neural architectures developed in Chapter 11.

## Exercises

**Exercise 10.1 (Receptive-Field Dilation and Depthwise-Separable Arithmetic):** Consider a four-layer dilated convolutional stack operating at constant spatial resolution $128 \times 128$ with channel width $C_{\mathrm{in}} = C_{\mathrm{out}} = 256$, kernel size $K = 3$, unit stride $S_l = 1$, and exponential dilations $D_l = 2^{l-1}$ for $l \in \{1, 2, 3, 4\}$. (a) Compute the exact zero-padding $P_l$ required at each layer to preserve $H_{\mathrm{out}} = W_{\mathrm{out}} = 128$, and derive the final receptive field $R_4$ in input pixels. (b) Calculate the total MACs across all four layers for standard $3 \times 3$ convolutions versus depthwise-separable ($3 \times 3$ depthwise + $1 \times 1$ pointwise) convolutions, verifying the exact speedup factor.

**Exercise 10.2 (Mamba-2 1-Semiseparable State-Space Duality):** Consider a single-channel selective SSM with scalar decay $a_t \in (0, 1)$, input projection $\mathbf{b}_t \in \mathbb{R}^{d_{\mathrm{state}}}$, readout $\mathbf{c}_t \in \mathbb{R}^{d_{\mathrm{state}}}$, initial state $\mathbf{h}_0 = \mathbf{0}$, state update $\mathbf{h}_t = a_t \mathbf{h}_{t-1} + \mathbf{b}_t x_t$, and output $y_t = \mathbf{c}_t^\top \mathbf{h}_t$ for $t = 1, \dots, L$. (a) Unroll the recurrence explicitly to prove $\mathbf{y} = (\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{x}$ where $L_{t,s} = \prod_{k=s+1}^{t} a_k$ for $t \ge s$ (with empty product $L_{t,t} = 1$) and $0$ for $t < s$. (b) Partition time indices at boundary $m$ ($1 \le m < L$) and prove that the entire strictly sub-diagonal block $\mathbf{L}_{m+1:L,\, 1:m}$ has matrix rank at most $1$, explaining how this rank-1 factorization allows `Mamba-2` to pass only a single $d_{\mathrm{state}}$-dimensional state vector between Tensor Core chunks.

**Exercise 10.3 (Closed-Form Diagonal Gaussian KL and Reduction-Mismatch Collapse):** Let $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$ on $\mathbb{R}^d$ and $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$. (a) Evaluate the continuous expectation $D_{\mathrm{KL}}(q_\phi \parallel p) = \int q_\phi(\mathbf{z} \mid \mathbf{x}) \ln \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p(\mathbf{z})}\,d\mathbf{z}$ from first principles to derive $D_{\mathrm{KL}}(q_\phi \parallel p) = -\frac{1}{2}\sum_{j=1}^{d} (1 + \ln \sigma_j^2 - \mu_j^2 - \sigma_j^2)$, and verify its unique global minimum over $(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$. (b) Suppose an engineer trains an image VAE on $64 \times 64 \times 3$ RGB patches ($D_{\mathrm{input}} = 12{,}288$) with unit-variance Gaussian observation likelihood $p_\theta(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\hat{\mathbf{x}}_\theta(\mathbf{z}), \mathbf{I}_{D_{\mathrm{input}}})$, using `0.5 * F.mse_loss(x_hat, x, reduction="mean")` plus feature-summed `kl_div` at nominal $\beta = 1.0$. Compute the implicit effective KL multiplier $\beta_{\mathrm{eff}}$ actually optimized relative to the true ELBO, and explain why $q_\phi$ collapses immediately to $\mathcal{N}(\mathbf{0}, \mathbf{I}_d)$.
