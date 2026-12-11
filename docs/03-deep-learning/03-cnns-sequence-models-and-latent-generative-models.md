# Chapter 3.3: CNNs, Sequence Models & Latent Generative Models

Unconstrained dense layers treat inputs as arbitrary flat vectors in $\mathbb{R}^d$, ignoring spatial locality, temporal causality, and underlying generative manifold structure.
Before and alongside the Transformer ([Part IV](../04-transformers-and-llms/README.md)), deep learning forged four enduring architectural paradigms: **convolutional networks** for translation-equivariant Euclidean grids, **gated recurrent and state-space models** for $O(L)$ causal sequences, **contrastive self-supervised encoders** for label-free representation geometry, and **variational/adversarial latent variable models** for tractable generative modeling.

---

## 1. Convolutional Architectures & Spatial Inductive Biases

### Translation Equivariance & Discrete Cross-Correlation

Given a 2D multi-channel tensor $\mathbf{X} \in \mathbb{R}^{C_{\mathrm{in}} \times H_{\mathrm{in}} \times W_{\mathrm{in}}}$ and filter bank $\mathbf{W} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K \times K}$, a 2D convolutional layer evaluates discrete cross-correlation with stride $S$, dilation $D$, and zero-padding $P$:

$$
Y_{o, u, v} = b_o + \sum_{c=1}^{C_{\mathrm{in}}} \sum_{p=0}^{K-1} \sum_{q=0}^{K-1} W_{o, c, p, q} \, X_{c,\, u S + p D - P,\, v S + q D - P}
$$

Enforcing **local connectivity** ($K \ll H_{\mathrm{in}}$) and **spatial weight sharing** ($W_{o,c,p,q}$ independent of $(u, v)$) makes unit-stride convolution commute with the 2D spatial shift operator $[T_{\Delta}\mathbf{X}]_{c, u, v} = X_{c, u - \Delta_u, v - \Delta_v}$:

$$
\mathrm{Conv}\!\left(T_{\Delta}\mathbf{X}; \mathbf{W}\right) = T_{\Delta}\mathrm{Conv}\!\left(\mathbf{X}; \mathbf{W}\right)
$$

This **translation equivariance** reduces parameter complexity from $O(H^2 W^2 C_{\mathrm{in}} C_{\mathrm{out}})$ to $O(K^2 C_{\mathrm{in}} C_{\mathrm{out}})$ while transferring local edge/texture detectors identically across the visual field.
Note that strided downsampling ($S > 1$) breaks exact sub-grid shift equivariance unless preceded by anti-aliasing low-pass blur filters.

### Output Spatial Arithmetic & Receptive Field Recurrence

For input dimension $H_{\mathrm{in}}$ (and identically for $W_{\mathrm{in}}$), the output spatial resolution equals:

$$
H_{\mathrm{out}} = \left\lfloor \frac{H_{\mathrm{in}} + 2P - D(K - 1) - 1}{S} \right\rfloor + 1
$$

Choosing $P = \frac{D(K - 1)}{2}$ for $S = 1$ and odd $K$ yields $H_{\mathrm{out}} = H_{\mathrm{in}}$.
Across an $L$-layer stack, let $J_l = \prod_{m=1}^{l} S_m$ denote cumulative stride at layer $l$ ($J_0 = 1$) and $R_l$ denote the **effective receptive field** width in input pixels ($R_0 = 1$).
Adding layer $l$ expands the receptive field by its dilated kernel span $D_l(K_l - 1)$ projected onto input pixel spacing $J_{l-1}$:

$$
R_l = R_{l-1} + D_l (K_l - 1) J_{l-1} = 1 + \sum_{m=1}^{l} D_m (K_m - 1) \prod_{i=1}^{m-1} S_i
$$

* **Small-kernel factorization**: Two stacked $3 \times 3$ unit-stride layers achieve $R_2 = 1 + 2 + 2 = 5$ using $2(9 C^2) = 18 C^2$ weights and two nonlinearities, outperforming one $5 \times 5$ layer ($25 C^2$ weights, one nonlinearity).
* **Exponential dilated receptive fields**: Setting $S_l = 1$ and $D_l = 2^{l-1}$ expands $R_L = 1 + (K - 1)(2^L - 1)$ **exponentially** in depth while preserving full spatial resolution ($H_{\mathrm{out}} = H_{\mathrm{in}}$) for dense segmentation and waveform synthesis.

### Depthwise-Separable Convolutions & Modern ConvNets (`ResNet` $\to$ `ConvNeXt`)

Standard $K \times K$ convolution mixes spatial neighborhoods and channels simultaneously at a cost of $H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}} C_{\mathrm{out}}$ multiply-accumulates (MACs).
**Depthwise-separable convolution** factorizes this tensor contraction into:
1. **$K \times K$ Depthwise Convolution** (`groups = C_in`): applies one spatial filter per input channel ($H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}}$ MACs).
2. **$1 \times 1$ Pointwise Convolution**: linearly mixes channels at each spatial coordinate ($H_{\mathrm{out}} W_{\mathrm{out}} C_{\mathrm{in}} C_{\mathrm{out}}$ MACs).

Taking the exact ratio of floating-point work yields:

$$
\frac{\mathrm{FLOPs}_{\mathrm{DW\text{-}Sep}}}{\mathrm{FLOPs}_{\mathrm{Standard}}} = \frac{H_{\mathrm{out}} W_{\mathrm{out}} C_{\mathrm{in}}\left(K^2 + C_{\mathrm{out}}\right)}{H_{\mathrm{out}} W_{\mathrm{out}} K^2 C_{\mathrm{in}} C_{\mathrm{out}}} = \frac{1}{C_{\mathrm{out}}} + \frac{1}{K^2}
$$

For $K = 3, C_{\mathrm{out}} \gg 9$, compute drops by **$\sim 9\times$**; for $K = 7$, compute drops by **$\sim 45\times$**!
**ConvNeXt** leveraged this $1/K^2$ scaling to modernize `ResNet` using Vision Transformer design principles: a $4 \times 4$ stride-$4$ patchify stem, inverted bottleneck blocks ($C \to 4C \to C$) led by large **$7 \times 7$ depthwise convolutions**, `GELU` activations, a single `LayerNorm` per block, and dedicated $2 \times 2$ stride-$2$ downsampling layers—matching Swin Transformers in accuracy with pure translation-equivariant ConvNet efficiency.

---

## 2. Sequence Models Before & Alongside Attention

### Vanilla RNN BPTT Decay, LSTM Cell Highways & GRU

A vanilla RNN updates $\mathbf{h}_t = \tanh(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{b})$.
Under **Backpropagation Through Time (BPTT)** across $T - \tau$ steps, the temporal sensitivity chains $T - \tau$ non-commutative recurrent Jacobians in strictly descending temporal order (with column-gradient VJP $\left(\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau}\right)^\top \nabla_{\mathbf{h}_T}\mathcal{L} = \mathbf{J}_{\tau+1}^\top \mathbf{J}_{\tau+2}^\top \cdots \mathbf{J}_T^\top \nabla_{\mathbf{h}_T}\mathcal{L}$):

$$
\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau} = \mathbf{J}_T \mathbf{J}_{T-1} \cdots \mathbf{J}_{\tau+1}, \qquad \mathbf{J}_k = \mathrm{diag}\!\left(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k\right)\mathbf{W}_{hh}
$$

Because $\|\mathrm{diag}(\mathbf{1} - \mathbf{h}_k \odot \mathbf{h}_k)\|_2 \le 1$, submultiplicativity yields $\left\|\frac{\partial \mathbf{h}_T}{\partial \mathbf{h}_\tau}\right\|_2 \le \left(\sigma_{\max}(\mathbf{W}_{hh})\right)^{T-\tau}$: hence $\sigma_{\max}(\mathbf{W}_{hh}) < 1$ is *sufficient* to force **exponential gradient vanishing** over $20\text{--}50$ steps, whereas $\sigma_{\max}(\mathbf{W}_{hh}) > 1$ is a *necessary* (though not sufficient) condition for **gradient explosion** along unsaturated trajectories ($\mathbf{h}_k \approx \mathbf{0}$) aligned with the expanding singular directions of $\mathbf{W}_{hh}$.

**LSTM (Long Short-Term Memory)** introduces an explicit **additive cell state highway** $\mathbf{c}_t$ controlled by sigmoidal forget ($\mathbf{f}_t$), input ($\mathbf{i}_t$), and output ($\mathbf{o}_t$) gates over $\mathbf{u}_t = [\mathbf{h}_{t-1}; \mathbf{x}_t]$:

$$
\mathbf{f}_t = \sigma(\mathbf{W}_f \mathbf{u}_t + \mathbf{b}_f), \quad \mathbf{i}_t = \sigma(\mathbf{W}_i \mathbf{u}_t + \mathbf{b}_i), \quad \mathbf{o}_t = \sigma(\mathbf{W}_o \mathbf{u}_t + \mathbf{b}_o), \quad \tilde{\mathbf{c}}_t = \tanh(\mathbf{W}_c \mathbf{u}_t + \mathbf{b}_c)
$$

$$
\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \qquad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t)
$$

Because $\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \mathrm{diag}(\mathbf{f}_t) + \text{gate terms}$, initializing forget bias $\mathbf{b}_f = +\mathbf{1}$ keeps $\mathbf{f}_t \approx \mathbf{1}$ early in training, creating an unattenuated **Constant Error Carousel** across hundreds of steps.
**GRU** merges $\mathbf{c}_t$ and $\mathbf{h}_t$ using reset gate $\mathbf{r}_t$ and coupled interpolation gate $\mathbf{z}_t$: $\mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$.
However, because $\mathbf{f}_t, \mathbf{z}_t, \tilde{\mathbf{c}}_t$ depend nonlinearly on $\mathbf{h}_{t-1}$, training requires $O(L)$ sequential kernel launches that underutilize modern GPUs.

### Structured, Selective & Dual State-Space Models (`S4` / `Mamba` / `Mamba-2`)

**State-Space Models (SSMs)** remove the nonlinear transition on $\mathbf{h}_{t-1} \in \mathbb{R}^{d_{\mathrm{state}}}$, discretizing continuous linear dynamics $\dot{\mathbf{h}}(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}_t x(t),\, y(t) = \mathbf{C}_t^\top \mathbf{h}(t)$ under **Zero-Order Hold (ZOH)** with step size $\Delta_t > 0$:

$$
\bar{\mathbf{A}}_t = \exp(\Delta_t \mathbf{A}), \qquad \bar{\mathbf{B}}_t = (\Delta_t \mathbf{A})^{-1}\!\left(\exp(\Delta_t \mathbf{A}) - \mathbf{I}\right)\Delta_t \mathbf{B}_t \approx \Delta_t \mathbf{B}_t
$$

$$
\mathbf{h}_t = \bar{\mathbf{A}}_t \mathbf{h}_{t-1} + \bar{\mathbf{B}}_t x_t, \qquad y_t = \mathbf{C}_t^\top \mathbf{h}_t
$$

* **S4 (Linear Time-Invariant SSM)**: Fixes $(\Delta, \mathbf{A}, \mathbf{B}, \mathbf{C})$ across time (with HiPPO structured state matrix $\mathbf{A}$ for orthogonal polynomial history projection), enabling **$O(L \log L)$ parallel FFT convolution** during training and **$O(1)$ per-step recurrence** at inference—but constant transitions cannot perform content-dependent token selection or reset memory on boundaries.
* **Mamba (Selective SSM)**: Makes $\Delta_t = \mathrm{softplus}(\mathbf{W}_\Delta \mathbf{x}_t)$, $\mathbf{B}_t = \mathbf{W}_B \mathbf{x}_t$, and $\mathbf{C}_t = \mathbf{W}_C \mathbf{x}_t$ input-dependent functions of token $\mathbf{x}_t$ over diagonal $\mathbf{A}$ (using the first-order Euler input approximation $\bar{\mathbf{B}}_t \approx \Delta_t \mathbf{B}_t$).
  Large $\Delta_t$ writes current input $\mathbf{x}_t$ while decaying stale history; $\Delta_t \to 0$ yields $\bar{\mathbf{A}}_t \to \mathbf{I}$, preserving long-term memory unchanged.
  Although input dependence breaks FFT convolution, first-order linear composition $(a_2, b_2) \circ (a_1, b_1) = (a_2 a_1, a_2 b_1 + b_2)$ is strictly **associative**, enabling a fused SRAM **parallel prefix scan** in **$O(L d_{\mathrm{state}} d)$ total FLOPs** and $O(\log L)$ parallel depth with constant $O(d_{\mathrm{state}} d)$ inference memory.
* **Mamba-2 & State-Space Duality (SSD)**: Restricting the diagonal transition to a scalar-times-identity decay $\bar{\mathbf{A}}_t = a_t \mathbf{I}_{d_{\mathrm{state}}}$ ($a_t \in (0, 1)$) establishes an exact algebraic **State-Space Duality** between selective SSM recurrence and causal masked linear attention $\mathbf{y} = (\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{x}$, where $L_{t,s} = \prod_{k=s+1}^{t} a_k$ ($t \ge s$) forms a **1-semiseparable** lower-triangular matrix. Partitioning sequence length $L$ into blocks of length $Q$ reduces SSD to intra-chunk `BF16` **Tensor Core matrix multiplications** coupled with lightweight inter-chunk state passing—running $2\times\text{--}8\times$ faster than `Mamba-1`'s register scan while scaling state capacity to $d_{\mathrm{state}} = 64\text{--}128$.

---

## 3. Self-Supervised & Contrastive Representation Learning

Pixel-level deterministic autoencoders ($\min \|\mathbf{x} - g_\theta(f_\phi(\mathbf{x}))\|_2^2$) waste representational capacity modeling high-frequency texture noise.
**Contrastive learning** maps positive semantic pairs $(\mathbf{z}_i, \mathbf{z}_i^+)$ onto nearby points on the unit hypersphere ($\|\mathbf{z}\|_2 = 1$) while repelling $B - 1$ negatives via the **InfoNCE** objective with temperature $\tau > 0$:

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\frac{1}{B}\sum_{i=1}^{B} \log \frac{\exp\!\left(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_i^+) / \tau\right)}{\sum_{k=1}^{B} \exp\!\left(\mathrm{sim}(\mathbf{z}_i, \mathbf{z}_k^+) / \tau\right)}, \qquad \mathrm{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}
$$

Minimizing $\mathcal{L}_{\mathrm{InfoNCE}}$ maximizes a variational lower bound on mutual information $I(\mathbf{z}; \mathbf{z}^+) \ge \log B - \mathcal{L}_{\mathrm{InfoNCE}}$, jointly optimizing **positive alignment** and **hyperspherical uniformity** ($\tau \in [0.01, 0.07]$ concentrates gradient weight on hard negatives):
* **SimCLR**: Generates positive image views via stochastic augmentations (crop + color distortion) through a shared backbone + nonlinear MLP projection head at large global batch sizes ($B \ge 4096$).
* **CLIP**: Aligns separate image and text Transformers $(f_{\mathrm{img}}, f_{\mathrm{txt}})$ via symmetric image-to-text and text-to-image InfoNCE over $400\text{M}+$ web image-caption pairs, unlocking zero-shot visual classification and VLM vision encoders.
* **SigLIP (Pairwise Sigmoid Contrastive Loss)**: Replaces `CLIP`'s batch-coupled softmax normalization with independent pairwise binary logistic classification over every pair $(i, k)$ ($y_{ik} = +1$ if $i = k$, else $-1$): $\mathcal{L}_{\mathrm{SigLIP}} = -\frac{1}{B}\sum_{i=1}^B \sum_{k=1}^B \log \sigma\!\left(y_{ik}(t\,\mathbf{z}_i^{\mathrm{img}\top}\mathbf{z}_k^{\mathrm{txt}} + b)\right)$ with learnable temperature $t > 0$ and negative bias initialization $b \approx -10$. Decoupling pairs eliminates the global cross-node `all_gather` softmax denominator bottleneck, improving accuracy at moderate batch sizes ($4\text{k}\text{--}32\text{k}$) and powering modern VLM vision backbones (`PaliGemma`, `SigLIP-2`).
* **Masked Autoencoders (`MAE`)**: Masks a high fraction ($75\%$) of spatial image patches, processes *only* the $25\%$ unmasked visible tokens through a deep ViT encoder ($3\times\text{--}4\times$ wall-clock pretraining speedup), and reconstructs normalized masked pixel patches with a shallow decoder—excelling on dense downstream fine-tuning (detection and segmentation).
* **`DINOv2` & `I-JEPA` (Latent Self-Distillation Without Pixel Reconstruction)**: Eliminate pixel-level decoding entirely by predicting missing or augmented target representations directly in **abstract latent space** against an Exponential Moving Average (`EMA`) momentum teacher encoder. `DINOv2` pairs global multi-crop self-distillation with patch-level `iBOT` latent masking and Sinkhorn-Knopp centering (preventing collapse without negative samples), while `I-JEPA` predicts masked target-block embeddings from spatial context blocks—producing state-of-the-art frozen dense geometric features.

---

## 4. Latent Generative Models: VAE ELBO Derivation & Adversarial Transport

```mermaid
flowchart LR
    subgraph Contrastive["Contrastive Dual-Encoder (SimCLR / CLIP)"]
        VA["Input View / Image x_A"] --> EA["Encoder f"] --> ZA["L2-Normalized z_A"]
        VB["Positive View / Text x_B"] --> EB["Encoder g"] --> ZB["L2-Normalized z_B"]
        ZA <-->|"InfoNCE: Align Positives, Repel B-1 Negatives"| ZB
    end
    subgraph Generative["Variational Autoencoder (Reparameterized ELBO)"]
        XG["Input x"] --> ENC["q_phi(z | x)"] --> PAR["mu_phi(x), sigma_phi(x)"]
        NOISE["eps ~ N(0, I)"] --> TRICK["z = mu + sigma * eps"]
        PAR --> TRICK
        TRICK --> DEC["p_theta(x | z)"] --> OUT["E(log p(x | z)) - KL(q || p)"]
    end
```

### Variational Autoencoders (VAE): Full ELBO Derivation

Given latent variable prior $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and neural likelihood $p_\theta(\mathbf{x} \mid \mathbf{z})$, marginal log-likelihood $\log p_\theta(\mathbf{x}) = \log \int p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})\,d\mathbf{z}$ and exact posterior $p_\theta(\mathbf{z} \mid \mathbf{x})$ are intractable.
Introducing an amortized variational posterior $q_\phi(\mathbf{z} \mid \mathbf{x})$, expand $\log p_\theta(\mathbf{x}) = \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}[\log p_\theta(\mathbf{x})]$ using $p_\theta(\mathbf{x}) = \frac{p_\theta(\mathbf{x}, \mathbf{z})}{p_\theta(\mathbf{z} \mid \mathbf{x})}$:

$$
\begin{aligned}
\log p_\theta(\mathbf{x}) &= \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\log \left(\frac{p_\theta(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})}{q_\phi(\mathbf{z} \mid \mathbf{x})} \cdot \frac{q_\phi(\mathbf{z} \mid \mathbf{x})}{p_\theta(\mathbf{z} \mid \mathbf{x})}\right)\right] \\
&= \underbrace{\mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\log p_\theta(\mathbf{x} \mid \mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)}_{\mathrm{ELBO}(\theta, \phi; \mathbf{x})} + D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p_\theta(\mathbf{z} \mid \mathbf{x})\right)
\end{aligned}
$$

Since $D_{\mathrm{KL}}(q_\phi(\mathbf{z} \mid \mathbf{x}) \| p_\theta(\mathbf{z} \mid \mathbf{x})) \ge 0$ unconditionally, dropping this non-negative posterior gap yields the **Evidence Lower Bound (ELBO)**:

$$
\log p_\theta(\mathbf{x}) \ge \mathbb{E}_{q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\log p_\theta(\mathbf{x} \mid \mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)
$$

For diagonal Gaussian $q_\phi(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}(\boldsymbol{\mu}_\phi(\mathbf{x}), \mathrm{diag}(\boldsymbol{\sigma}_\phi^2(\mathbf{x})))$ against $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$, the KL divergence integrates in closed form to $D_{\mathrm{KL}} = -\frac{1}{2}\sum_{j=1}^d \left(1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$.

* **The Reparameterization Trick**: Differentiating $\mathbb{E}_{\mathbf{z} \sim q_\phi}[\log p_\theta(\mathbf{x} \mid \mathbf{z})]$ with respect to $\phi$ cannot pass VJP adjoints through a discrete random sampling op.
  Externalizing randomness into parameter-free auxiliary noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ expresses $\mathbf{z}$ deterministically:

$$
\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

yielding low-variance pathwise gradients directly into $\boldsymbol{\mu}_\phi$ and $\log \boldsymbol{\sigma}_\phi^2$.
* **Posterior Collapse**: High-capacity decoders can satisfy $D_{\mathrm{KL}}(q_\phi \| p) = 0$ early in training by ignoring $\mathbf{z}$ entirely ($q_\phi(\mathbf{z} \mid \mathbf{x}) \equiv \mathcal{N}(\mathbf{0}, \mathbf{I})$); prevent via cyclical $\beta$-annealing ($\beta: 0 \to 1$) and per-dimension free-bits KL floors.

### GAN Minimax vs. Wasserstein-1 (`WGAN-GP`) Optimal Transport

Vanilla GANs solve $\min_G \max_D \mathbb{E}_{p_{\mathrm{data}}}[\log D(\mathbf{x})] + \mathbb{E}_{p(\mathbf{z})}[\log(1 - D(G(\mathbf{z})))]$, which minimizes Jensen-Shannon divergence $D_{\mathrm{JS}}(p_{\mathrm{data}} \| p_G)$ under an optimal discriminator.
Because real and generated images occupy thin low-dimensional manifolds with disjoint support, $D^*$ separates them perfectly ($D(\mathbf{x}) \to 1, D(G(\mathbf{z})) \to 0$), causing $D_{\mathrm{JS}}$ to saturate to $\log 2$ with **zero generator gradient** and **mode collapse**.
**WGAN-GP** optimizes the Kantorovich-Rubinstein dual of the **Wasserstein-1 distance** $W_1(p_{\mathrm{data}}, p_G) = \sup_{\|f_\psi\|_L \le 1} \mathbb{E}_{p_{\mathrm{data}}}[f_\psi(\mathbf{x})] - \mathbb{E}_{p(\mathbf{z})}[f_\psi(G_\theta(\mathbf{z}))]$, enforcing $1$-Lipschitzness via a gradient penalty $\lambda \mathbb{E}_{\hat{\mathbf{x}}}[(\|\nabla_{\hat{\mathbf{x}}} f_\psi(\hat{\mathbf{x}})\|_2 - 1)^2]$ on random interpolants $\hat{\mathbf{x}} = \alpha\mathbf{x} + (1-\alpha)G_\theta(\mathbf{z})$ to supply smooth gradients everywhere.

### Bridge to Modern Generative Frontiers: Hierarchical Markov VAEs, Diffusion & Flow Matching

Single-step VAEs trade off sample sharpness against tractable Gaussian posteriors, whereas `WGAN-GP` requires delicate adversarial saddle-point balancing at web scale. Extending a single-layer Gaussian VAE into a **$T$-step hierarchical Markov chain** of fixed Gaussian forward noising transitions $q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) = \mathcal{N}(\sqrt{1 - \beta_t}\,\mathbf{x}_{t-1}, \beta_t \mathbf{I})$ (mapping data $\mathbf{x}_0$ smoothly to isotropic noise $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$) paired with learned reverse Gaussian denoising conditionals $p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t)$ decomposes the multi-step variational ELBO directly into step-wise score/noise matching—yielding **Denoising Diffusion Probabilistic Models (`DDPM`)** and, in the continuous-time deterministic ODE transport limit $T \to \infty$, **Continuous Flow Matching** (developed from first principles in [Chapter 6.1](../06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md)).

---

## 5. Reference Implementation: Symmetric InfoNCE & Reparameterized VAE ELBO

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def clip_symmetric_infonce(z_img: Tensor, z_txt: Tensor, log_inv_temp: Tensor) -> Tensor:
    """Bidirectional InfoNCE contrastive loss over L2-normalized dual embeddings (B, D)."""
    z_img = F.normalize(z_img, p=2, dim=-1)
    z_txt = F.normalize(z_txt, p=2, dim=-1)
    inv_tau = log_inv_temp.exp().clamp(max=100.0)  # Cap 1/tau <= 100 for softmax stability
    logits = inv_tau * (z_img @ z_txt.T)
    targets = torch.arange(z_img.size(0), device=z_img.device)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


class ReparameterizedVAE(nn.Module):
    """Gaussian Variational Autoencoder with clamped log-variance and properly reduced beta-ELBO."""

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
        # Clamp logvar so exp(logvar) cannot overflow FP32/BF16 during early transient spikes
        return self.to_mu(h), self.to_logvar(h).clamp(min=-10.0, max=10.0)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x: Tensor, beta: float = 1.0, free_bits: float = 0.0) -> dict[str, Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)

        # Sum both log-likelihood and KL across feature dimensions; average strictly across batch B
        recon_nll = 0.5 * (x_hat - x).pow(2).sum(dim=-1).mean()
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        if free_bits > 0.0:
            kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
        kl_div = kl_per_dim.sum(dim=-1).mean()

        loss = recon_nll + beta * kl_div
        return {"loss": loss, "recon_nll": recon_nll.detach(), "kl_div": kl_div.detach(), "z": z}
```

---

## 6. Failure Modes & Production Pitfalls

* **Transposed-Convolution Checkerboard Artifacts**: `ConvTranspose2d` with kernel size $K$ indivisible by stride $S$ (e.g., $K=3, S=2$) creates uneven overlap grids across neighboring pixels; prefer `F.interpolate(..., scale_factor=2)` followed by a stride-$1$ $3 \times 3$ convolution.
* **Intra-GPU `BatchNorm` Leakage in Contrastive Encoders**: Running unsynchronized `BatchNorm` inside `SimCLR` lets the model cheat via local batch statistics without learning semantic invariances, and distributed `all_gather` of negative embeddings that accidentally calls `.detach()` on the local rank zeroes all contrastive gradients!
* **VAE Feature-Mean vs. Latent-Sum Reduction Mismatch**: Using `F.mse_loss(x_hat, x, reduction="mean")` divides reconstruction NLL by $D_{\mathrm{input}}$ while summing KL over $d_{\mathrm{latent}}$, over-weighting KL by $D_{\mathrm{input}}\times$ and causing instant **posterior collapse** ($D_{\mathrm{KL}} \to 0$).

---

**Navigation**: Previous: [3.2 Normalization, Regularization & Stability](./02-normalization-regularization-and-training-stability.md) | Part Index: [Deep Learning](../03-deep-learning/README.md) | Next: [3.4 Graph Neural Networks & Geometric Deep Learning](./04-graph-neural-networks-and-geometric-dl.md)
