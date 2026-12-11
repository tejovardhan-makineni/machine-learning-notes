# Appendix A: Mathematical Identities, Asymptotic Complexity, and Hardware Sizing Reference

This consolidated reference compiles the canonical objective functions, exact analytical gradients, divergence and calibration identities, asymptotic time and space complexity bounds, and GPU memory, FLOP, and bandwidth sizing formulas derived across Chapters 1 through 22.

---

## 1. Core Objective Functions, Divergences, and Analytical Gradients

### Regression, Classification, Calibration, and Conformal Coverage (`[Ch. 1]`, `[Ch. 2]`, `[Ch. 4]`, `[Ch. 7]`)

- **Mean Squared Error (`MSE` — Gaussian Maximum Likelihood, `[Ch. 4]`):** Quadratic residual penalty whose Bayes-optimal predictor converges to $\mathbb{E}[Y \mid X]$.

$$
\mathcal{L}_{\mathrm{MSE}}(y, \hat{y}) = \frac{1}{2}(\hat{y} - y)^2, \qquad \frac{\partial \mathcal{L}_{\mathrm{MSE}}}{\partial \hat{y}} = \hat{y} - y
$$

- **Huber Loss (Outlier-Robust Regression, Threshold $\delta > 0$, Residual $r = \hat{y} - y$, `[Ch. 4]`):** Transitions smoothly from quadratic $L_2$ curvature for $|r| \le \delta$ to linear $L_1$ tails, bounding per-example gradient magnitude to $\delta$.

$$
\mathcal{L}_{\delta}(r) = \begin{cases} \frac{1}{2}r^2 & \text{if } |r| \le \delta \\ \delta\left(|r| - \frac{1}{2}\delta\right) & \text{if } |r| > \delta \end{cases}, \qquad \frac{\partial \mathcal{L}_{\delta}}{\partial \hat{y}} = \mathrm{clip}(r,\, -\delta,\, +\delta)
$$

- **Numerically Stable Binary Cross-Entropy (Pre-Sigmoid Logit $z \in \mathbb{R}$, Target $y \in \{0, 1\}$, $\sigma(z) = (1 + e^{-z})^{-1}$, `[Ch. 1]`, `[Ch. 2]`):** Evaluates directly on raw logits to prevent `exp` overflow when $|z| \gg 80$ in `FP16` or `BF16`.

$$
\mathcal{L}_{\mathrm{BCE}}(y, z) = \max(z, 0) - y z + \ln\!\left(1 + e^{-|z|}\right), \qquad \frac{\partial \mathcal{L}_{\mathrm{BCE}}}{\partial z} = \sigma(z) - y
$$

- **Multiclass Softmax Cross-Entropy (`Log-Sum-Exp` Invariant, Logits $\mathbf{z} \in \mathbb{R}^C$, Target $\mathbf{y}$, $p_c = e^{z_c} / \sum_{j=1}^C e^{z_j}$, `[Ch. 1]`, `[Ch. 2]`):** Shifting by $z_{\max} = \max_j z_j$ prevents IEEE-754 overflow and underflow while collapsing the logit Jacobian contraction cleanly to $\mathbf{p} - \mathbf{y}$.

$$
\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathbf{z}) = \ln \sum_{j=1}^{C} e^{z_j - z_{\max}} + z_{\max} - \sum_{c=1}^{C} y_c z_c, \qquad \nabla_{\mathbf{z}} \mathcal{L}_{\mathrm{CE}} = \mathbf{p} - \mathbf{y}
$$

- **Brier Score, Expected Calibration Error (`ECE`), and Split Conformal Quantile (`[Ch. 7]`):** Proper scoring, $M$-bin reliability, and finite-sample distribution-free coverage ($\mathbb{P}(Y_{n+1} \in \hat{\mathcal{C}}(X_{n+1})) \ge 1 - \alpha$ over $n_{\mathrm{cal}}$ exchangeable nonconformity scores $\{s_i\}$).

$$
\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \mathrm{ECE} = \sum_{m=1}^{M} \frac{|I_m|}{N}\,\Big|\mathrm{acc}(I_m) - \mathrm{conf}(I_m)\Big|, \qquad \hat{q}_{1-\alpha} = s_{\left(\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil\right)}
$$

### Contrastive, Generative Flow, and Statistical Drift Identities (`[Ch. 2]`, `[Ch. 10]`, `[Ch. 15]`, `[Ch. 20]`–`[Ch. 22]`)

- **Forward vs. Reverse Kullback-Leibler Divergence Asymmetry (`[Ch. 2]`, `[Ch. 14]`):**
  - *Forward KL* $D_{\mathrm{KL}}(P \,\|\, Q_\theta) = \mathbb{E}_{x \sim P}[\ln(P(x)/Q_\theta(x))]$ is **mean-seeking / mass-covering** (penalizing $Q_\theta(x) \to 0$ wherever $P(x) > 0$; equivalent to standard MLE and SFT cross-entropy).
  - *Reverse KL* $D_{\mathrm{KL}}(Q_\theta \,\|\, P) = \mathbb{E}_{x \sim Q_\theta}[\ln(Q_\theta(x)/P(x))]$ is **mode-seeking / zero-forcing** (concentrating $Q_\theta$ onto high-density modes of $P$; governs RLHF and `GRPO` policy regularization).
- **`InfoNCE` & Pairwise `SigLIP` Contrastive Losses (`[Ch. 10]`, `[Ch. 15]`, `[Ch. 21]`):** `InfoNCE` maximizes a mutual-information lower bound $\le \ln(K + 1)$ over query $q$, positive $k^+$, and $K$ negatives at temperature $\tau$; `SigLIP` replaces global softmax synchronization with $B^2$ pairwise logistic terms ($z_{ij} \in \{+1, -1\}$, $b_0 \approx -10$).

$$
\mathcal{L}_{\mathrm{InfoNCE}} = -\ln \frac{\exp(\mathrm{sim}(q, k^+) / \tau)}{\exp(\mathrm{sim}(q, k^+) / \tau) + \sum_{j=1}^{K} \exp(\mathrm{sim}(q, k_j^-) / \tau)}, \qquad \mathcal{L}_{\mathrm{SigLIP}} = \frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{B}\ln\!\left(1 + e^{-z_{ij}(t\,\mathbf{u}_i^\top\mathbf{v}_j + b)}\right)
$$

- **Variational Autoencoder (`VAE`) Negative `ELBO` (`[Ch. 10]`):** Balances expected log-likelihood against posterior-to-prior KL divergence under reparameterization $\mathbf{z} = \boldsymbol{\mu}_\phi(\mathbf{x}) + \boldsymbol{\sigma}_\phi(\mathbf{x}) \odot \boldsymbol{\epsilon}$.

$$
\mathcal{L}_{\mathrm{ELBO}}(\mathbf{x}; \theta, \phi) = -\mathbb{E}_{\mathbf{z} \sim q_\phi(\mathbf{z} \mid \mathbf{x})}\!\left[\ln p_\theta(\mathbf{x} \mid \mathbf{z})\right] + D_{\mathrm{KL}}\!\left(q_\phi(\mathbf{z} \mid \mathbf{x}) \,\|\, p(\mathbf{z})\right)
$$

- **Conditional Flow Matching & Rectified Flow Velocity Objective (`[Ch. 20]`, `[Ch. 21]`):** Regresses conditional chord velocity along $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ ($\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, $\mathbf{x}_1 \sim p_{\mathrm{data}}$), converging to marginal field $\mathbf{v}^*(\mathbf{x}_t, t) = \mathbb{E}[\mathbf{x}_1 - \mathbf{x}_0 \mid \mathbf{x}_t]$ (straightened for $1\text{–}4$ Euler steps via OT coupling or `Reflow`).

$$
\mathcal{L}_{\mathrm{CFM}}(\theta) = \mathbb{E}_{t,\, (\mathbf{x}_0, \mathbf{x}_1) \sim \pi}\!\left[\|\mathbf{v}_\theta(\mathbf{x}_t, t) - (\mathbf{x}_1 - \mathbf{x}_0)\|_2^2\right]
$$

- **Population Stability Index (`PSI`) and Unbiased Kernel `MMD^2` (`[Ch. 22]`):** Univariate deduplicated quantile drift (`< 0.10` stable, `0.10–0.25` moderate, `> 0.25` severe) and high-dimensional RBF embedding drift.

$$
\mathrm{PSI}(p, q) = \sum_{i=1}^{M} (p_i - q_i)\ln\!\left(\frac{p_i}{q_i}\right), \qquad \widehat{\mathrm{MMD}}^2_u = \frac{1}{m(m-1)}\sum_{i \neq i'} k(\mathbf{x}_i, \mathbf{x}_{i'}) + \frac{1}{n(n-1)}\sum_{j \neq j'} k(\mathbf{y}_j, \mathbf{y}_{j'}) - \frac{2}{mn}\sum_{i,j} k(\mathbf{x}_i, \mathbf{y}_j)
$$

- **Indicator-Guarded Reciprocal Rank Fusion (`RRF`), `RVQ` Bitrate, and `JEPA` Effective Rank (`[Ch. 15]`, `[Ch. 21]`, `[Ch. 22]`):** Hybrid rank fusion across retriever lists $\{\mathcal{R}_r\}$, hierarchical neural audio bitrate ($N_q$ codebooks of size $N_c$ at frame rate $f_s$), and normalized singular-value entropy ($p_i = \sigma_i / \sum_j \sigma_j$) diagnosing latent collapse.

$$
\mathrm{RRF}(d) = \sum_{r} \frac{\mathbb{I}[d \in \mathcal{R}_r]}{60 + \mathrm{rank}_r(d)}, \qquad R_{\mathrm{RVQ}} = f_s \cdot N_q \cdot \log_2 N_c, \qquad \mathrm{erank}(\mathbf{Z}) = \exp\!\left(-\sum_{i} p_i \ln p_i\right)
$$

### Post-Training Alignment, Verifiable-Reward RL, and Agent Reliability (`[Ch. 14]`, `[Ch. 18]`, `[Ch. 19]`)

- **Bradley-Terry Reward Model & Direct Preference Optimization (`DPO`, `[Ch. 14]`):** Reparameterizes optimal KL-regularized policy reward $\hat{r}_\theta(x, y) = \beta \ln \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$ directly over preference pairs $(y_w \succ y_l)$ without an auxiliary critic.

$$
\mathcal{L}_{\mathrm{BT}}(\psi) = -\mathbb{E}\!\left[\ln \sigma\!\left(r_\psi(x, y_w) - r_\psi(x, y_l)\right)\right], \qquad \mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

- **Group Relative Policy Optimization (`GRPO` / `Dr. GRPO` / `DAPO`, `[Ch. 14]`):** Samples $G$ rollouts $\{o_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid q)$, z-scores verifiable rewards $\hat{A}_{i,t} = \frac{R_i - \mathrm{mean}(\mathbf{R})}{\mathrm{std}(\mathbf{R}) + \epsilon_{\mathrm{std}}}$ (variance floor $\epsilon_{\mathrm{std}} = 10^{-6}$, distinct from ratio clip bound $\varepsilon_{\mathrm{clip}} \approx 0.2$; `DAPO` normalizes globally by $\sum_{i=1}^G |o_i|$ to eliminate length bias) over token ratios $\rho_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t} \mid q, o_{i,<t})}$:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \mathbb{E}_{q,\, \{o_i\}_{i=1}^{G}}\!\left[\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left(\min\!\left(\rho_{i,t}(\theta)\hat{A}_{i,t},\; \mathrm{clip}\!\left(\rho_{i,t}(\theta),\, 1 - \varepsilon_{\mathrm{clip}},\, 1 + \varepsilon_{\mathrm{clip}}\right)\hat{A}_{i,t}\right) - \beta D_{\mathrm{KL}, i, t}(\pi_\theta \,\|\, \pi_{\mathrm{ref}})\right)\right]
$$

- **Markov Retry Reliability and Verifier-Leakage Ceiling (`[Ch. 18]`):** Single-module effective accuracy across up to $R \ge 1$ isolated attempts with base accuracy $p$, verifier false-positive leakage $\epsilon_v \in [0, 1]$ on defective outputs, and zero false negatives ($\epsilon_{\mathrm{FN}} = 0$; under $\epsilon_{\mathrm{FN}} > 0$, the asymptotic ceiling generalizes to $\frac{p(1 - \epsilon_{\mathrm{FN}})}{p(1 - \epsilon_{\mathrm{FN}}) + (1 - p)\epsilon_v}$):

$$
p_{\mathrm{eff}}(R) = p\,\frac{1 - \left[(1 - p)(1 - \epsilon_v)\right]^R}{1 - (1 - p)(1 - \epsilon_v)} \;\xrightarrow{R \to \infty}\; \frac{p}{p + (1 - p)\epsilon_v}
$$

- **Unbiased Discovery `pass@k`, All-Trial Consistency `pass^k`, and Rogan-Gladen Judge Correction (`[Ch. 19]`):** Given $c$ successes across $n$ independent trials ($1 \le k \le n$), and given an LLM judge's raw pass fraction $\hat{p}_{\mathrm{raw}}$ calibrated at human sensitivity $q_1$ and specificity $q_0$ ($q_1 + q_0 - 1 > 0$):

$$
\widehat{\mathrm{pass}@k} = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}}, \qquad \widehat{\mathrm{pass}^k} = \frac{\binom{c}{k}}{\binom{n}{k}}, \qquad \hat{\theta} = \mathrm{clip}\!\left(\frac{\hat{p}_{\mathrm{raw}} + q_0 - 1}{q_1 + q_0 - 1},\, 0,\, 1\right)
$$

---

## 2. Asymptotic Time and Space Complexity Master Table

Notation: $n$ = samples, $d$ = feature/hidden width, $k$ = neighbors/clusters, $M$ = trees, $B_{\mathrm{bins}}$ = histogram bins ($256$), $D$ = tree depth, $L$ = sequence length, $B$ = batch size, $N_{\mathrm{layers}}$ = depth, $E$ = `HNSW` graph degree.

| Algorithm or Architectural Layer | Training / Prefill Time | Online Inference (1 Item / Step) | Memory / Space Footprint | Dominant Systems Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **OLS / Ridge (Exact Cholesky, `[Ch. 4]`)** | $O(n d^2 + d^3)$ | $O(d)$ | $O(d^2)$ | Gram matrix factorization past $d > 10^4$ |
| **Linear / Logistic (Mini-Batch SGD, `[Ch. 4]`)** | $O(E_{\mathrm{ep}} \cdot n d)$ | $O(d)$ | $O(d)$ | Host-to-device feature streaming I/O |
| **$k$-NN (Exact Brute-Force, `[Ch. 6]`)** | $O(1)$ (lazy store) | $O(n d)$ | $O(n d)$ | Linear scan latency past $n = 10^5$ |
| **`HNSW` Graph ANN (`[Ch. 15]`)** | $O(n \cdot E \log n \cdot d)$ | $O(E \log n \cdot d)$ | $O(n(d + E))$ | Random-access DRAM pointer chasing |
| **$k$-Means (`k-means++`, $I$ Iters, `[Ch. 6]`)** | $O(I \cdot n k d)$ | $O(k d)$ | $O((n + k)d)$ | Local minima without `k-means++` seeding |
| **PCA (Full SVD vs. Randomized-$r$, `[Ch. 1]`, `[Ch. 6]`)** | $O(\min(n d^2, n^2 d))$ vs. $O(n d r)$ | $O(d r)$ | $O(d r)$ | Dense singular-vector workspace |
| **CART Decision Tree (Exact Sort, `[Ch. 5]`)** | $O(n d (\log n + D))$ | $O(D)$ | $O(2^D)$ nodes | High estimator variance unbagged |
| **Random Forest ($M$ Bagged Trees, `[Ch. 5]`)** | $O(M \cdot n\sqrt{d}(\log n + D))$ | $O(M \cdot D)$ | $O(M \cdot 2^D)$ | Embarrassingly parallel across CPU cores |
| **Histogram GBDT (`XGBoost`/`LightGBM`, `[Ch. 5]`)** | $O(M(D n d + B_{\mathrm{bins}} d 2^D))$ | $O(M \cdot D)$ (`< 2 ms` C++) | $O(n d + M 2^D)$ | Sequential stagewise residual dependency |
| **Kernel SVM (RBF / Polynomial, `[Ch. 6]`)** | $O(n^2 d \text{ to } n^3)$ | $O(n_{\mathrm{SV}} d)$ | $O(n^2)$ Gram matrix | Quadratic memory forbids $n > 10^5$ |
| **Dense Linear / `SwiGLU` FFN (`[Ch. 8]`, `[Ch. 12]`)** | $O(B L d^2)$ | $O(B d^2)$ | $O(d^2 + B L d)$ | Compute-bound at high $BL$; HBM-bound at $B=1$ |
| **Naive Scaled Attention (`[Ch. 12]`)** | $O(B L^2 d + B L d^2)$ | $O(B L d)$ (KV-cached) | $O(B n_h L^2)$ HBM | Quadratic $L^2$ HBM materialization OOMs |
| **`FlashAttention-2/3` (SRAM-Tiled, `[Ch. 13]`)** | $O(B L^2 d)$ FLOPs | $O(B L d)$ (`FlashDecoding`) | **$O(B L d)$** linear HBM | Tensor-Core FLOPs; zero $L^2$ HBM matrix |
| **Multi-Head Latent Attention (`MLA`, `[Ch. 12]`)** | $O(B L^2 d)$ | $O(B L d_c)$ absorbed MQA | $O(B L d_c)$ ($d_c \ll d$) | Compresses long-context KV HBM $8\text{–}16\times$ |
| **Linear SSM / `Mamba-2` `SSD` (`[Ch. 10]`, `[Ch. 12]`)** | $O(B L d \cdot d_{\mathrm{state}})$ | $O(B d \cdot d_{\mathrm{state}})$ ($O(1)$ in $L$) | $O(B d \cdot d_{\mathrm{state}})$ fixed | Fixed recurrent state caps exact verbatim copy |
| **3D Flow `MM-DiT` ($K$ `NFE` Steps, `[Ch. 20]`)** | $O(B L_{\mathrm{vid}}^2 d)$ / step | $O(K \cdot B L_{\mathrm{vid}}^2 d)$ | $O(B L_{\mathrm{vid}} d)$ (`FlashAttn`) | Requires `4x16x16` Causal VAE + Context Parallel |

---

## 3. GPU VRAM, Pretraining FLOPs, KV-Cache, and Roofline Decode Sizing (`[Ch. 8]`, `[Ch. 9]`, `[Ch. 13]`–`[Ch. 16]`)

### Mixed-Precision Training, `ZeRO`/`FSDP`, and `LoRA`/`QLoRA` VRAM ($\Psi$ Parameters)

Mixed-precision AdamW (`BF16`/`FP16` weights and gradients + `FP32` master weights, first moment $m$, and second moment $v$) requires **$16\Psi$ static bytes** before activations ($18\Psi$ when accumulating gradients in `FP32`, `[Ch. 8]`, `[Ch. 13]`):

$$
\mathrm{VRAM}_{\mathrm{static}} = \underbrace{2\Psi}_{\text{BF16 Weights}} + \underbrace{2\Psi}_{\text{BF16 Grads}} + \underbrace{(4\Psi + 4\Psi + 4\Psi)}_{\text{FP32 Master} + m + v} = \mathbf{16\Psi\text{ Bytes}}
$$

- **`ZeRO` / `FSDP` Sharding Across $N_d$ Data-Parallel Ranks (`[Ch. 13]`):** **ZeRO-1** (optimizer sharded): $(4 + \frac{12}{N_d})\Psi$ bytes/GPU; **ZeRO-2** (optimizer + grads sharded): $(2 + \frac{14}{N_d})\Psi$ bytes/GPU; **ZeRO-3 / Full `FSDP`** (all static states sharded): $\frac{16\Psi}{N_d}$ bytes/GPU.
- **Activation Checkpointing (`[Ch. 9]`, `[Ch. 13]`):** With `FlashAttention` and tensor-parallel degree $t$, uncheckpointed activations consume $\approx B L d N_{\mathrm{layers}}(10 + \frac{24}{t})$ bytes, shrinking to **$\approx 2 B L d N_{\mathrm{layers}}$ bytes** under layer-boundary checkpointing ($+33\%$ recompute FLOPs; sublinear $O(\sqrt{N_{\mathrm{layers}}})$ under $\sqrt{N_{\mathrm{layers}}}$-segment checkpointing).
- **`LoRA` and `QLoRA` Footprint (`[Ch. 14]`):** With frozen base $\Psi_{\mathrm{base}}$ (`0.56 B/param` in `4-bit NF4` + double-quantized scales) and rank-$r$ adapters $\Psi_{\mathrm{LoRA}} \approx 0.003\,\Psi_{\mathrm{base}}$ (`~207M` trainable parameters at $r = 16$ across all linear projections of a $70\text{B}$ model):

$$
\mathrm{VRAM}_{\mathrm{LoRA}} \approx 2\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act}}, \qquad \mathrm{VRAM}_{\mathrm{QLoRA}} \approx 0.56\Psi_{\mathrm{base}} + 16\Psi_{\mathrm{LoRA}} + \mathrm{VRAM}_{\mathrm{act,ckpt}}
$$

### Pretraining Compute, KV-Cache Bytes, and `TP`-Scoped Decode Bandwidth Ceilings (`[Ch. 13]`, `[Ch. 16]`)

- **Pretraining FLOPs, Roofline Arithmetic Intensity, & `MFU` (`[Ch. 13]`, `[Ch. 16]`):** $C \approx \mathbf{6 N_{\mathrm{active}} D}\text{ FLOPs}$ ($8 N_{\mathrm{active}} D$ with full activation checkpointing); Chinchilla compute-optimal scaling sets $D^* \approx 20 N$ (inference-amortized models train to $100\text{–}1500 N$), with $\mathrm{MFU} = \frac{6 N_{\mathrm{active}} \cdot (\text{tok/s/GPU})}{P_{\mathrm{peak\_FLOP/s}}}$. Hardware Roofline throughput is $\min(P_{\mathrm{peak}},\, \mathcal{I} \cdot \mathrm{BW}_{\mathrm{HBM}})$ where $\mathcal{I} = \mathrm{FLOPs}/\mathrm{Bytes}_{\mathrm{HBM}}$ crosses ridge point $\mathcal{I}_{\mathrm{ridge}} = P_{\mathrm{peak}} / \mathrm{BW}_{\mathrm{HBM}}$ ($\approx 295\text{ FLOPs/B}$ in `BF16` on H100), motivating Disaggregated Prefill-Decode (`P/D`) pools.
- **KV-Cache Footprint & $B = 1$ HBM Decode Ceiling (`[Ch. 16]`):** $\mathrm{Bytes}_{\mathrm{KV}} = 2 \cdot N_{\mathrm{layers}} \cdot n_{\mathrm{kv\_heads}} \cdot d_{\mathrm{head}} \cdot L \cdot B \cdot \mathrm{bytes\_per\_elem}$. Single-stream ($B = 1$) autoregressive decode scales *strictly* across intra-node Tensor-Parallel (`TP`) GPUs:

$$
\mathrm{Max\ Tokens/sec}\ (B = 1) \;\approx\; \frac{N_{\mathrm{TP}} \cdot \mathrm{BW}_{\mathrm{HBM/GPU}}}{\mathrm{Active\ Model\ Weight\ Bytes} + \mathrm{KV\text{-}Cache\ Bytes}}
$$

| Reference Architecture | Total / Active Params | Static Full-Train (`16B/p`) | `QLoRA` Static (`0.3%` Adapter) | `FP8` Serving Weights | Idealized $B = 1$ `tok/s` (`FP8`, Short Context) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B Dense** | $8.0\text{B} / 8.0\text{B}$ | $128\text{ GB}$ | $\sim 4.9\text{ GB}$ ($1\times 16\text{ GB}$ GPU) | $8.0\text{ GB}$ | $\sim 418\text{ tok/s}$ on $1\times$ H100 (`TP=1`, $3.35\text{ TB/s}$) |
| **Llama-3-70B GQA** | $70.6\text{B} / 70.6\text{B}$ | $1{,}130\text{ GB}$ | $\sim 42.9\text{ GB}$ ($1\times 48\text{ GB}$ paged opt) | $70.6\text{ GB}$ | $\sim 95\text{ tok/s}$ on $2\times$ H100 (`TP=2`, $6.70\text{ TB/s}$) |
| **DeepSeek-V3 MoE** | $671\text{B} / 37\text{B}$ | $10{,}736\text{ GB}$ | Distributed MoE PEFT | $671\text{ GB}$ ($8\times$ H200) | $\sim 1{,}038\text{ tok/s}$ `TP=8` ceiling ($60\text{–}120$ real `EP=8`)* |

*\*Sparse MoE Decode Note:* $\sim 1{,}038\text{ tok/s}$ ($8 \times 4.8\text{ TB/s} / 37\text{ GB}$) reflects idealized uniform `TP=8` active-weight sharding; production `EP=8` deployments pin routed experts to individual GPUs, where per-layer `All-to-All` dispatch/combine latency caps practical $B = 1$ decode to $\sim 60\text{–}120\text{ tok/s}$ (`[Ch. 12]`, `[Ch. 16]`).

---

## 4. Reference Workload Sizing Calculator (Python 3.12)

### Listing A.1 — Training GPU-Days, `ZeRO-3` / `QLoRA` VRAM, and `TP`-Scoped `B=1` Decode Ceiling Calculator

```python
# Listing A.1: Training GPU-days, ZeRO-3 / QLoRA VRAM, serving VRAM fit, and TP-scoped B=1 decode ceiling calculator
from __future__ import annotations


def size_llm_workload(
    total_params_b: float,
    active_params_b: float | None = None,
    train_tokens_t: float = 1.0,
    num_gpus: int = 8,
    serve_tp_gpus: int | None = None,
    lora_rank_fraction: float = 0.003,
    gpu_peak_tflops: float = 989.0,
    mfu: float = 0.45,
    gpu_hbm_gbs: float = 3350.0,
    gpu_vram_gb: float = 80.0,
    serve_bytes_per_param: float = 1.0,
    kv_cache_gb: float = 0.0,
) -> dict[str, float | bool]:
    """Computes training wall-days, ZeRO-3 static GB/GPU, QLoRA footprint, serving VRAM check, and TP-scoped B=1 ceiling."""
    active_b = active_params_b if active_params_b is not None else total_params_b
    tp_gpus = min(num_gpus, 8) if serve_tp_gpus is None else serve_tp_gpus

    flops_total = 6.0 * (active_b * 1e9) * (train_tokens_t * 1e12)
    sustained_flops_s = num_gpus * (gpu_peak_tflops * 1e12) * mfu
    wall_days = flops_total / (sustained_flops_s * 86400.0)

    zero3_gb_per_gpu = (16.0 * total_params_b) / num_gpus
    # ~0.3% trainable adapter fraction (~207M params on 70B) => ~42.9 GB static VRAM (< 48 GB w/ paged opt)
    qlora_base_plus_opt_gb = (0.56 * total_params_b) + (lora_rank_fraction * total_params_b * 16.0)
    # Single-stream B=1 decode scales ONLY across intra-node Tensor-Parallel GPUs (never across 64 DP ranks)
    b1_decode_ceiling = (tp_gpus * gpu_hbm_gbs * 1e9) / (
        active_b * 1e9 * serve_bytes_per_param + kv_cache_gb * 1e9
    )
    fits_serving_vram = (total_params_b * serve_bytes_per_param + kv_cache_gb) <= (tp_gpus * gpu_vram_gb)

    return {
        "training_wall_days": round(wall_days, 2),
        "zero3_static_gb_per_gpu": round(zero3_gb_per_gpu, 2),
        "qlora_static_gb": round(qlora_base_plus_opt_gb, 2),
        "b1_max_decode_tok_s": round(b1_decode_ceiling, 1),
        "fits_serving_vram": fits_serving_vram,
    }


if __name__ == "__main__":
    stats = size_llm_workload(
        total_params_b=70.6, train_tokens_t=2.0, num_gpus=64, serve_tp_gpus=2, kv_cache_gb=8.0
    )
    assert stats["zero3_static_gb_per_gpu"] < 20.0
    assert stats["qlora_static_gb"] < 44.0
    assert stats["fits_serving_vram"] is True
```
