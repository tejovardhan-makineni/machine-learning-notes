# Chapter 2: Uncertainty, Information, Experimentation, and Causal Uplift

When a consumer subscription service trained a well-calibrated gradient-boosted classifier to predict 30-day cancellation risk, offline holdout performance looked exemplary: users in the top risk decile churned at a $78\%$ rate compared to a $9\%$ platform baseline. Acting on what seemed obvious logic, growth engineers automatically emailed a \$20 renewal discount to every subscriber whose predicted churn probability exceeded $0.70$. Three weeks into the randomized rollout, net cancellations in the treated group were *higher* than in the holdout control—even as an internal analytics dashboard filtering on subscribers who clicked the billing email reported a triumphant $+14\%$ retention lift. Two distinct probabilistic fallacies had collided in production. First, targeting high baseline churn probability $P(Y = 1 \mid \mathbf{x}, T = 0)$ is fundamentally misaligned with intervention policy: it lavishes discounts on *lost causes* who cancel regardless of price while nudging passive *sleeping dogs*—subscribers on automatic renewal who had forgotten their recurring charge until the promotional email reminded them to cancel—so their causal treatment effect $\tau(\mathbf{x}) = \mathbb{E}[Y(1) - Y(0) \mid \mathbf{X} = \mathbf{x}]$ was negative. Second, filtering the evaluation dashboard on email openers conditioned on a post-treatment *collider* jointly influenced by treatment assignment and latent loyalty, fabricating positive lift out of selection bias.

Preventing failures of this class requires unifying three pillars that are too often taught in separate departments: probabilistic modeling and Bayesian regularization, information-theoretic training divergences, and the statistical mechanics of randomized experiments and observational causal inference.

## 2.1 Parametric Families, Gaussian Geometry, and Reparameterization

Seven parametric distributions—paired through natural exponential-family conjugacy—form the likelihood heads, latent priors, and exploration posteriors of machine learning. Below, $\mathbf{e}_k \in \{0, 1\}^K$ denotes the $k$-th standard basis vector and $\Delta^{K-1} = \{\mathbf{p} \in \mathbb{R}_{\ge 0}^K : \sum_{k=1}^K p_k = 1\}$ denotes the $(K-1)$-dimensional probability simplex.

| Distribution Family | Support | PMF or PDF $p(x)$ / $p(\mathbf{x})$ | Mean and Variance / Covariance | Canonical Machine Learning Role |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli** $\mathrm{Bern}(\mu)$ | $\{0, 1\}$ | $\mu^x(1 - \mu)^{1-x}$ | $\mathbb{E}[X]=\mu,\;\mathrm{Var}(X)=\mu(1-\mu)$ | Binary logistic heads ($\mu=\sigma(z)$), stochastic dropout masks, conversion events. |
| **Categorical** $\mathrm{Cat}(\mathbf{p})$ | $\{\mathbf{e}_1,\dots,\mathbf{e}_K\}$ | $\prod_{k=1}^K p_k^{x_k}\;(\mathbf{p}\in\Delta^{K-1})$ | $\mathbb{E}[\mathbf{X}]=\mathbf{p},\;\mathrm{Cov}(\mathbf{X})=\mathrm{diag}(\mathbf{p})-\mathbf{p}\mathbf{p}^\top$ | Multiclass and autoregressive LLM next-token softmax heads. |
| **Gaussian** $\mathcal{N}(\mu, \sigma^2)$ | $\mathbb{R}$ | $\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ | $\mathbb{E}[X]=\mu,\;\mathrm{Var}(X)=\sigma^2$ | Homoscedastic MSE regression noise, CLT test statistics, diffusion schedules. |
| **Multivariate** $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | $\mathbb{R}^d$ | $\frac{\exp\!\big(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\big)}{(2\pi)^{d/2}\lvert\det\boldsymbol{\Sigma}\rvert^{1/2}}$ | $\mathbb{E}[\mathbf{X}]=\boldsymbol{\mu},\;\mathrm{Cov}(\mathbf{X})=\boldsymbol{\Sigma}\succ\mathbf{0}$ | Gaussian Processes (Chapter 6), `VAE` latents (Chapter 10), Kalman state filters. |
| **Laplace** $\mathrm{Lap}(\mu, b)$ | $\mathbb{R}$ | $\frac{1}{2b}\exp\!\left(-\frac{\lvert x-\mu\rvert}{b}\right)$ | $\mathbb{E}[X]=\mu,\;\mathrm{Var}(X)=2b^2$ | Heavy-tailed $L_1$ (MAE) regression likelihood, sparse Lasso parameter priors. |
| **Beta** $\mathrm{Beta}(\alpha, \beta)$ | $(0, 1)$ | $\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)}\mu^{\alpha-1}(1-\mu)^{\beta-1}$ | $\mathbb{E}[\mu]=\frac{\alpha}{\alpha+\beta},\;\mathrm{Var}(\mu)=\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Conjugate prior to Bernoulli; Thompson Sampling bandits, Mixup interpolation. |
| **Dirichlet** $\mathrm{Dir}(\boldsymbol{\alpha})$ | $\Delta^{K-1}$ | $\frac{\Gamma(\alpha_0)}{\prod_k\Gamma(\alpha_k)}\prod_{k=1}^K p_k^{\alpha_k-1}\;(\alpha_0=\sum_k\alpha_k)$ | $\mathbb{E}[\mathbf{p}]=\tilde{\boldsymbol{\alpha}}=\frac{\boldsymbol{\alpha}}{\alpha_0},\;\mathrm{Cov}(\mathbf{p})=\frac{\mathrm{diag}(\tilde{\boldsymbol{\alpha}})-\tilde{\boldsymbol{\alpha}}\tilde{\boldsymbol{\alpha}}^\top}{\alpha_0+1}$ | Conjugate prior to Categorical; additive Laplace smoothing ($\alpha_k = 1 + c_k$). |

For a multivariate Gaussian $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, iso-density contours form ellipsoids governed by the squared *Mahalanobis distance* $d_M^2(\mathbf{x}, \boldsymbol{\mu}) = (\mathbf{x} - \boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})$, whose principal axes align with eigenvectors of $\boldsymbol{\Sigma} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$ scaled by $\sqrt{\lambda_i}$. Because Gaussians are closed under affine transformations, factoring $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$ via Cholesky (Section 1.2) expresses any random draw $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ deterministically as $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\boldsymbol{\epsilon}$ with parameter-free base noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$. This *reparameterization trick* moves stochasticity outside the differentiable pathway, allowing low-variance reverse-mode VJPs $\nabla_{\boldsymbol{\mu}, \mathbf{L}}\mathbb{E}_{\boldsymbol{\epsilon}}[f(\boldsymbol{\mu} + \mathbf{L}\boldsymbol{\epsilon})]$ to flow cleanly through variational autoencoders and continuous stochastic policies.

## 2.2 Bayes' Rule and the MLE-to-MAP Regularization Duality

Given observed training pairs $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ and parameter vector $\boldsymbol{\theta} \in \mathbb{R}^d$, Bayes' theorem updates prior density $p(\boldsymbol{\theta})$ via conditional likelihood $p(\mathcal{D} \mid \boldsymbol{\theta})$ to yield the posterior $p(\boldsymbol{\theta} \mid \mathcal{D}) = p(\mathcal{D} \mid \boldsymbol{\theta})p(\boldsymbol{\theta}) / \int p(\mathcal{D} \mid \boldsymbol{\theta}')p(\boldsymbol{\theta}')\,d\boldsymbol{\theta}'$. Because high-dimensional marginal evidence integrals are intractable for deep networks, point estimation maximizes either the log-likelihood alone (*Maximum Likelihood Estimation*, MLE) or the unnormalized log-posterior (*Maximum A Posteriori*, MAP):

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \arg\min_{\boldsymbol{\theta}}\left[-\frac{1}{n}\sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta})\right], \qquad \hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min_{\boldsymbol{\theta}}\left[-\sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) - \ln p(\boldsymbol{\theta})\right]
$$

This Bayesian formulation reveals why classical deterministic penalties take their exact functional forms. Under a homoscedastic Gaussian regression model $y_i = \mathbf{x}_i^\top\boldsymbol{\theta} + \epsilon_i$ with $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$, the negative log-likelihood is $\frac{1}{2\sigma^2}\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \text{const}$. Placing an isotropic zero-mean Gaussian prior $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \tau^2\mathbf{I}_d)$ contributes $-\ln p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \text{const}$; multiplying the sum by $2\sigma^2$ recovers *Ridge ($L_2$) regression* with exact penalty weight $\lambda_{L_2} = \sigma^2 / \tau^2$. Replacing that prior with an independent coordinate-wise Laplace density $p(\theta_j) = \frac{1}{2b}\exp(-|\theta_j|/b)$ contributes $-\ln p(\boldsymbol{\theta}) = \frac{1}{b}\|\boldsymbol{\theta}\|_1 + \text{const}$, recovering *Lasso ($L_1$) regression* with penalty weight $\lambda_{L_1} = 2\sigma^2 / b$:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP,Gauss}} = \arg\min_{\boldsymbol{\theta}}\left(\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \frac{\sigma^2}{\tau^2}\|\boldsymbol{\theta}\|_2^2\right), \qquad \hat{\boldsymbol{\theta}}_{\mathrm{MAP,Lap}} = \arg\min_{\boldsymbol{\theta}}\left(\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \frac{2\sigma^2}{b}\|\boldsymbol{\theta}\|_1\right)
$$

Higher observation noise $\sigma^2$ or tighter prior concentration ($\tau^2, b \to 0$) strengthens regularization proportionally, whereas as sample size grows ($n \to \infty$), the $O(n)$ log-likelihood sum overwhelms the fixed $O(1)$ prior and $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}}$ converges to $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$.

## 2.3 Entropy, the Fused Softmax Jacobian, and KL Asymmetry

Information theory measures the irreducible surprise $-\ln P(x)$ (in *nats*) of observing outcome $x$. Taking expectations defines discrete *Shannon entropy* $H(P)$ and continuous *differential entropy* $h(p)$:

$$
H(P) = -\sum_{x \in \mathcal{X}} P(x)\ln P(x) \in [0, \ln|\mathcal{X}|], \qquad h(p) = -\int_{\mathbb{R}^d} p(\mathbf{x})\ln p(\mathbf{x})\,d\mathbf{x} \in (-\infty, +\infty)
$$

These two functionals obey starkly different transformation laws. Discrete Shannon entropy is strictly non-negative ($H(P) \ge 0$, vanishing only on deterministic point masses) and invariant to bijective symbol relabeling. Continuous differential entropy, by contrast, can be strictly negative whenever probability density concentrates above unity—for instance, $\mathcal{U}(0, a)$ yields $h(p) = \ln a < 0$ for every $a < 1$, while $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ yields $h(p) = \frac{1}{2}\ln\big((2\pi e)^d \det\boldsymbol{\Sigma}\big)$, which maximizes differential entropy over all densities on $\mathbb{R}^d$ sharing covariance $\boldsymbol{\Sigma}$. Furthermore, under a smooth bijection $\mathbf{y} = g(\mathbf{x})$, differential entropy shifts by the expected log-Jacobian determinant: $h(p_{\mathbf{Y}}) = h(p_{\mathbf{X}}) + \mathbb{E}_{\mathbf{x}}\big[\ln|\det\mathbf{J}_g(\mathbf{x})|\big]$.

When nature generates examples from true distribution $P$ while a parametric model encodes them under $Q_{\boldsymbol{\theta}}$, expected message length equals *cross-entropy* $H(P, Q_{\boldsymbol{\theta}}) = -\mathbb{E}_P[\ln q_{\boldsymbol{\theta}}(\mathbf{x})] = H(P) + D_{\mathrm{KL}}(P \parallel Q_{\boldsymbol{\theta}})$, where the *Kullback-Leibler (KL) divergence* is $D_{\mathrm{KL}}(P \parallel Q_{\boldsymbol{\theta}}) = \mathbb{E}_{\mathbf{x} \sim P}\big[\ln(p(\mathbf{x}) / q_{\boldsymbol{\theta}}(\mathbf{x}))\big] \ge 0$. Because the density ratio $p(\mathbf{x}) / q_{\boldsymbol{\theta}}(\mathbf{x})$ cancels coordinate Jacobian factors $|\det\mathbf{J}_g(\mathbf{x})|$ identically between numerator and denominator, $D_{\mathrm{KL}}(P \parallel Q)$ remains strictly non-negative (vanishing iff $P = Q$ almost everywhere by Jensen's inequality) and coordinate-invariant in both discrete and continuous domains. Since $H(P)$ is constant with respect to $\boldsymbol{\theta}$, *minimizing empirical cross-entropy, maximizing log-likelihood, and minimizing forward KL $D_{\mathrm{KL}}(\hat{P}_{\mathrm{data}} \parallel Q_{\boldsymbol{\theta}})$ are identical optimization problems*.

For multiclass and language-modeling heads mapping logits $\mathbf{z} \in \mathbb{R}^K$ through $\mathbf{p} = \mathrm{softmax}(\mathbf{z})$ ($p_i = e^{z_i} / \sum_{m=1}^K e^{z_m}$), differentiating via the quotient rule gives $\partial p_i / \partial z_i = p_i(1 - p_i)$ and $\partial p_i / \partial z_j = -p_i p_j$ ($i \neq j$), forming the symmetric PSD *Softmax Jacobian*:

$$
\mathbf{J}_{\mathrm{softmax}}(\mathbf{z}) = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \in \mathbb{R}^{K \times K}
$$

When categorical cross-entropy $\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathbf{p}) = -\sum_{i=1}^K y_i \ln p_i$ is evaluated against any target distribution $\mathbf{y} \in \Delta^{K-1}$ (one-hot or label-smoothed so $\sum_{i=1}^K y_i = 1$), the upstream probability gradient $(\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{CE}})_i = -y_i / p_i$ is numerically singular as $p_i \to 0$. Propagating backward through $\mathbf{J}_{\mathrm{softmax}}(\mathbf{z})^\top$ cancels $1/p_i$ analytically:

$$
\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{CE}}\big(\mathbf{y}, \mathrm{softmax}(\mathbf{z})\big) = \big(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top\big)(-\mathbf{y} \oslash \mathbf{p}) = -\mathbf{y} + \mathbf{p}\!\left(\sum_{i=1}^K y_i\right) = \mathbf{p} - \mathbf{y}
$$

Fusing forward log-probabilities (`z - LSE(z)`, Section 1.6) with the direct backward residual $\mathbf{p} - \mathbf{y}$ eliminates intermediate $0/0$ divisions across low-precision training kernels.

Crucially, KL divergence is asymmetric: $D_{\mathrm{KL}}(P \parallel Q) \neq D_{\mathrm{KL}}(Q \parallel P)$. Whenever an approximating family $Q_{\boldsymbol{\theta}}$ has lower capacity than a multimodal target $P$—such as distilling a massive teacher LLM into a compact student or aligning a policy against a reward surface—reversing the arguments flips the qualitative geometry of the optimum:

| Divergence Direction | Integral Definition | Boundary Penalty as $p(\mathbf{x})$ or $q_{\boldsymbol{\theta}}(\mathbf{x}) \to 0$ | Optimization Geometry and Production Behavior |
| :--- | :--- | :--- | :--- |
| **Forward KL** $D_{\mathrm{KL}}(P \parallel Q_{\boldsymbol{\theta}})$ | $\int p(\mathbf{x})\ln\frac{p(\mathbf{x})}{q_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ | $p(\mathbf{x}) > 0,\;q_{\boldsymbol{\theta}}(\mathbf{x}) \to 0 \implies +\infty$ (**zero-avoiding**) | **Mass-covering / mean-seeking**: $Q_{\boldsymbol{\theta}}$ stretches across every mode of $P$, placing probability mass in low-density valleys (hedged Next-Token MLE outputs). |
| **Reverse KL** $D_{\mathrm{KL}}(Q_{\boldsymbol{\theta}} \parallel P)$ | $\int q_{\boldsymbol{\theta}}(\mathbf{x})\ln\frac{q_{\boldsymbol{\theta}}(\mathbf{x})}{p(\mathbf{x})}\,d\mathbf{x}$ | $p(\mathbf{x}) \to 0,\;q_{\boldsymbol{\theta}}(\mathbf{x}) > 0 \implies +\infty$ (**zero-forcing**) | **Mode-seeking / mode-dropping**: $Q_{\boldsymbol{\theta}}$ locks onto one high-reward mode and sets $q_{\boldsymbol{\theta}} = 0$ on secondary modes (sharp `RLHF`/`GRPO` policies; diversity collapse risk). |

Figure 2.1 illustrates this divergence asymmetry when fitting a unimodal Gaussian $Q_{\boldsymbol{\theta}}$ to a bimodal target mixture $P$: forward KL bridges both modes at the cost of placing high density in the zero-probability valley between them, whereas reverse KL collapses sharply onto a single mode.

![Figure 2.1 — Forward KL (MLE / SFT) vs. Reverse KL (On-Policy RL / Mode-Locking)](../figures/fig02_kl_asymmetry.svg)

Total nonlinear dependence between two random variables is captured by *Mutual Information*:

$$
I(X; Y) = D_{\mathrm{KL}}(P_{X,Y} \parallel P_X \otimes P_Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) \ge 0
$$

Unlike linear Pearson correlation—which evaluates to zero on deterministic symmetric dependencies such as $Y = X^2$ for $X \sim \mathcal{N}(0, 1)$—mutual information vanishes ($I(X; Y) = 0$) if and only if $X$ and $Y$ are strictly independent ($P_{X,Y} = P_X \otimes P_Y$), anchoring contrastive representation learning (`InfoNCE`, Chapter 10).

```mermaid
flowchart LR
    DATA["True Process P(X, Y)"] -->|"Empirical Sample D"| CE["Minimize Cross-Entropy H(P_hat, Q_theta)"]
    CE -->|"Equivalent Objective"| FKL["Forward KL D_KL(P_hat || Q_theta): Zero-Avoiding Mass-Covering MLE"]
    FKL -->|"+ Log-Prior ln p(theta)"| MAP["MAP Regularization (Gaussian -> L2, Laplace -> L1)"]
    DATA -->|"Reward / Unnormalized Target P"| RKL["Reverse KL D_KL(Q_theta || P): Zero-Forcing Mode-Seeking VI & RLHF"]
```

## 2.4 Statistical Power, Multiple Testing FDR, and Online A/B Guardrails

Moving a model from offline validation into live traffic requires rigorous frequentist discipline. For an estimator $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n X_i$ with variance $\sigma^2$, the Central Limit Theorem yields asymptotic $(1-\alpha)$ confidence interval $\hat{\mu} \pm z_{1-\alpha/2}\hat{\sigma}/\sqrt{n}$ (supplemented by non-parametric bootstrap resampling on heavy-tailed ratio or latency-quantile metrics). Testing $H_0: \mu_B - \mu_A = 0$ at two-sided Type I false-positive rate $\alpha$ and power $1 - \beta$ against Minimum Detectable Effect $\mathrm{MDE} = |\Delta|$ requires per-arm sample size

$$
n \approx \frac{2\left(z_{1-\alpha/2} + z_{1-\beta}\right)^2 \sigma^2}{\mathrm{MDE}^2}
$$

At $\alpha = 0.05$ ($z_{0.975} = 1.96$) and $80\%$ power ($z_{0.80} = 0.84$), the numerator factor is $2(2.80)^2 = 15.68 \approx 16$: halving the target MDE quadruples required traffic. When an experiment evaluates $m$ segment slices or guardrail metrics simultaneously, unadjusted $\alpha = 0.05$ tests inflate the chance of at least one spurious winner to $1 - (1 - 0.05)^m$ ($92.3\%$ at $m = 50$). While Bonferroni ($\alpha / m$) controls the Family-Wise Error Rate conservatively, large-scale experimentation controls the *False Discovery Rate* ($\mathrm{FDR} \le q$) via step-up procedures on sorted $p$-values $p_{(1)} \le \dots \le p_{(m)}$:

1. **Benjamini-Hochberg (BH):** Finds $k_{\mathrm{BH}}^* = \max\{k : p_{(k)} \le \frac{k}{m}q\}$ and rejects $H_{0,(1)}, \dots, H_{0,(k_{\mathrm{BH}}^*)}$, guaranteeing $\mathrm{FDR} \le \frac{m_0}{m}q \le q$ under mutual independence or *Positive Regression Dependency on a Subset (PRDS)*.
2. **Benjamini-Yekutieli (BY):** When trade-off metrics exhibit *arbitrary or negative correlation* (e.g., latency vs. conversion, violating PRDS), divides the BH threshold by the $m$-th harmonic number $H_m = \sum_{i=1}^m \frac{1}{i}$: $k_{\mathrm{BY}}^* = \max\{k : p_{(k)} \le \frac{k}{m H_m}q\}$.

Four operational guardrails protect online A/B platforms against invalidated launches. First, *continuous dashboard peeking*—halting as soon as $p < 0.05$—inflates effective Type I error past $25\%$; platforms must lock fixed horizon $n$ upfront or deploy always-valid mixture Sequential Probability Ratio Tests (`mSPRT`). Second, *Sample Ratio Mismatch (`SRM`)* tests observed arm counts $(N_A, N_B)$ against configured allocation $(p_A, p_B)$ via a 1-df Pearson $\chi^2$ check ($p_{\mathrm{SRM}} < 10^{-3}$ halts analysis immediately, exposing client-timeout drops or hash-salt collisions). Third, *`CUPED`* (*Controlled-experiment Using Pre-Experiment Data*) subtracts a strictly pre-randomization baseline covariate $X_{\mathrm{pre}}$ ($\mathbb{E}[X_{\mathrm{pre},B}] = \mathbb{E}[X_{\mathrm{pre},A}]$) via $\tilde{Y}_i = Y_i - \theta(X_{\mathrm{pre},i} - \bar{X}_{\mathrm{pre}})$ with $\theta = \mathrm{Cov}(Y, X_{\mathrm{pre}})/\mathrm{Var}(X_{\mathrm{pre}})$, preserving exact unbiasedness while shrinking variance to $\mathrm{Var}(\tilde{Y}) = (1 - \rho^2)\mathrm{Var}(Y)$. Fourth, *SUTVA network interference* (two-sided marketplaces sharing limited supply, requiring geo-cluster or time-switchback randomization) and *Simpson's paradox* (phased regional traffic ramps skewing pooled means, remedied via pre-treatment Cochran-Mantel-Haenszel post-stratification $\hat{\Delta}_{\mathrm{strat}} = \sum_s w_s(\bar{Y}_{B,s} - \bar{Y}_{A,s})$) must be audited prior to ship decisions.

## 2.5 Causal Inference, Collider Bias, and Doubly-Robust Uplift

When randomized treatment assignment is unethical or infeasible—or when personalizing which users receive an intervention—observational correlation $P(Y \mid \mathbf{X}, T = 1)$ diverges from Pearl's interventional distribution $P(Y \mid \mathbf{X}, \mathrm{do}(T = 1))$. Under Neyman-Rubin counterfactual potential outcomes $(Y_i(1), Y_i(0))$ with observed $Y_i = T_i Y_i(1) + (1 - T_i)Y_i(0)$, identifying the Average Treatment Effect $\mathrm{ATE} = \mathbb{E}[Y(1) - Y(0)]$ from observational logs $(\mathbf{x}_i, T_i, y_i)$ requires *consistency/SUTVA*, *unconfoundedness* $(Y(1), Y(0)) \perp\!\!\!\perp T \mid \mathbf{X}$, and *positivity (overlap)* $\epsilon < e(\mathbf{x}) = P(T = 1 \mid \mathbf{x}) < 1 - \epsilon$. Valid covariate selection depends strictly on causal graph topology: one *must* condition on pre-treatment **confounders** ($T \leftarrow \mathbf{X} \to Y$) to block backdoor paths, *must not* condition on post-treatment **mediators** ($T \to M \to Y$) when estimating total effect, and *must never* filter or condition on downstream **colliders** ($T \to C \leftarrow Y$), which opens a non-causal path (Berkson's selection bias).

Combining out-of-fold outcome models $\hat{\mu}_t(\mathbf{x}) \approx \mathbb{E}[Y \mid \mathbf{X}=\mathbf{x}, T=t]$ with propensity score $\hat{e}(\mathbf{x}) \approx P(T=1 \mid \mathbf{X}=\mathbf{x})$ produces the *Augmented Inverse Propensity Weighting (`AIPW`)* estimator:

$$
\hat{\tau}_{\mathrm{DR}} = \frac{1}{n}\sum_{i=1}^n \left[\hat{\mu}_1(\mathbf{x}_i) - \hat{\mu}_0(\mathbf{x}_i) + \frac{T_i\big(y_i - \hat{\mu}_1(\mathbf{x}_i)\big)}{\hat{e}(\mathbf{x}_i)} - \frac{(1 - T_i)\big(y_i - \hat{\mu}_0(\mathbf{x}_i)\big)}{1 - \hat{e}(\mathbf{x}_i)}\right]
$$

This estimator is *doubly robust*: $\hat{\tau}_{\mathrm{DR}}$ converges consistently to the true ATE if *either* the outcome regressions $(\hat{\mu}_0, \hat{\mu}_1)$ *or* the propensity model $\hat{e}(\mathbf{x})$ is correctly specified. For individualized policy targeting—resolving our chapter-opening retention dilemma—we rank users by *Conditional Average Treatment Effect (`CATE` / Uplift)* $\tau(\mathbf{x}) = \mathbb{E}[Y(1) - Y(0) \mid \mathbf{X}=\mathbf{x}]$ rather than baseline churn risk:

| CATE Meta-Learner | Estimation Architecture | Statistical Bias / Variance Behavior | Recommended Production Regime |
| :--- | :--- | :--- | :--- |
| **`T`-Learner** | Independent regressors $\hat{\tau}_T(\mathbf{x}) = \hat{\mu}_1(\mathbf{x}) - \hat{\mu}_0(\mathbf{x})$ | Separate regularization biases cancel poorly when $n_1 \ll n_0$. | Balanced A/B holdouts with strong causal treatment signal. |
| **`X`-Learner** | Imputes $\tilde{D}_i^1 = y_i - \hat{\mu}_0(\mathbf{x}_i)$, $\tilde{D}_j^0 = \hat{\mu}_1(\mathbf{x}_j) - y_j$; blends via $\hat{e}(\mathbf{x})$ | Exploits dense control arm to smooth sparse treatment residuals. | Skewed observational logs or small pilot cohorts ($n_1 \ll n_0$). |
| **`R`-Learner** | Cross-fits $\hat{m}(\mathbf{x}), \hat{e}(\mathbf{x})$; minimizes $[(y_i - \hat{m}_i) - (T_i - \hat{e}_i)\tau(\mathbf{x}_i)]^2 + \Omega(\tau)$ | Isolates smooth uplift directly via Robinson's orthogonalization. | High-dimensional heterogeneous uplift with small true CATE relative to $\hat{m}(\mathbf{x})$. |

### Worked Numerical Example 2.1 — `SRM`, `CUPED` Sizing, and `AIPW` Uplift

Suppose an experiment configured for a $50/50$ split across $N = 1{,}000{,}000$ users logs $N_A = 504{,}500$ control and $N_B = 495{,}500$ treatment users. Expected counts are $E_A = E_B = 500{,}000$, giving $\chi^2 = \frac{(4{,}500)^2}{500{,}000} + \frac{(-4{,}500)^2}{500{,}000} = 40.5 + 40.5 = 81.0$ ($z = \sqrt{81.0} = 9.0\sigma$, $p_{\mathrm{SRM}} \approx 2.25 \times 10^{-19} \ll 10^{-3}$), immediately flagging telemetry loss in the treatment arm! Once fixed, suppose outcome standard deviation is $\sigma = 0.40$ and target $\mathrm{MDE} = 0.01$ at $\alpha = 0.05, 1-\beta = 0.80$: unadjusted sizing demands $n = \lceil 2(1.96 + 0.84)^2 (0.40^2) / (0.01^2) \rceil = \lceil 15.68 \times 1{,}600 \rceil = 25{,}088$ users per arm. Introducing a pre-experiment covariate correlated at $\rho = 0.70$ cuts variance via `CUPED` by $1 - 0.70^2 = 0.51$, shrinking required traffic to $25{,}088 \times 0.51 = 12{,}795$ users per arm—saving nearly half the test duration. Finally, for an observational user $\mathbf{x}_i$ who received a retention offer ($T_i = 1$) and renewed ($y_i = 1$) with $\hat{\mu}_1(\mathbf{x}_i) = 0.65$, $\hat{\mu}_0(\mathbf{x}_i) = 0.30$, and propensity $\hat{e}(\mathbf{x}_i) = 0.25$, naive regression difference predicts $0.65 - 0.30 = +0.35$, whereas `AIPW` adds the propensity-weighted surprise $(1.0 - 0.65)/0.25 = +1.40$ to yield score $\psi_i = 0.35 + 1.40 - 0 = +1.75$, correcting downward regression shrinkage in low-propensity regions.

### Listing 2.1 — Forward vs. Reverse KL, CUPED, SRM Chi-Squared, BH/BY FDR, and Doubly-Robust AIPW

```python
import math
import numpy as np


def forward_vs_reverse_kl_gaussian_fit() -> dict[str, tuple[float, float]]:
    """Fit N(mu, s^2) to bimodal 0.5*N(-3, 0.7^2) + 0.5*N(+3, 0.7^2) under both KL directions."""
    grid = np.linspace(-16.0, 16.0, 4001)
    dx = float(grid[1] - grid[0])
    c0 = -0.5 * math.log(2.0 * math.pi * (0.7**2))
    log_p = math.log(0.5) + np.logaddexp(c0 - 0.5 * ((grid + 3.0) / 0.7) ** 2, c0 - 0.5 * ((grid - 3.0) / 0.7) ** 2)
    p = np.exp(log_p)

    mu_fwd = float(np.sum(grid * p) * dx)
    std_fwd = float(np.sqrt(np.sum(((grid - mu_fwd) ** 2) * p) * dx))

    best_rkl, mu_rev, std_rev = float("inf"), 0.0, 1.0
    for mu_c in np.linspace(0.0, 4.0, 81):
        for std_c in np.linspace(0.4, 3.5, 63):
            log_q = -0.5 * math.log(2.0 * math.pi * (std_c**2)) - 0.5 * ((grid - mu_c) / std_c) ** 2
            q = np.exp(log_q)
            rkl = float(np.sum(q * (log_q - log_p)) * dx)
            if rkl < best_rkl:
                best_rkl, mu_rev, std_rev = rkl, float(mu_c), float(std_c)
    return {"forward_kl_mu_std": (mu_fwd, std_fwd), "reverse_kl_mu_std": (mu_rev, std_rev)}


def cuped_adjust(y: np.ndarray, x_pre: np.ndarray) -> np.ndarray:
    """Apply CUPED adjustment using strictly pre-experiment covariate x_pre."""
    xc = x_pre - np.mean(x_pre)
    yc = y - np.mean(y)
    denom = float(np.dot(xc, xc))
    theta = float(np.dot(yc, xc)) / denom if denom > 1e-15 else 0.0
    return y - theta * xc


def check_srm_chi2(n_control: int, n_treat: int, p_treat: float = 0.5) -> dict[str, float | bool]:
    """1-df Pearson chi-squared Sample Ratio Mismatch detector."""
    tot = n_control + n_treat
    ec, et = tot * (1.0 - p_treat), tot * p_treat
    chi2 = ((n_control - ec) ** 2) / ec + ((n_treat - et) ** 2) / et
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {"chi2": chi2, "p_value": p_val, "srm_alert": p_val < 1e-3}


def benjamini_fdr(p_values: np.ndarray, q: float = 0.05, arbitrary_corr: bool = False) -> np.ndarray:
    """Reject hypotheses at target FDR q via Benjamini-Hochberg or Benjamini-Yekutieli."""
    m = len(p_values)
    order = np.argsort(p_values)
    denom = m * float(np.sum(1.0 / np.arange(1, m + 1))) if arbitrary_corr else float(m)
    crit = (np.arange(1, m + 1) / denom) * q
    passed = np.where(p_values[order] <= crit)[0]
    out = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        out[order[: passed[-1] + 1]] = True
    return out


def aipw_ate(y: np.ndarray, t: np.ndarray, mu1: np.ndarray, mu0: np.ndarray, e_hat: np.ndarray) -> float:
    """Doubly-robust AIPW Average Treatment Effect estimator with clipped propensities."""
    e_safe = np.clip(e_hat, 0.01, 0.99)
    scores = (mu1 - mu0) + t * (y - mu1) / e_safe - (1.0 - t) * (y - mu0) / (1.0 - e_safe)
    return float(np.mean(scores))


def bootstrap_diff_ci(
    control: np.ndarray, treatment: np.ndarray, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Vectorized non-parametric percentile bootstrap CI for skewed treatment - control lift."""
    rng = np.random.default_rng(seed)
    idx_c = rng.integers(0, len(control), size=(n_boot, len(control)))
    idx_t = rng.integers(0, len(treatment), size=(n_boot, len(treatment)))
    diffs = treatment[idx_t].mean(axis=1) - control[idx_c].mean(axis=1)
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(treatment.mean() - control.mean()), float(lo), float(hi)


if __name__ == "__main__":
    kl_fit = forward_vs_reverse_kl_gaussian_fit()
    assert abs(kl_fit["forward_kl_mu_std"][0]) < 0.05 and kl_fit["reverse_kl_mu_std"][0] > 2.8
    srm = check_srm_chi2(504_500, 495_500)
    assert srm["srm_alert"] is True and math.isclose(float(srm["chi2"]), 81.0, rel_tol=1e-6)

    rng = np.random.default_rng(19)
    x_cov = rng.normal(0.0, 1.0, 8000)
    e_true = 1.0 / (1.0 + np.exp(-0.9 * x_cov))
    t_obs = rng.binomial(1, e_true).astype(float)
    y_obs = 1.5 + 0.8 * x_cov + 2.0 * t_obs + rng.normal(0.0, 0.5, 8000)
    # Misspecified constant outcome models paired with true propensity still recover ATE = 2.0!
    dr_est = aipw_ate(y_obs, t_obs, np.zeros_like(y_obs), np.zeros_like(y_obs), e_true)
    est_b, lo_b, hi_b = bootstrap_diff_ci(rng.lognormal(1.0, 0.8, 500), rng.lognormal(1.2, 0.8, 500))
    assert abs(dr_est - 2.0) < 0.08 and lo_b < est_b < hi_b
    print("KL modes:", kl_fit, "| Doubly-Robust ATE:", round(dr_est, 4))
```

> **Production Postmortem — Conditioning on a Post-Treatment Collider:** An e-commerce search team tested a neural reranker ($T = 1$) that introduced $190\text{ ms}$ of additional tail latency over BM25 ($T = 0$). Overall checkout revenue per assigned user dropped by $-1.8\%$, and the `SRM` monitor screamed at $p_{\mathrm{SRM}} = 10^{-14}$ because mobile users on slow cellular links timed out before firing the session-start event. Unaware of the `SRM` failure, analysts restricted their readout to *"engaged sessions with $\ge 2$ product clicks"* ($C = 1$)—reasoning that users who never clicked could not have seen the reranker's quality—and reported a $+3.4\%$ revenue gain ($p = 0.0004$). In causal graph terms, session engagement $C$ was a post-treatment collider ($T \to C \leftarrow U_{\text{intent}}$): only high-intent mobile shoppers tolerated the $190\text{ ms}$ treatment stall to reach two clicks, artificially enriching latent buyer intent inside the treated engaged cohort while control retained casual browsers. Enforcing an automated pre-analysis `SRM` circuit breaker and mandating Intent-to-Treat (`ITT`) evaluation over all pre-randomization assigned units prevented a revenue-negative launch.

## Key Engineering Takeaways

1. **Regularization is explicit Bayesian prior design:** Squared $L_2$ penalties correspond to isotropic Gaussian priors ($\lambda_{L_2} = \sigma^2/\tau^2$), while $L_1$ penalties correspond to heavy-tailed Laplace priors ($\lambda_{L_1} = 2\sigma^2/b$).
2. **Fuse log-softmax with cross-entropy and choose KL direction deliberately:** The Softmax Jacobian collapses cross-entropy logit gradients to $\mathbf{p} - \mathbf{y}$ without dividing by $p_i$; forward $D_{\mathrm{KL}}(P \parallel Q)$ enforces mass-covering hedging, whereas reverse $D_{\mathrm{KL}}(Q \parallel P)$ enforces mode-seeking concentration.
3. **Gate every online experiment on `SRM`, fixed/sequential horizons, `CUPED`, and FDR:** Block lift readouts whenever $p_{\mathrm{SRM}} < 10^{-3}$, shrink variance by $(1 - \rho^2)$ using strictly pre-treatment `CUPED` baselines, and switch from BH to BY step-up thresholds when metrics correlate negatively.
4. **Target interventions by causal uplift (`CATE`), never baseline outcome risk:** Separate correlation from $\mathrm{do}(T=1)$ using Doubly-Robust `AIPW` and `X`/`R`-learners, and never filter or stratify on post-treatment colliders.

Armed with probability, information divergences, and causal estimation, Chapter 3 turns to the architectural boundary where most real-world ML projects fail before optimization even begins: translating business goals into calibrated proxy objectives and constructing impenetrable firewalls against data leakage.

## Exercises

**Exercise 2.1 (Elastic-Prior MAP Duality and Softmax Logit-Loss Convexity):** (a) Suppose $y_i \mid \mathbf{x}_i, \mathbf{w} \sim \mathcal{N}(\mathbf{x}_i^\top\mathbf{w}, \sigma^2)$ independently for $i = 1, \dots, n$, and parameters follow an independent normal-Laplace prior $p(\mathbf{w}) \propto \exp\!\big(-\frac{1}{2\tau^2}\|\mathbf{w}\|_2^2 - \frac{1}{b}\|\mathbf{w}\|_1\big)$. Derive the exact sample-averaged MAP objective $\frac{1}{2n}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \dots$ and express the effective $L_2$ and $L_1$ regularization weights in terms of $(n, \sigma^2, \tau^2, b)$. (b) Starting from $\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathrm{softmax}(\mathbf{z})) = \mathbf{p} - \mathbf{y}$ for $\mathbf{y} \in \Delta^{K-1}$, derive the Hessian $\mathbf{H}_{\mathbf{z}} = \nabla_{\mathbf{z}}^2 \mathcal{L}_{\mathrm{CE}}$, prove that $\mathbf{v}^\top\mathbf{H}_{\mathbf{z}}\mathbf{v} = \mathrm{Var}_{k \sim \mathbf{p}}(v_k) \ge 0$ for every $\mathbf{v} \in \mathbb{R}^K$, and characterize $\mathcal{N}(\mathbf{H}_{\mathbf{z}})$.

**Exercise 2.2 (`CUPED` Experiment Duration Sizing and BH versus BY FDR Control):** A payments team measures weekly gross profit per merchant ($\mu = \$40.00$, $\sigma = \$24.00$) and targets two-sided $\alpha = 0.05$ ($z_{0.975} = 1.96$) and $80\%$ power ($z_{0.80} = 0.84$) for $\mathrm{MDE} = \$0.60$, with $50{,}000$ total merchants entering a $50/50$ split per day. (a) Compute required per-arm sample size $n$ and runtime in days before and after `CUPED` adjustment using prior-month profit correlated at $\rho = 0.75$. (b) Across $m = 6$ negatively correlated guardrail metrics tested at target $\mathrm{FDR}\ q = 0.05$, sorted $p$-values are $[0.002, 0.008, 0.019, 0.031, 0.140, 0.520]$. Compute the exact harmonic factor $H_6$ and determine which hypotheses are rejected under Benjamini-Hochberg versus Benjamini-Yekutieli.

**Exercise 2.3 (Doubly-Robust `AIPW` Consistency Proof and Single-Unit Audit):** (a) Let $\psi = \tilde{\mu}_1(\mathbf{X}) - \tilde{\mu}_0(\mathbf{X}) + \frac{T(Y - \tilde{\mu}_1(\mathbf{X}))}{\tilde{e}(\mathbf{X})} - \frac{(1 - T)(Y - \tilde{\mu}_0(\mathbf{X}))}{1 - \tilde{e}(\mathbf{X})}$. Under consistency $Y = TY(1) + (1-T)Y(0)$, unconfoundedness $(Y(1), Y(0)) \perp\!\!\!\perp T \mid \mathbf{X}$, and strict overlap $\tilde{e}(\mathbf{X}) \in (\epsilon, 1-\epsilon)$, prove via iterated expectations that $\mathbb{E}[\psi] = \mathbb{E}[Y(1) - Y(0)]$ whenever *either* $(\tilde{\mu}_0, \tilde{\mu}_1) = (\mu_0^*, \mu_1^*)$ *or* $\tilde{e} = e^*$. (b) Compute $\psi_1$ numerically for $(\mathbf{x}_1, T_1 = 1, y_1 = 1)$ with $\hat{\mu}_1(\mathbf{x}_1) = 0.60$, $\hat{\mu}_0(\mathbf{x}_1) = 0.25$, and $\hat{e}(\mathbf{x}_1) = 0.20$, and explain what happens to estimator variance as $\hat{e}(\mathbf{x}) \to 0$.
