# Chapter 1.2: Probability, Information Theory & Statistical Inference

Machine learning models operate under irreducibly noisy observations, finite training samples, and shifting deployment environments. Probability theory supplies the generative language for uncertainty; information theory connects probabilistic estimation directly to training loss functions; and statistical inference governs whether an observed offline or online metric lift reflects genuine signal or sampling noise.

---

## 1. Core Parametric Distributions in Machine Learning

Six parametric families (with the Gaussian shown in both scalar and multivariate forms)—and their conjugate relationships—form the building blocks of classification heads, regression likelihoods, latent variable models, and bandit exploration algorithms. Below, $\mathbf{e}_k \in \{0, 1\}^K$ denotes the $k$-th standard one-hot basis vector with $(\mathbf{e}_k)_j = \mathbb{I}[j = k]$, and $\Delta^{K-1} = \{\mathbf{p} \in \mathbb{R}_{\ge 0}^K : \sum_{k=1}^K p_k = 1\}$ denotes the $(K - 1)$-probability simplex:

| Distribution | Support | PMF or PDF $p(x)$ / $p(\mathbf{x})$ | Mean & Variance / Covariance | Canonical ML Applications |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli** $\mathrm{Bern}(\mu)$ | $x \in \{0, 1\}$ | $\mu^x (1 - \mu)^{1 - x}$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = \mu(1 - \mu)$ | Binary classification heads ($\mu = \sigma(z)$), dropout masks, CTR conversion events. |
| **Categorical** $\mathrm{Cat}(\mathbf{p})$ | $\mathbf{x} \in \{\mathbf{e}_1, \dots, \mathbf{e}_K\}$ | $\prod_{k=1}^K p_k^{x_k}$ ($\mathbf{p} \in \Delta^{K-1}$) | $\mathbb{E}[\mathbf{X}] = \mathbf{p}$, $\mathrm{Cov}(\mathbf{X}) = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | Multiclass & LLM next-token softmax distributions ($\mathbf{p} = \mathrm{softmax}(\mathbf{z})$). |
| **Gaussian** $\mathcal{N}(\mu, \sigma^2)$ | $x \in \mathbb{R}$ | $\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = \sigma^2$ | Regression observation noise (induces MSE), CLT asymptotic estimators, weight initialization. |
| **Multivariate Gaussian** $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ | $\mathbf{x} \in \mathbb{R}^d$ | $\frac{1}{(2\pi)^{d/2}\lvert\det\boldsymbol{\Sigma}\rvert^{1/2}} \exp\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$ | $\mathbb{E}[\mathbf{X}] = \boldsymbol{\mu}$, $\mathrm{Cov}(\mathbf{X}) = \boldsymbol{\Sigma} \succ \mathbf{0}$ | Gaussian Processes, VAE latent priors, Linear/Quadratic Discriminant Analysis, Kalman filters. |
| **Laplace** $\mathrm{Lap}(\mu, b)$ | $x \in \mathbb{R}$ | $\frac{1}{2b}\exp\left(-\frac{\lvert x - \mu \rvert}{b}\right)$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = 2b^2$ | Heavy-tailed $L_1$ (MAE) robust regression likelihood, sparse Lasso priors, differential privacy noise. |
| **Beta** $\mathrm{Beta}(\alpha, \beta)$ | $\mu \in (0, 1)$ | $\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} \mu^{\alpha-1}(1-\mu)^{\beta-1}$ | $\mathbb{E}[\mu] = \frac{\alpha}{\alpha+\beta}$, $\mathrm{Var}(\mu) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Conjugate prior to Bernoulli/Binomial; Thompson Sampling for A/B bandits, Mixup $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$. |
| **Dirichlet** $\mathrm{Dir}(\boldsymbol{\alpha})$ | $\mathbf{p} \in \Delta^{K-1}$ | $\frac{\Gamma(\alpha_0)}{\prod_k \Gamma(\alpha_k)} \prod_{k=1}^K p_k^{\alpha_k - 1}$ ($\alpha_0 = \sum_k \alpha_k$) | $\mathbb{E}[\mathbf{p}] = \tilde{\boldsymbol{\alpha}} = \frac{\boldsymbol{\alpha}}{\alpha_0}$, $\mathrm{Cov}(\mathbf{p}) = \frac{\mathrm{diag}(\tilde{\boldsymbol{\alpha}}) - \tilde{\boldsymbol{\alpha}}\tilde{\boldsymbol{\alpha}}^\top}{\alpha_0 + 1}$ | Conjugate prior to Categorical/Multinomial; Laplace/additive smoothing ($\alpha_k = 1 + c_k$), topic models. |

### Multivariate Gaussian Geometry and the Reparameterization Trick

In $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$, level sets of constant density are ellipsoids governed by the squared **Mahalanobis distance** $d_M^2(\mathbf{x}, \boldsymbol{\mu}) = (\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu})$. Diagonalizing $\boldsymbol{\Sigma} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$ reveals that the principal axes of the ellipsoid align with eigenvectors $\mathbf{q}_i$ with semi-axis lengths proportional to $\sqrt{\lambda_i}$.

Moreover, Gaussians are closed under affine maps, marginalization, and conditioning. Factoring $\boldsymbol{\Sigma} = \mathbf{L} \mathbf{L}^\top$ via Cholesky allows any sample $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ to be written deterministically in terms of parameter-free noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ as $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\boldsymbol{\epsilon}$, allowing low-variance pathwise gradients $\nabla_{\boldsymbol{\mu}, \mathbf{L}} \mathbb{E}_{\mathbf{x}}[f(\mathbf{x})]$ to flow directly through stochastic sampling nodes (the **reparameterization trick**).

---

## 2. Bayes' Rule, MLE, MAP, and Regularization Equivalence

Given dataset $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ and model parameters $\boldsymbol{\theta} \in \mathbb{R}^d$, **Bayes' Theorem** updates prior beliefs $p(\boldsymbol{\theta})$ using the data likelihood $p(\mathcal{D} \mid \boldsymbol{\theta})$ to form the posterior distribution:

$$
p(\boldsymbol{\theta} \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})}{p(\mathcal{D})} = \frac{p(\mathcal{D} \mid \boldsymbol{\theta})\,p(\boldsymbol{\theta})}{\int p(\mathcal{D} \mid \boldsymbol{\theta}')\,p(\boldsymbol{\theta}')\,d\boldsymbol{\theta}'}
$$

Full Bayesian inference marginalizes over parameter uncertainty during prediction: $p(y^* \mid \mathbf{x}^*, \mathcal{D}) = \int p(y^* \mid \mathbf{x}^*, \boldsymbol{\theta})\,p(\boldsymbol{\theta} \mid \mathcal{D})\,d\boldsymbol{\theta}$. Because the denominator integral is intractable for high-dimensional neural networks, practical training usually seeks point estimates via **Maximum Likelihood Estimation (MLE)** or **Maximum A Posteriori (MAP)**.

### MLE vs. MAP Derivation

Assuming conditionally independent observations $(y_i \mid \mathbf{x}_i, \boldsymbol{\theta})$:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \arg\max_{\boldsymbol{\theta}} \sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) = \arg\min_{\boldsymbol{\theta}} \left[ -\frac{1}{n} \sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) \right]
$$

Adding a log-prior term yields the MAP estimator (noting that the marginal evidence $p(\mathcal{D})$ does not depend on $\boldsymbol{\theta}$):

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\max_{\boldsymbol{\theta}} \left[ \sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) + \ln p(\boldsymbol{\theta}) \right]
$$

### Exact Connection to $L_2$ and $L_1$ Regularization

Suppose $y_i = \mathbf{x}_i^\top \boldsymbol{\theta} + \epsilon_i$ with homoscedastic Gaussian noise $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$, so $-\sum_{i=1}^n \ln p(y_i \mid \mathbf{x}_i, \boldsymbol{\theta}) = \frac{1}{2\sigma^2}\|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \text{const}$:

1. **Gaussian Prior $\implies$ Ridge ($L_2$ Regularization)**: Place an isotropic zero-mean Gaussian prior $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I}_d)$, so $-\ln p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \text{const}$. Multiplying the negative log-posterior by $2\sigma^2$ yields:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min_{\boldsymbol{\theta}} \left( \|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \frac{\sigma^2}{\tau^2} \|\boldsymbol{\theta}\|_2^2 \right), \qquad \lambda_{L_2} = \frac{\sigma^2}{\tau^2}
$$

2. **Laplace Prior $\implies$ Lasso ($L_1$ Regularization)**: Place an independent Laplace prior $p(\theta_j) = \frac{1}{2b}\exp\left(-\frac{|\theta_j|}{b}\right)$ on each coordinate, so $-\ln p(\boldsymbol{\theta}) = \frac{1}{b}\|\boldsymbol{\theta}\|_1 + \text{const}$. Minimizing the negative log-posterior yields:

$$
\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \arg\min_{\boldsymbol{\theta}} \left( \|\mathbf{X}\boldsymbol{\theta} - \mathbf{y}\|_2^2 + \frac{2\sigma^2}{b} \|\boldsymbol{\theta}\|_1 \right), \qquad \lambda_{L_1} = \frac{2\sigma^2}{b}
$$

High observation noise $\sigma^2$ or tight prior concentration ($\tau^2, b \to 0$) automatically increases regularization strength $\lambda$. As $n \to \infty$, the likelihood sum $O(n)$ dominates the fixed $O(1)$ prior, and $\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} \to \hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$.

---

## 3. Information Theory: Entropy, Cross-Entropy, Softmax Gradients & KL Asymmetry

### Discrete Shannon Entropy vs. Continuous Differential Entropy

The surprise (self-information) of observing discrete outcome $x$ under PMF $P$ is $-\ln P(x)$. Its expectation is **discrete Shannon entropy** $H(P)$, measuring the theoretical minimum average message length (in *nats*) required to encode draws from $P$:

$$
H(P) = -\sum_{x \in \mathcal{X}} P(x)\ln P(x) \ge 0, \qquad h(p) = -\int_{\mathbb{R}^d} p(\mathbf{x})\ln p(\mathbf{x})\,d\mathbf{x} \in (-\infty, +\infty)
$$

Crucially, discrete Shannon entropy $H(P)$ and continuous **differential entropy** $h(p)$ obey distinct invariants:
- **Discrete $H(P) \ge 0$ is non-negative and relabeling-invariant:** On $K$ outcomes, $0 \le H(P) \le \ln K$, attaining $0$ on deterministic point masses and $\ln K$ on the uniform distribution.
- **Continuous $h(p)$ can be negative and shifts under coordinate transformations:** Whenever density concentrates tightly so $p(\mathbf{x}) > 1$ (e.g., $X \sim \mathcal{U}(0, a)$ has $h(p) = \ln a < 0$ for $a < 1$; $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ has $h(p) = \frac{1}{2}\ln\big((2\pi e)^d \det\boldsymbol{\Sigma}\big)$, which maximizes differential entropy among all densities on $\mathbb{R}^d$ with fixed covariance $\boldsymbol{\Sigma}$), $h(p)$ drops below zero. Under a smooth bijection $\mathbf{y} = g(\mathbf{x})$ with Jacobian $\mathbf{J}_g(\mathbf{x})$, differential entropy shifts by $h(p_{\mathbf{Y}}) = h(p_{\mathbf{X}}) + \mathbb{E}_{\mathbf{x}}\big[\ln |\det \mathbf{J}_g(\mathbf{x})|\big]$.

If nature draws samples from true distribution $P$, but our model encodes them using $Q_{\boldsymbol{\theta}}$, the expected code length is **Cross-Entropy** $H(P, Q_{\boldsymbol{\theta}})$, which decomposes via **Kullback-Leibler (KL) Divergence**:

$$
H(P, Q_{\boldsymbol{\theta}}) = -\mathbb{E}_{\mathbf{x} \sim P}[\ln q_{\boldsymbol{\theta}}(\mathbf{x})] = \underbrace{-\mathbb{E}_{\mathbf{x} \sim P}[\ln p(\mathbf{x})]}_{H(P)\text{ or }h(p)\text{ (const. wrt }\boldsymbol{\theta}\text{)}} + \underbrace{\mathbb{E}_{\mathbf{x} \sim P}\left[\ln \frac{p(\mathbf{x})}{q_{\boldsymbol{\theta}}(\mathbf{x})}\right]}_{D_{\mathrm{KL}}(P \parallel Q_{\boldsymbol{\theta}}) \ge 0}
$$

Because the ratio $p(\mathbf{x}) / q_{\boldsymbol{\theta}}(\mathbf{x})$ cancels coordinate Jacobian factors $|\det \mathbf{J}_g(\mathbf{x})|$ in numerator and denominator, $D_{\mathrm{KL}}(P \parallel Q)$ is **always non-negative ($D_{\mathrm{KL}}(P \parallel Q) \ge 0$ by Gibbs' / Jensen's inequality, with equality iff $P = Q$ a.e.) and parameterization-invariant** in both discrete and continuous spaces. Consequently, **minimizing empirical cross-entropy, maximizing log-likelihood (MLE), and minimizing forward KL $D_{\mathrm{KL}}(\hat{P}_{\mathrm{data}} \parallel Q_{\boldsymbol{\theta}})$ are mathematically identical optimization problems**.

### Softmax Jacobian & Fused Cross-Entropy Gradient Derivation

For logits $\mathbf{z} \in \mathbb{R}^K$, let $\mathbf{p} = \mathrm{softmax}(\mathbf{z})$ with $p_i = \frac{e^{z_i}}{\sum_{m=1}^K e^{z_m}}$. Differentiating $p_i$ with respect to $z_j$ via the quotient rule gives $\frac{\partial p_i}{\partial z_i} = p_i(1 - p_i)$ on the diagonal and $\frac{\partial p_i}{\partial z_j} = -p_i p_j$ off-diagonal, yielding the symmetric PSD **Softmax Jacobian**:

$$
\mathbf{J}_{\mathrm{softmax}}(\mathbf{z}) = \mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top \in \mathbb{R}^{K \times K}
$$

Given target probability vector $\mathbf{y} \in \Delta^{K-1}$ (either one-hot $\mathbf{e}_{y^*}$ or a label-smoothed distribution satisfying $\sum_{i=1}^K y_i = 1$), categorical cross-entropy loss is $\mathcal{L}_{\mathrm{CE}}(\mathbf{y}, \mathbf{p}) = -\sum_{i=1}^K y_i \ln p_i$, whose gradient with respect to $\mathbf{p}$ has entries $(\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{CE}})_i = -y_i / p_i$. Propagating backward through $\mathbf{J}_{\mathrm{softmax}}(\mathbf{z})^\top = \mathbf{J}_{\mathrm{softmax}}(\mathbf{z})$ via the VJP chain rule ([Chapter 1.1](./01-linear-algebra-and-calculus.md)) cancels the $1/p_i$ denominator analytically:

$$
\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{CE}}\big(\mathbf{y}, \mathrm{softmax}(\mathbf{z})\big) = \big(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top\big)\!\left(-\mathbf{y} \oslash \mathbf{p}\right) = -\mathbf{y} + \mathbf{p}\!\left(\sum_{i=1}^K y_i\right) = \mathbf{p} - \mathbf{y}
$$

Fusing softmax and cross-entropy into a single log-space kernel (`z - LSE(z)`) with direct backward residual $\mathbf{p} - \mathbf{y}$ prevents catastrophic $0 / 0$ division whenever $p_i$ underflows in `float16`/`bfloat16`.

### Forward vs. Reverse KL Asymmetry

KL divergence is neither symmetric ($D_{\mathrm{KL}}(P \parallel Q) \neq D_{\mathrm{KL}}(Q \parallel P)$) nor satisfies the triangle inequality. When $Q_{\boldsymbol{\theta}}$ is less expressive than a multimodal target $P$ (for instance, fitting a unimodal Gaussian or a distilled student LLM to a multimodal teacher $P$), the direction of KL radically alters model behavior:

| Divergence Objective | Formula | Penalty Structure Where $p(\mathbf{x})$ or $q_{\boldsymbol{\theta}}(\mathbf{x}) \to 0$ | Qualitative Behavior & Production Impact |
| :--- | :--- | :--- | :--- |
| **Forward KL** $D_{\mathrm{KL}}(P \parallel Q_{\boldsymbol{\theta}})$ | $\int p(\mathbf{x}) \ln \frac{p(\mathbf{x})}{q_{\boldsymbol{\theta}}(\mathbf{x})}\,d\mathbf{x}$ | If $p(\mathbf{x}) > 0$ and $q_{\boldsymbol{\theta}}(\mathbf{x}) \to 0$, integrand $\to +\infty$ (**zero-avoiding**). | **Mean-seeking / Mass-covering**: $Q_{\boldsymbol{\theta}}$ stretches across all modes of $P$, placing probability mass in low-density valleys between modes (blurry samples, hedged LLM outputs in standard MLE). |
| **Reverse KL** $D_{\mathrm{KL}}(Q_{\boldsymbol{\theta}} \parallel P)$ | $\int q_{\boldsymbol{\theta}}(\mathbf{x}) \ln \frac{q_{\boldsymbol{\theta}}(\mathbf{x})}{p(\mathbf{x})}\,d\mathbf{x}$ | If $p(\mathbf{x}) \to 0$ and $q_{\boldsymbol{\theta}}(\mathbf{x}) > 0$, integrand $\to +\infty$ (**zero-forcing**). | **Mode-seeking / Mode-dropping**: $Q_{\boldsymbol{\theta}}$ locks tightly onto one high-density mode of $P$ and sets $q_{\boldsymbol{\theta}}(\mathbf{x}) = 0$ elsewhere (sharp outputs in Variational Inference & RLHF policy optimization, at the cost of diversity collapse). |

### Mutual Information

The **Mutual Information** $I(X; Y)$ quantifies total statistical dependence (linear and nonlinear) between random variables $X$ and $Y$:

$$
I(X; Y) = D_{\mathrm{KL}}(P_{X,Y} \parallel P_X \otimes P_Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) \ge 0
$$

Unlike Pearson correlation (which can be zero even when $Y = X^2$), $I(X; Y) = 0$ if and only if $X$ and $Y$ are strictly independent ($P_{X,Y} = P_X P_Y$). Modern contrastive representation objectives (such as InfoNCE) maximize tractable variational lower bounds on $I(\mathbf{Z}_1; \mathbf{Z}_2)$ across augmented views.

```mermaid
flowchart LR
    DATA["True Data Process P(X, Y)"] -->|"Empirical Sample D"| NLL["Minimize Empirical Cross-Entropy H(P_hat, Q_theta)"]
    NLL -->|"Equivalent to"| FKL["Forward KL D_KL(P_hat || Q_theta): Mass-Covering MLE"]
    FKL -->|"+ Log-Prior ln p(theta)"| MAP["MAP Estimation (Gaussian -> L2, Laplace -> L1)"]
    DATA -->|"Unnormalized Target / Reward P"| RKL["Reverse KL D_KL(Q_theta || P): Mode-Seeking VI & RLHF"]
```

---

## 4. Statistical Inference, Experimentation & Causal Uplift

### 4.1 Confidence Intervals, Hypothesis Testing, and Statistical Power

Let $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n X_i$ estimate population mean $\mu$ with finite variance $\sigma^2$. By the **Central Limit Theorem (CLT)**, $\sqrt{n}(\hat{\mu} - \mu)/\hat{\sigma} \xrightarrow{d} \mathcal{N}(0, 1)$, yielding the asymptotic $(1 - \alpha)$ **confidence interval** $\hat{\mu} \pm z_{1-\alpha/2} \frac{\hat{\sigma}}{\sqrt{n}}$. Frequentist coverage means that if the sampling experiment were repeated infinitely many times, $(1 - \alpha)$ of the constructed intervals would trap the fixed true parameter $\mu$. When metrics are skewed ratios or quantiles (e.g., p99 latency or revenue per user), analytical variance formulas fail or require the Delta method; **non-parametric bootstrap resampling** approximates the sampling distribution directly.

In a two-sided hypothesis test of $H_0: \Delta = \mu_B - \mu_A = 0$ against $H_1: \Delta \neq 0$:

- **Type I Error ($\alpha$)**: Rejecting $H_0$ when $H_0$ is true (false positive launch).
- **Type II Error ($\beta$)**: Failing to reject $H_0$ when true effect $\Delta_{\text{true}} \neq 0$ exists (missed winner).
- **Statistical Power ($1 - \beta$)**: Probability of detecting a Minimum Detectable Effect ($\mathrm{MDE} = |\Delta|$). For two equal-sized arms of size $n$ per arm and pooled variance $\sigma^2$, required per-arm sample size is:

$$
n \approx \frac{2\left(z_{1 - \alpha/2} + z_{1 - \beta}\right)^2 \sigma^2}{\mathrm{MDE}^2}
$$

Notice the quadratic penalty: halving the MDE you wish to detect requires **$4\times$** the traffic! At standard $\alpha = 0.05$ ($z_{0.975} = 1.96$) and $80\%$ power ($z_{0.80} = 0.84$), the numerator multiplier $2(1.96 + 0.84)^2 \approx 15.68$, giving the rapid mental estimate $n \approx 16 \sigma^2 / \mathrm{MDE}^2$.

### 4.2 Multiple Hypothesis Testing: Bonferroni, Benjamini-Hochberg & Benjamini-Yekutieli

Testing $m$ metrics or user segments independently at $\alpha = 0.05$ inflates the probability of at least one false positive to $1 - (1 - 0.05)^m$ ($92.3\%$ for $m = 50$):

1. **Bonferroni Correction (FWER $\le \alpha$)**: Rejects $H_{0,i}$ only if $p_i \le \alpha / m$. Guarantees strict Family-Wise Error Rate control under arbitrary dependence, at the cost of severe power loss for large $m$.
2. **Benjamini-Hochberg (BH, $\mathrm{FDR} \le q$ under Independence / PRDS)**: Sort $p$-values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$, find $k_{\mathrm{BH}}^* = \max\{k : p_{(k)} \le \frac{k}{m} q\}$, and reject $H_{0,(1)}, \dots, H_{0,(k_{\mathrm{BH}}^*)}$. BH proves $\mathrm{FDR} \le \frac{m_0}{m}q \le q$ whenever test statistics are **mutually independent** or satisfy **Positive Regression Dependency on a Subset (PRDS)**—preserving high discovery power in multi-metric dashboards and feature screening.
3. **Benjamini-Yekutieli (BY, $\mathrm{FDR} \le q$ under Arbitrary Correlation)**: When guardrails or trade-off metrics are **arbitrarily or negatively correlated** (violating PRDS), divide the BH step-up threshold by the $m$-th harmonic number $H_m = \sum_{i=1}^m \frac{1}{i} \approx \ln m + 0.5772$:

$$
k_{\mathrm{BY}}^* = \max\!\left\{k \in \{1, \dots, m\} : p_{(k)} \le \frac{k}{m H_m}\,q\right\}
$$

### 4.3 Online Experimentation Guardrails: Peeking, SRM & CUPED

1. **Continuous Peeking ($p$-Hacking by Stopping Early)**: Checking a dashboard daily and shipping as soon as $p < 0.05$ violates fixed-horizon frequentist assumptions, inflating effective Type I error from $5\%$ to $20\%\text{--}30\%$. Always commit to the pre-computed sample size $n$ upfront, or use **always-valid sequential testing** (mixture Sequential Probability Ratio Tests, mSPRT) / O'Brien-Fleming alpha-spending boundaries.
2. **Sample Ratio Mismatch (SRM)**: Before inspecting any conversion or revenue metric, run a Pearson $\chi^2$ goodness-of-fit test comparing observed user counts $(N_A, N_B)$ against configured allocation $(p_A, p_B)$. An SRM ($p_{\mathrm{SRM}} < 0.001$, e.g., $50.4\%$ vs. $49.6\%$ over $10^6$ users) proves randomization or telemetry parity broke—typically from slower treatment latency causing client timeouts before logging, bot skew, or non-orthogonal hash salts. **Never trust lift metrics from an experiment failing SRM.**
3. **CUPED Variance Reduction**: A pre-experiment baseline metric $X_{\mathrm{pre}}$ (strictly measured *before* randomization so $\mathbb{E}[X_{\mathrm{pre},B}] = \mathbb{E}[X_{\mathrm{pre},A}]$) enables **CUPED** (*Controlled-experiment Using Pre-Experiment Data*): $\tilde{Y}_i = Y_i - \theta(X_{\mathrm{pre},i} - \bar{X}_{\mathrm{pre}})$ with pooled regression slope $\theta = \mathrm{Cov}(Y, X_{\mathrm{pre}}) / \mathrm{Var}(X_{\mathrm{pre}})$. CUPED is unbiased ($\mathbb{E}[\tilde{Y}_B - \tilde{Y}_A] = \mathbb{E}[Y_B - Y_A]$) while shrinking variance to $\mathrm{Var}(\tilde{Y}) = (1 - \rho^2)\mathrm{Var}(Y)$—halving required experiment duration whenever $\rho \approx 0.71$.

### 4.4 Network Interference (SUTVA) & Simpson's Paradox

- **Network & Marketplace Interference (SUTVA Violation)**: Standard two-sample tests assume one unit's treatment does not affect another unit's outcome (*Stable Unit Treatment Value Assumption*). In social graphs, rideshare dispatch, or shared ad auctions, treatment users cannibalize supply from control users in the same market, inflating naive lift by $2\times$ or more. Mitigate via **geo-cluster randomization**, ego-network clustering, or **time-switchback** designs.
- **Simpson's Paradox & Pre-Treatment Post-Stratification**: Treatment $B$ can outperform Control $A$ inside *every individual stratum* (both desktop and mobile convert higher on $B$), yet appear worse in the *pooled aggregate* if phased regional ramping routed a larger share of low-converting mobile traffic to $B$. Remediate via **post-stratification** ($\hat{\Delta}_{\mathrm{strat}} = \sum_s w_s (\bar{Y}_{B,s} - \bar{Y}_{A,s})$ using fixed population weights $w_s$) or the **Cochran-Mantel-Haenszel (CMH)** stratified estimator strictly on **pre-treatment covariates** $S$. **Never stratify on post-treatment variables or colliders** (e.g., active session count during the test), which destroys randomization balance (and recall a $p$-value is $P(|T| \ge |t_{\mathrm{obs}}| \mid H_0)$, *never* $P(H_0 \mid \text{data})$).

### 4.5 Causal Inference, Uplift (CATE) & Doubly-Robust Estimation

When randomized A/B assignment is infeasible—or when targeting personalized interventions—predictive correlation $P(Y \mid \mathbf{X}, T = 1)$ must be separated from causal intervention $P(Y \mid \mathbf{X}, \mathrm{do}(T = 1))$:

1. **Potential Outcomes vs. $\mathrm{do}$-Calculus:** Under Neyman-Rubin potential outcomes, unit $i$ possesses counterfactual pair $(Y_i(1), Y_i(0))$ for binary treatment $T_i \in \{0, 1\}$, yielding observed outcome $Y_i = T_i Y_i(1) + (1 - T_i)Y_i(0)$. Identifying the Average Treatment Effect $\mathrm{ATE} = \mathbb{E}[Y(1) - Y(0)] = \mathbb{E}[Y \mid \mathrm{do}(T = 1)] - \mathbb{E}[Y \mid \mathrm{do}(T = 0)]$ from observational data $(\mathbf{x}_i, T_i, y_i)$ requires **consistency/SUTVA**, **unconfoundedness** $(Y(1), Y(0)) \perp\!\!\!\perp T \mid \mathbf{X}$, and **positivity (overlap)** $\epsilon < e(\mathbf{x}) = P(T = 1 \mid \mathbf{x}) < 1 - \epsilon$.
2. **Confounders vs. Mediators vs. Collider Bias:**
   - **Confounder** ($T \leftarrow \mathbf{X} \to Y$): Common cause of treatment and outcome; **must adjust** for $\mathbf{X}$ to block non-causal backdoor paths.
   - **Mediator** ($T \to M \to Y$): Post-treatment mechanism transmitting $T$'s effect to $Y$; conditioning on $M$ blocks the indirect causal pathway and biases total ATE.
   - **Collider** ($T \to C \leftarrow Y$): Common downstream effect; **conditioning on $C$ (or filtering a dataset on $C = 1$, such as surviving/engaged users) opens a spurious path** and induces **collider (Berkson's) selection bias** even when $T \perp\!\!\!\perp Y$ marginally.
3. **Doubly-Robust (AIPW) Estimator:** Combining outcome regressions $\hat{\mu}_t(\mathbf{x}) \approx \mathbb{E}[Y \mid \mathbf{X} = \mathbf{x}, T = t]$ ($t \in \{0, 1\}$) with propensity score $\hat{e}(\mathbf{x}) \approx P(T = 1 \mid \mathbf{X} = \mathbf{x})$ produces the **Augmented Inverse Propensity Weighting (AIPW)** estimator:

$$
\hat{\tau}_{\mathrm{DR}} = \frac{1}{n}\sum_{i=1}^n \left[ \hat{\mu}_1(\mathbf{x}_i) - \hat{\mu}_0(\mathbf{x}_i) + \frac{T_i\big(y_i - \hat{\mu}_1(\mathbf{x}_i)\big)}{\hat{e}(\mathbf{x}_i)} - \frac{(1 - T_i)\big(y_i - \hat{\mu}_0(\mathbf{x}_i)\big)}{1 - \hat{e}(\mathbf{x}_i)} \right]
$$

   $\hat{\tau}_{\mathrm{DR}}$ is **doubly robust**: it remains consistent ($\hat{\tau}_{\mathrm{DR}} \xrightarrow{p} \mathrm{ATE}$) whenever **either** $(\hat{\mu}_0, \hat{\mu}_1)$ **or** $\hat{e}(\mathbf{x})$ is correctly specified, and achieves $\sqrt{n}$-semiparametric efficiency via out-of-fold cross-fitting.
4. **CATE Meta-Learners vs. Churn Risk Targeting:** Sending a $\$20$ retention coupon to users with highest baseline churn risk $P(Y = 1 \mid \mathbf{x}, T = 0)$ wastes budget on *"lost causes"* (churn either way) and *"sure things"*, while potentially triggering churn among *"sleeping dogs"* ($\tau(\mathbf{x}) < 0$). Optimal policy targets high **Conditional Average Treatment Effect (CATE / Uplift)** $\tau(\mathbf{x}) = \mathbb{E}[Y(1) - Y(0) \mid \mathbf{X} = \mathbf{x}]$:
   - **`T`-Learner:** Fits separate supervised models $\hat{\mu}_1(\mathbf{x})$ (treated) and $\hat{\mu}_0(\mathbf{x})$ (control) and predicts $\hat{\tau}_T(\mathbf{x}) = \hat{\mu}_1(\mathbf{x}) - \hat{\mu}_0(\mathbf{x})$; simple baseline, but independent regularization biases subtract poorly when $n_1 \ll n_0$.
   - **`X`-Learner:** Imputes individual counterfactual residuals $\tilde{D}_i^1 = y_i - \hat{\mu}_0(\mathbf{x}_i)$ and $\tilde{D}_j^0 = \hat{\mu}_1(\mathbf{x}_j) - y_j$, fits second-stage CATE regressors $(\hat{\tau}_1, \hat{\tau}_0)$, and blends $\hat{\tau}_X(\mathbf{x}) = \hat{e}(\mathbf{x})\hat{\tau}_0(\mathbf{x}) + (1 - \hat{e}(\mathbf{x}))\hat{\tau}_1(\mathbf{x})$—ideal under skewed treatment ratios.
   - **`R`-Learner:** Cross-fits marginal outcome $\hat{m}(\mathbf{x}) \approx \mathbb{E}[Y \mid \mathbf{x}]$ and propensity $\hat{e}(\mathbf{x})$, then minimizes Robinson's residualized squared loss $\frac{1}{n}\sum_{i=1}^n \big[(y_i - \hat{m}(\mathbf{x}_i)) - (T_i - \hat{e}(\mathbf{x}_i))\tau(\mathbf{x}_i)\big]^2 + \Omega(\tau)$ to isolate smooth uplift surfaces directly.

---

## 5. Reference Implementation: KL Asymmetry, Power, CUPED, SRM & FDR

```python
import math
import numpy as np


def forward_vs_reverse_kl_gaussian_fit() -> dict[str, tuple[float, float]]:
    """Compare Forward KL (mean-seeking) vs. Reverse KL (mode-seeking) fitting N(mu, s^2) to bimodal P."""
    grid = np.linspace(-16.0, 16.0, 4001)
    dx = float(grid[1] - grid[0])
    # Exact analytical log-density of 0.5 * N(-3, 0.7^2) + 0.5 * N(+3, 0.7^2) (no clipping or boundary bias)
    log_norm_p = -0.5 * math.log(2.0 * math.pi * (0.7**2))
    log_p = math.log(0.5) + np.logaddexp(
        log_norm_p - 0.5 * ((grid + 3.0) / 0.7) ** 2,
        log_norm_p - 0.5 * ((grid - 3.0) / 0.7) ** 2,
    )
    p = np.exp(log_p)

    # Forward KL D_KL(P || Q) closed-form MLE moments: matches global mean (0.0) and wide variance!
    mu_fwd = float(np.sum(grid * p) * dx)
    std_fwd = float(np.sqrt(np.sum(((grid - mu_fwd) ** 2) * p) * dx))

    # Reverse KL D_KL(Q || P) grid search around positive mode: locks tightly onto +3.0 mode!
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
    """CUPED variance reduction Y_tilde = Y - theta * (X_pre - mean(X_pre)) yielding Var = (1 - rho^2) Var(Y)."""
    x_centered = x_pre - np.mean(x_pre)
    y_centered = y - np.mean(y)
    var_x_sum = float(np.dot(x_centered, x_centered))
    theta = float(np.dot(y_centered, x_centered)) / var_x_sum if var_x_sum > 1e-15 else 0.0
    return y - theta * x_centered


def normal_ppf(p: float) -> float:
    """64-step bisection inverse normal CDF over math.erf."""
    lo, hi = -10.0, 10.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def required_sample_size_per_arm(
    std_dev: float, mde: float, alpha: float = 0.05, power: float = 0.80
) -> int:
    """Two-sided two-sample z-test required sample size per arm."""
    z_alpha = normal_ppf(1.0 - alpha / 2.0)
    z_beta = normal_ppf(power)
    n = 2.0 * ((z_alpha + z_beta) ** 2) * (std_dev**2) / (mde**2)
    return int(math.ceil(n))


def check_srm_chi2(n_control: int, n_treatment: int, expected_treat_ratio: float = 0.5) -> dict[str, float | bool]:
    """Detect Sample Ratio Mismatch (SRM) using a 1-df chi-squared test (df=1 survival = erfc(sqrt(x/2)))."""
    total = n_control + n_treatment
    exp_t = total * expected_treat_ratio
    exp_c = total * (1.0 - expected_treat_ratio)
    chi2 = ((n_control - exp_c) ** 2) / exp_c + ((n_treatment - exp_t) ** 2) / exp_t
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {"chi2": chi2, "p_value": p_val, "srm_alert": p_val < 1e-3}


def benjamini_hochberg(p_values: np.ndarray, fdr_q: float = 0.05, arbitrary_corr: bool = False) -> np.ndarray:
    """Return boolean mask of hypotheses rejected under Benjamini-Hochberg (or Benjamini-Yekutieli) FDR."""
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    denom = m * float(np.sum(1.0 / np.arange(1, m + 1))) if arbitrary_corr else float(m)
    thresholds = (np.arange(1, m + 1) / denom) * fdr_q
    passing = np.where(sorted_p <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        k_star = passing[-1]
        rejected[order[: k_star + 1]] = True
    return rejected


def bootstrap_diff_ci(
    control: np.ndarray,
    treatment: np.ndarray,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Vectorized non-parametric percentile bootstrap CI for mean difference (treatment - control)."""
    rng = np.random.default_rng(seed)
    idx_c = rng.integers(0, len(control), size=(n_boot, len(control)))
    idx_t = rng.integers(0, len(treatment), size=(n_boot, len(treatment)))
    boot_diffs = treatment[idx_t].mean(axis=1) - control[idx_c].mean(axis=1)
    point_est = float(treatment.mean() - control.mean())
    low, high = np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point_est, float(low), float(high)


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    x_pre = rng.normal(10.0, 2.0, 2000)
    y_post = 0.8 * x_pre + rng.normal(0.0, 1.2, 2000)
    rho = float(np.corrcoef(y_post, x_pre)[0, 1])
    y_adj = cuped_adjust(y_post, x_pre)
    assert np.isclose(np.var(y_adj, ddof=1), (1.0 - rho**2) * np.var(y_post, ddof=1))
    print("KL asymmetry:", forward_vs_reverse_kl_gaussian_fit())
    print("CUPED var ratio:", round(float(np.var(y_adj, ddof=1) / np.var(y_post, ddof=1)), 4))
    print("Per-arm N (std=0.4, MDE=0.01):", required_sample_size_per_arm(0.4, 0.01))
    print("SRM audit (504500 vs 495500):", check_srm_chi2(504_500, 495_500))
    pvals = np.array([0.001, 0.012, 0.021, 0.044, 0.18, 0.65])
    print("BH rejections (q=0.05):", benjamini_hochberg(pvals, fdr_q=0.05))
```

---

**Navigation:** Previous: [Chapter 1.1: Linear Algebra & Matrix Calculus](./01-linear-algebra-and-calculus.md) | Part Index: [Part I: Mathematical & Data Foundations](../01-foundations/README.md) | Next: [Chapter 1.3: Data-Centric ML, EDA & Problem Framing](./03-data-centric-ml-eda-and-problem-framing.md)
