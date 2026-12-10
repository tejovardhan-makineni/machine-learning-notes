# Chapter 1.2: Probability, Information Theory & Statistical Inference

Machine learning models operate under irreducibly noisy observations, finite training samples, and shifting deployment environments. Probability theory supplies the generative language for uncertainty; information theory connects probabilistic estimation directly to training loss functions; and statistical inference governs whether an observed offline or online metric lift reflects genuine signal or sampling noise.

---

## 1. Core Parametric Distributions in Machine Learning

Five parametric families—and their conjugate relationships—form the building blocks of classification heads, regression likelihoods, latent variable models, and bandit exploration algorithms:

| Distribution | Support | PMF or PDF $p(x)$ | Mean & Variance / Covariance | Canonical ML Applications |
| :--- | :--- | :--- | :--- | :--- |
| **Bernoulli** $\mathrm{Bern}(\mu)$ | $x \in \{0, 1\}$ | $\mu^x (1 - \mu)^{1 - x}$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = \mu(1 - \mu)$ | Binary classification heads ($\mu = \sigma(z)$), dropout masks, CTR conversion events. |
| **Categorical** $\mathrm{Cat}(\pi)$ | $x \in \{1, \dots, K\}$ | $\prod_{k=1}^K \pi_k^{\mathbb{I}[x=k]}$ ($\sum_k \pi_k = 1$) | $\mathbb{E}(e_X) = \pi$ | Multiclass & LLM next-token softmax distributions ($\pi = \mathrm{softmax}(z)$). |
| **Gaussian** $\mathcal{N}(\mu, \sigma^2)$ | $x \in \mathbb{R}$ | $\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = \sigma^2$ | Regression observation noise (induces MSE), CLT asymptotic estimators, weight initialization. |
| **Multivariate Gaussian** $\mathcal{N}(\mu, \Sigma)$ | $x \in \mathbb{R}^d$ | $\frac{1}{(2\pi)^{d/2}\lvert\Sigma\rvert^{1/2}} \exp\left(-\frac{1}{2}(x-\mu)^\top\Sigma^{-1}(x-\mu)\right)$ | $\mathbb{E}[X] = \mu$, $\mathrm{Cov}(X) = \Sigma \succ 0$ | Gaussian Processes, VAE latent priors, Linear/Quadratic Discriminant Analysis, Kalman filters. |
| **Laplace** $\mathrm{Lap}(\mu, b)$ | $x \in \mathbb{R}$ | $\frac{1}{2b}\exp\left(-\frac{\lvert x - \mu \rvert}{b}\right)$ | $\mathbb{E}[X] = \mu$, $\mathrm{Var}(X) = 2b^2$ | Heavy-tailed $L_1$ (MAE) robust regression likelihood, sparse Lasso priors, differential privacy noise. |
| **Beta** $\mathrm{Beta}(\alpha, \beta)$ | $\mu \in (0, 1)$ | $\frac{\Gamma(\alpha+\beta)}{\Gamma(\alpha)\Gamma(\beta)} \mu^{\alpha-1}(1-\mu)^{\beta-1}$ | $\mathbb{E}[\mu] = \frac{\alpha}{\alpha+\beta}$, $\mathrm{Var}(\mu) = \frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}$ | Conjugate prior to Bernoulli/Binomial; Thompson Sampling for A/B bandits, Mixup $\lambda \sim \mathrm{Beta}(\alpha, \alpha)$. |
| **Dirichlet** $\mathrm{Dir}(\alpha)$ | $\pi \in \Delta^{K-1}$ | $\frac{\Gamma(\sum_k \alpha_k)}{\prod_k \Gamma(\alpha_k)} \prod_{k=1}^K \pi_k^{\alpha_k - 1}$ | $\mathbb{E}[\pi_k] = \frac{\alpha_k}{\sum_j \alpha_j}$ | Conjugate prior to Categorical/Multinomial; Laplace/additive smoothing ($\alpha_k = 1 + c$), topic models. |

### Multivariate Gaussian Geometry and the Reparameterization Trick

In $\mathcal{N}(\mu, \Sigma)$, level sets of constant density are ellipsoids governed by the squared **Mahalanobis distance** $d_M^2(x, \mu) = (x - \mu)^\top \Sigma^{-1} (x - \mu)$. Diagonalizing $\Sigma = Q \Lambda Q^\top$ reveals that the principal axes of the ellipsoid align with eigenvectors $q_i$ with semi-axis lengths proportional to $\sqrt{\lambda_i}$.

Moreover, Gaussians are closed under affine maps, marginalization, and conditioning. Factoring $\Sigma = L L^\top$ via Cholesky allows any sample $x \sim \mathcal{N}(\mu, \Sigma)$ to be written deterministically in terms of parameter-free noise $\epsilon \sim \mathcal{N}(0, I_d)$ as $x = \mu + L\epsilon$, allowing low-variance pathwise gradients $\nabla_{\mu, L} \mathbb{E}_{x}[f(x)]$ to flow directly through stochastic sampling nodes (the **reparameterization trick**).

---

## 2. Bayes' Rule, MLE, MAP, and Regularization Equivalence

Given dataset $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^N$ and model parameters $\theta \in \mathbb{R}^d$, **Bayes' Theorem** updates prior beliefs $p(\theta)$ using the data likelihood $p(\mathcal{D} \mid \theta)$ to form the posterior distribution:

$$
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\,p(\theta)}{p(\mathcal{D})} = \frac{p(\mathcal{D} \mid \theta)\,p(\theta)}{\int p(\mathcal{D} \mid \theta')\,p(\theta')\,d\theta'}
$$

Full Bayesian inference marginalizes over parameter uncertainty during prediction: $p(y^* \mid x^*, \mathcal{D}) = \int p(y^* \mid x^*, \theta)\,p(\theta \mid \mathcal{D})\,d\theta$. Because the denominator integral is intractable for high-dimensional neural networks, practical training usually seeks point estimates via **Maximum Likelihood Estimation (MLE)** or **Maximum A Posteriori (MAP)**.

### MLE vs. MAP Derivation

Assuming conditionally independent observations $(y_i \mid x_i, \theta)$:

$$
\hat{\theta}_{\mathrm{MLE}} = \arg\max_{\theta} \sum_{i=1}^N \log p(y_i \mid x_i, \theta) = \arg\min_{\theta} \left[ -\frac{1}{N} \sum_{i=1}^N \log p(y_i \mid x_i, \theta) \right]
$$

Adding a log-prior term yields the MAP estimator (noting that the marginal evidence $p(\mathcal{D})$ does not depend on $\theta$):

$$
\hat{\theta}_{\mathrm{MAP}} = \arg\max_{\theta} \left[ \sum_{i=1}^N \log p(y_i \mid x_i, \theta) + \log p(\theta) \right]
$$

### Exact Connection to $L_2$ and $L_1$ Regularization

Suppose $y_i = x_i^\top \theta + \epsilon_i$ with homoscedastic Gaussian noise $\epsilon_i \sim \mathcal{N}(0, \sigma^2)$, so $-\sum_{i=1}^N \log p(y_i \mid x_i, \theta) = \frac{1}{2\sigma^2}\|X\theta - y\|_2^2 + \text{const}$:

1. **Gaussian Prior $\implies$ Ridge ($L_2$ Regularization)**: Place an isotropic zero-mean Gaussian prior $\theta \sim \mathcal{N}(0, \tau^2 I_d)$, so $-\log p(\theta) = \frac{1}{2\tau^2}\|\theta\|_2^2 + \text{const}$. Multiplying the negative log-posterior by $2\sigma^2$ yields:

$$
\hat{\theta}_{\mathrm{MAP}} = \arg\min_{\theta} \left( \|X\theta - y\|_2^2 + \frac{\sigma^2}{\tau^2} \|\theta\|_2^2 \right), \qquad \lambda_{L_2} = \frac{\sigma^2}{\tau^2}
$$

2. **Laplace Prior $\implies$ Lasso ($L_1$ Regularization)**: Place an independent Laplace prior $p(\theta_j) = \frac{1}{2b}\exp\left(-\frac{|\theta_j|}{b}\right)$ on each coordinate, so $-\log p(\theta) = \frac{1}{b}\|\theta\|_1 + \text{const}$. Minimizing the negative log-posterior yields:

$$
\hat{\theta}_{\mathrm{MAP}} = \arg\min_{\theta} \left( \|X\theta - y\|_2^2 + \frac{2\sigma^2}{b} \|\theta\|_1 \right), \qquad \lambda_{L_1} = \frac{2\sigma^2}{b}
$$

High observation noise $\sigma^2$ or tight prior concentration ($\tau^2, b \to 0$) automatically increases regularization strength $\lambda$. As $N \to \infty$, the likelihood sum $O(N)$ dominates the fixed $O(1)$ prior, and $\hat{\theta}_{\mathrm{MAP}} \to \hat{\theta}_{\mathrm{MLE}}$.

---

## 3. Information Theory: Entropy, Cross-Entropy, and KL Asymmetry

### Shannon Entropy and Cross-Entropy

The surprise (self-information) of observing event $x$ under distribution $P$ is $-\log p(x)$. Its expectation is **Shannon Entropy** $H(P)$, measuring the theoretical minimum average message length required to encode draws from $P$:

$$
H(P) = -\mathbb{E}_{x \sim P}[\log p(x)]
$$

Among discrete distributions on $K$ outcomes, $H(P)$ is maximized by the uniform distribution ($H = \log K$) and equals $0$ for deterministic point masses. Among continuous distributions on $\mathbb{R}^d$ with fixed mean $\mu$ and covariance $\Sigma$, differential entropy is maximized by $\mathcal{N}(\mu, \Sigma)$.

If nature draws samples from true distribution $P$, but our model encodes them using distribution $Q_\theta$, the expected code length is the **Cross-Entropy** $H(P, Q_\theta)$, which decomposes cleanly via **Kullback-Leibler (KL) Divergence**:

$$
H(P, Q_\theta) = -\mathbb{E}_{x \sim P}[\log q_\theta(x)] = \underbrace{-\mathbb{E}_{x \sim P}[\log p(x)]}_{H(P)\text{ (constant wrt }\theta\text{)}} + \underbrace{\mathbb{E}_{x \sim P}\left[\log \frac{p(x)}{q_\theta(x)}\right]}_{D_{\mathrm{KL}}(P \| Q_\theta) \ge 0}
$$

By **Gibbs' Inequality** (a direct consequence of Jensen's inequality applied to the strictly concave $\log$ function), $D_{\mathrm{KL}}(P \| Q) \ge 0$ with equality if and only if $P = Q$ almost everywhere. Consequently, **minimizing empirical cross-entropy loss, maximizing data log-likelihood (MLE), and minimizing forward KL divergence $D_{\mathrm{KL}}(\hat{P}_{\mathrm{data}} \| Q_\theta)$ are mathematically identical optimization problems**.

### Forward vs. Reverse KL Asymmetry

KL divergence is neither symmetric ($D_{\mathrm{KL}}(P \| Q) \neq D_{\mathrm{KL}}(Q \| P)$) nor satisfies the triangle inequality. When $Q_\theta$ is less expressive than a multimodal target $P$ (for instance, fitting a unimodal Gaussian or a distilled student LLM to a multimodal teacher $P$), the direction of KL radically alters model behavior:

| Divergence Objective | Formula | Penalty Structure Where $p(x)$ or $q_\theta(x) \to 0$ | Qualitative Behavior & Production Impact |
| :--- | :--- | :--- | :--- |
| **Forward KL** $D_{\mathrm{KL}}(P \parallel Q_\theta)$ | $\int p(x) \log \frac{p(x)}{q_\theta(x)}\,dx$ | If $p(x) > 0$ and $q_\theta(x) \to 0$, integrand $\to +\infty$ (**zero-avoiding**). | **Mean-seeking / Mass-covering**: $Q_\theta$ stretches across all modes of $P$, placing probability mass in low-density valleys between modes (blurry samples, hedged LLM outputs in standard MLE). |
| **Reverse KL** $D_{\mathrm{KL}}(Q_\theta \parallel P)$ | $\int q_\theta(x) \log \frac{q_\theta(x)}{p(x)}\,dx$ | If $p(x) \to 0$ and $q_\theta(x) > 0$, integrand $\to +\infty$ (**zero-forcing**). | **Mode-seeking / Mode-dropping**: $Q_\theta$ locks tightly onto one high-density mode of $P$ and sets $q_\theta(x) = 0$ elsewhere (sharp outputs in Variational Inference & RLHF policy optimization, at the cost of diversity collapse). |

### Mutual Information

The **Mutual Information** $I(X; Y)$ quantifies total statistical dependence (linear and nonlinear) between random variables $X$ and $Y$:

$$
I(X; Y) = D_{\mathrm{KL}}(P_{X,Y} \| P_X \otimes P_Y) = H(X) - H(X \mid Y) = H(Y) - H(Y \mid X) \ge 0
$$

Unlike Pearson correlation (which can be zero even when $Y = X^2$), $I(X; Y) = 0$ if and only if $X$ and $Y$ are strictly independent ($P_{X,Y} = P_X P_Y$). Modern contrastive representation objectives (such as InfoNCE) maximize tractable variational lower bounds on $I(Z_1; Z_2)$ across augmented views.

```mermaid
flowchart LR
    DATA["True Data Process P(X, Y)"] -->|"Empirical Sample D"| NLL["Minimize Empirical Cross-Entropy H(P_hat, Q_theta)"]
    NLL -->|"Equivalent to"| FKL["Forward KL D_KL(P_hat || Q_theta): Mass-Covering MLE"]
    FKL -->|"+ Log-Prior log p(theta)"| MAP["MAP Estimation (Gaussian -> L2, Laplace -> L1)"]
    DATA -->|"Unnormalized Target / Reward P"| RKL["Reverse KL D_KL(Q_theta || P): Mode-Seeking VI & RLHF"]
```

---

## 4. Statistical Inference, Multiple Testing, and A/B Testing Pitfalls

### Confidence Intervals, Hypothesis Testing, and Statistical Power

Let $\hat{\mu} = \frac{1}{n}\sum_{i=1}^n X_i$ estimate population mean $\mu$ with finite variance $\sigma^2$. By the **Central Limit Theorem (CLT)**, $\sqrt{n}(\hat{\mu} - \mu)/\hat{\sigma} \xrightarrow{d} \mathcal{N}(0, 1)$, yielding the asymptotic $(1 - \alpha)$ **confidence interval** $\hat{\mu} \pm z_{1-\alpha/2} \frac{\hat{\sigma}}{\sqrt{n}}$. Frequentist coverage means that if the sampling experiment were repeated infinitely many times, $(1 - \alpha)$ of the constructed intervals would trap the fixed true parameter $\mu$. When metrics are skewed ratios or quantiles (e.g., p99 latency or revenue per user), analytical variance formulas fail or require the Delta method; **non-parametric bootstrap resampling** approximates the sampling distribution directly.

In a two-sided hypothesis test of $H_0: \Delta = \mu_B - \mu_A = 0$ against $H_1: \Delta \neq 0$:

- **Type I Error ($\alpha$)**: Rejecting $H_0$ when $H_0$ is true (false positive launch).
- **Type II Error ($\beta$)**: Failing to reject $H_0$ when true effect $\Delta_{\text{true}} \neq 0$ exists (missed winner).
- **Statistical Power ($1 - \beta$)**: Probability of detecting a Minimum Detectable Effect ($\mathrm{MDE} = |\Delta|$). For two equal-sized arms of size $n$ per arm and pooled variance $\sigma^2$, required per-arm sample size is:

$$
n \approx \frac{2\left(z_{1 - \alpha/2} + z_{1 - \beta}\right)^2 \sigma^2}{\mathrm{MDE}^2}
$$

Notice the quadratic penalty: halving the MDE you wish to detect requires **$4\times$** the traffic! At standard $\alpha = 0.05$ ($z_{0.975} = 1.96$) and $80\%$ power ($z_{0.80} = 0.84$), the numerator multiplier $2(1.96 + 0.84)^2 \approx 15.68$, giving the rapid mental estimate $n \approx 16 \sigma^2 / \mathrm{MDE}^2$.

### Multiple Hypothesis Testing: Bonferroni vs. Benjamini-Hochberg

Testing $m$ metrics or user segments independently at $\alpha = 0.05$ inflates the probability of at least one false positive to $1 - (1 - 0.05)^m$ ($92.3\%$ for $m = 50$):

1. **Bonferroni Correction (FWER $\le \alpha$)**: Rejects $H_{0,i}$ only if $p_i \le \alpha / m$. Guarantees strict Family-Wise Error Rate control even under arbitrary correlation, at the cost of severe power loss for large $m$.
2. **Benjamini-Hochberg (FDR $\le q$)**: Sort $p$-values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$, find the largest index $k^* = \max\{k : p_{(k)} \le \frac{k}{m} q\}$, and reject all $H_{0,(1)}, \dots, H_{0,(k^*)}$. Controls the expected fraction of false discoveries among rejected hypotheses, preserving dramatically higher statistical power in multi-metric dashboards and genomics/feature screening.

### Production A/B Testing Failure Modes

1. **Continuous Peeking ($p$-Hacking by Stopping Early)**: Checking a dashboard daily and shipping as soon as $p < 0.05$ violates fixed-horizon frequentist assumptions, inflating effective Type I error from $5\%$ to $20\%\text{--}30\%$. Always commit to the pre-computed sample size $n$ upfront, or use **always-valid sequential testing** (mixture Sequential Probability Ratio Tests, mSPRT) / O'Brien-Fleming alpha-spending boundaries.
2. **Sample Ratio Mismatch (SRM)**: Before inspecting any conversion or revenue metric, run a Pearson $\chi^2$ goodness-of-fit test comparing observed user counts $(N_A, N_B)$ against the configured allocation $(p_A, p_B)$. An SRM ($p_{\mathrm{SRM}} < 0.001$, e.g., $50.4\%$ vs. $49.6\%$ over $10^6$ users) proves randomization broke—typically caused by slower treatment latency causing client-side timeouts before logging, bot traffic skew, or non-orthogonal hash salts. **Never trust lift metrics from an experiment failing SRM.**
3. **CUPED Variance Reduction**: Pre-experiment user metric $X$ (strictly measured *before* randomization so $\mathbb{E}[X_B] = \mathbb{E}[X_A]$) enables **CUPED** (*Controlled-experiment Using Pre-Experiment Data*): $\tilde{Y}_i = Y_i - \theta^*(X_i - \bar{X})$ with optimal regression coefficient $\theta^* = \mathrm{Cov}(Y, X) / \mathrm{Var}(X)$. CUPED is unbiased ($\mathbb{E}[\tilde{Y}_B - \tilde{Y}_A] = \mathbb{E}[Y_B - Y_A]$) while shrinking variance to $\mathrm{Var}(\tilde{Y}) = \mathrm{Var}(Y)(1 - \rho_{XY}^2)$—cutting required runtime in half whenever $\rho_{XY} \approx 0.71$!
4. **Network & Marketplace Interference (SUTVA Violation)**: Standard $t$-tests assume one unit's treatment does not affect another unit's outcome (*Stable Unit Treatment Value Assumption*). In social graphs, rideshare dispatch, or shared ad auctions, treatment users cannibalize supply from control users in the same market, biasing lift by $2\times$ or more. Mitigate via **geo-cluster randomization**, ego-network clustering, or **time-switchback** designs.
5. **Simpson's Paradox**: Treatment $B$ can outperform Control $A$ inside *every individual stratum* (both desktop and mobile users convert higher on $B$), yet appear worse in the *pooled aggregate* if $B$ received a higher proportion of low-converting mobile traffic (e.g., phased regional ramp). Always check $p$-values (recall a $p$-value is $P(|T| \ge |t_{\mathrm{obs}}| \mid H_0)$, *never* $P(H_0 \mid \text{data})$!) alongside stratified pre-treatment cohort weights.

---

## 5. Reference Implementation: KL Asymmetry, Power, CUPED, SRM & FDR

```python
import math
import numpy as np


def forward_vs_reverse_kl_gaussian_fit() -> dict[str, tuple[float, float]]:
    """Compare Forward KL (mean-seeking) vs. Reverse KL (mode-seeking) fitting N(mu, s^2) to bimodal P."""
    grid = np.linspace(-8.0, 8.0, 2001)
    dx = float(grid[1] - grid[0])
    # Equal bimodal Gaussian mixture centered at -3 and +3
    p = 0.5 * np.exp(-0.5 * ((grid + 3.0) / 0.7) ** 2) + 0.5 * np.exp(-0.5 * ((grid - 3.0) / 0.7) ** 2)
    p /= np.sum(p) * dx

    # Forward KL D_KL(P || Q) closed-form MLE moments: matches global mean (0.0) and wide variance!
    mu_fwd = float(np.sum(grid * p) * dx)
    std_fwd = float(np.sqrt(np.sum(((grid - mu_fwd) ** 2) * p) * dx))

    # Reverse KL D_KL(Q || P) grid search around positive mode: locks tightly onto +3.0 mode!
    best_rkl, mu_rev, std_rev = float("inf"), 0.0, 1.0
    for mu_c in np.linspace(0.0, 4.0, 81):
        for std_c in np.linspace(0.4, 3.5, 63):
            q = np.exp(-0.5 * ((grid - mu_c) / std_c) ** 2)
            q /= np.sum(q) * dx
            mask = q > 1e-14
            rkl = float(np.sum(q[mask] * np.log(q[mask] / np.clip(p[mask], 1e-15, None))) * dx)
            if rkl < best_rkl:
                best_rkl, mu_rev, std_rev = rkl, float(mu_c), float(std_c)
    return {"forward_kl_mu_std": (mu_fwd, std_fwd), "reverse_kl_mu_std": (mu_rev, std_rev)}


def normal_ppf(p: float) -> float:
    """Rational Acklam-Beasley-Springer-Moro style inverse normal CDF approximation (or erfinv)."""
    # Exact relationship via inverse error function approximations using binary search on math.erf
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


def benjamini_hochberg(p_values: np.ndarray, fdr_q: float = 0.05) -> np.ndarray:
    """Return boolean mask of hypotheses rejected under Benjamini-Hochberg FDR control."""
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    thresholds = (np.arange(1, m + 1) / m) * fdr_q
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
    print("KL asymmetry:", forward_vs_reverse_kl_gaussian_fit())
    print("Per-arm N (std=0.4, MDE=0.01):", required_sample_size_per_arm(0.4, 0.01))
    print("SRM audit (504500 vs 495500):", check_srm_chi2(504_500, 495_500))
    pvals = np.array([0.001, 0.012, 0.021, 0.044, 0.18, 0.65])
    print("BH rejections (q=0.05):", benjamini_hochberg(pvals, fdr_q=0.05))
```

---

**Navigation:** Previous: [Chapter 1.1: Linear Algebra & Matrix Calculus](./01-linear-algebra-and-calculus.md) | Part Index: [Part I: Mathematical & Data Foundations](../01-foundations/README.md) | Next: [Chapter 1.3: Data-Centric ML, EDA & Problem Framing](./03-data-centric-ml-eda-and-problem-framing.md)
