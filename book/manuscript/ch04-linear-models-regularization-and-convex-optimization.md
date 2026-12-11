# Chapter 4: Linear Models, Sparsity Geometry, and Convex Optimization

Inside a real-time advertising exchange handling $450{,}000$ bid requests per second, each incoming auction allows $2.0\text{ milliseconds}$ of CPU wall-clock budget to score $120$ eligible campaigns across $50\text{ million}$ hashed categorical cross-features (`publisher_id x app_bundle x hour_bucket`). Evaluating even a compact three-layer multilayer perceptron or a five-hundred-tree gradient-boosted ensemble across that sparse fifty-million-dimensional representation blows through L3 processor cache and violates tail-latency service-level agreements before network serialization finishes. Deploying an Elastic-Net-regularized logistic Generalized Linear Model (`GLM`) transforms the physics of serving: proximal $L_1$ soft-thresholding drives $94\%$ of noisy cross-feature weights identically to zero during training, shrinking the active parameter table to three million non-zero floats that stream out of cache via a sparse inner product in under twelve microseconds per candidate—while $L_2$ curvature guarantees a unique, globally convex log-odds solution calibrated directly to expected auction clearing prices.

Linear and generalized linear models are far more than introductory baselines. They anchor microsecond production scoring, causal econometrics, linear probing of frozen foundation models, and the entire theoretical apparatus of first- and second-order convex optimization upon which modern deep learning preconditioners are built.

## 4.1 Ordinary Least Squares, Solver Architecture, and Gauss-Markov Theory

Given design matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ (with an unpenalized intercept $b$ absorbed cleanly by centering columns $\mathbf{X}_c = \mathbf{X} - \mathbf{1}_n\bar{\mathbf{x}}^\top$ and targets $\mathbf{y}_c = \mathbf{y} - \bar{y}\mathbf{1}_n$) and continuous response $\mathbf{y} \in \mathbb{R}^n$, *Ordinary Least Squares (`OLS`)* minimizes empirical squared risk $\mathcal{L}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$. Setting the column gradient $\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) = \mathbf{0}$ recovers the *Normal Equations*:

$$
\mathbf{X}^\top\mathbf{X}\hat{\mathbf{w}}_{\mathrm{OLS}} = \mathbf{X}^\top\mathbf{y} \quad \Longrightarrow \quad \hat{\mathbf{w}}_{\mathrm{OLS}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y} \quad (\text{when }\mathrm{rank}(\mathbf{X}) = d)
$$

As proved in Chapter 1, writing $(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ on paper never justifies executing `np.linalg.inv(X.T @ X) @ (X.T @ y)` in software. Explicitly multiplying $\mathbf{X}^\top\mathbf{X}$ squares the condition number to $\kappa(\mathbf{X})^2$, destroying precision under multicollinearity. Production least-squares libraries select among four numerical architectures according to density, rank, and dimensionality:

| Least-Squares Solver | Matrix Factorization / Kernel | Leading FLOPs | Effective Conditioning | Production Deployment Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Normal Eqs + Cholesky** | $\mathbf{X}^\top\mathbf{X} = \mathbf{L}\mathbf{L}^\top$ | $nd^2 + \frac{1}{3}d^3$ | $\kappa(\mathbf{X})^2$ (**squared**) | Safe *only* when $\kappa(\mathbf{X}) \ll 10^3$ or under strong Ridge damping $n\lambda\mathbf{I}_d$. |
| **Householder QR** | $\mathbf{X} = \mathbf{Q}\mathbf{R} \implies \mathbf{R}\hat{\mathbf{w}} = \mathbf{Q}^\top\mathbf{y}$ | $2nd^2 - \frac{2}{3}d^3$ | $\kappa(\mathbf{X})$ | Standard backward-stable solver for dense full-rank tables ($d \le 5{,}000$). |
| **Thin SVD Pseudoinverse** | $\hat{\mathbf{w}} = \mathbf{V}_r\boldsymbol{\Sigma}_r^{-1}\mathbf{U}_r^\top\mathbf{y}$ | $O(nd\min(n, d))$ | $\kappa(\mathbf{X})$ | Default in `scipy.linalg.lstsq`; returns unique minimum-$L_2$-norm fit when rank-deficient. |
| **Krylov `LSQR`** | Golub-Kahan bidiagonal matvecs | $O\big(T \cdot \mathrm{nnz}(\mathbf{X})\big)$ | $O\big(\kappa(\mathbf{X})\big)$ iterations | Mandatory for web-scale sparse matrices ($d \ge 10^5$); never materializes dense $\mathbf{X}^\top\mathbf{X}$. |

This spectral distinction explains why `LSQR` dominates naive Conjugate Gradient on the Normal Equations (`CGNE`): by applying Golub-Kahan bidiagonalization directly to sparse matvecs $\mathbf{X}\mathbf{v}$ and $\mathbf{X}^\top\mathbf{u}$, `LSQR` avoids explicitly squaring $\mathbf{X}^\top\mathbf{X}$ in floating-point registers and converges in $O(\kappa(\mathbf{X}))$ steps.

Why does classical statistics celebrate unregularized `OLS`, whereas machine learning pipelines routinely abandon it for biased shrinkage? Assume data generation follows $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$ under the four *Gauss-Markov assumptions*: (1) parameter linearity $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$; (2) strict exogeneity $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{X}] = \mathbf{0}$; (3) full column rank $\mathrm{rank}(\mathbf{X}) = d$; and (4) spherical homoscedastic errors $\mathrm{Cov}(\boldsymbol{\epsilon} \mid \mathbf{X}) = \sigma^2\mathbf{I}_n$ (requiring *zero* normality assumption on $\boldsymbol{\epsilon}$). The *Gauss-Markov Theorem* proves that $\hat{\mathbf{w}}_{\mathrm{OLS}}$ is **BLUE** (*Best Linear Unbiased Estimator*): for every competing linear unbiased estimator $\tilde{\mathbf{w}} = \mathbf{C}\mathbf{y}$ ($\mathbf{C}\mathbf{X} = \mathbf{I}_d$), the covariance excess $\mathrm{Cov}(\tilde{\mathbf{w}} \mid \mathbf{X}) - \mathrm{Cov}(\hat{\mathbf{w}}_{\mathrm{OLS}} \mid \mathbf{X}) \succeq \mathbf{0}$ is PSD, where

$$
\mathrm{Cov}(\hat{\mathbf{w}}_{\mathrm{OLS}} \mid \mathbf{X}) = \sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}, \qquad \mathbb{E}\!\left[\|\hat{\mathbf{w}}_{\mathrm{OLS}} - \mathbf{w}^*\|_2^2 \,\Big|\, \mathbf{X}\right] = \sigma^2\mathrm{tr}\!\big((\mathbf{X}^\top\mathbf{X})^{-1}\big) = \sigma^2\sum_{j=1}^d \frac{1}{\sigma_j(\mathbf{X})^2}
$$

The rightmost spectral sum exposes the exact trap of insisting on zero bias. Whenever two features are nearly collinear, the smallest singular value $\sigma_{\min}(\mathbf{X}) \to 0$, driving $1/\sigma_{\min}(\mathbf{X})^2 \to \infty$ so unbiased parameter variance explodes! Regularization deliberately trades a tiny, controlled deterministic bias to crush that $1/\sigma_{\min}^2$ variance blowup.

## 4.2 Regularization Geometry: Ridge, Lasso Subgradients, Elastic Net, and the `alpha` Trap

*Ridge regression* ($L_2$ Tikhonov regularization) minimizes $\mathcal{L}_{\mathrm{Ridge}}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ ($\lambda > 0$). Adding $n\lambda\mathbf{I}_d$ shifts every eigenvalue of $\mathbf{X}^\top\mathbf{X}$ upward by $n\lambda$, ensuring strict positive definiteness ($\kappa = (\sigma_{\max}^2 + n\lambda)/(\sigma_{\min}^2 + n\lambda)$) even when $d \gg n$:

$$
\hat{\mathbf{w}}_{\mathrm{Ridge}} = (\mathbf{X}^\top\mathbf{X} + n\lambda\mathbf{I}_d)^{-1}\mathbf{X}^\top\mathbf{y} = \sum_{j=1}^r \left(\frac{\sigma_j}{\sigma_j^2 + n\lambda}\right)(\mathbf{u}_j^\top\mathbf{y})\,\mathbf{v}_j
$$

Directions with high singular energy ($\sigma_j^2 \gg n\lambda$) pass through nearly unattenuated, whereas noisy collinear directions ($\sigma_j^2 \ll n\lambda$) are damped aggressively toward zero. Because the $L_2$ ball $\|\mathbf{w}\|_2 \le r$ is a smooth hypersphere without corners, its outward normal cone at an axis intercept $r\mathbf{e}_1$ is a single measure-zero ray $\{\gamma\mathbf{e}_1 : \gamma \ge 0\}$; elliptical loss contours almost surely touch the sphere off-axis, shrinking weights smoothly without producing exact zeros.

*Lasso* ($L_1$ regularization) minimizes the nonsmooth convex objective $\mathcal{F}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda\|\mathbf{w}\|_1$. Its corresponding constraint region $\|\mathbf{w}\|_1 \le r$ is a polyhedral cross-polytope whose sharp vertices sit directly on coordinate axes $\pm r\mathbf{e}_j$. At vertex $r\mathbf{e}_1$, the outward normal cone spans an entire $(d-1)$-dimensional solid wedge $\{\mathbf{g} \in \mathbb{R}^d : |g_j| \le g_1\;\forall j \ge 2\}$ of positive measure, capturing a broad family of elliptical loss gradients and locking coordinates identically to zero! Algebraically, $|w_j|$ is governed by the convex *subdifferential* $\partial |w_j| = \{-1\}$ for $w_j < 0$, $\{+1\}$ for $w_j > 0$, and the closed interval $[-1, +1]$ at $w_j = 0$. Fermat's optimality rule $\mathbf{0} \in \partial\mathcal{F}(\hat{\mathbf{w}})$ forces $\hat{w}_j = 0$ whenever partial residual correlation satisfies $\frac{1}{n}\big|\mathbf{x}_{:,j}^\top(\mathbf{y} - \mathbf{X}_{-j}\hat{\mathbf{w}}_{-j})\big| \le \lambda$. Splitting smooth loss $g(\mathbf{w})$ from $\lambda\|\mathbf{w}\|_1$ via proximal gradient descent applies gradient step $\mathbf{z} = \mathbf{w}_t - \eta\nabla g(\mathbf{w}_t)$ followed by the closed-form *Soft-Thresholding Operator*:

$$
\big[S_{\eta\lambda}(\mathbf{z})\big]_j = \arg\min_{w_j \in \mathbb{R}}\left\{\frac{1}{2}(w_j - z_j)^2 + \eta\lambda |w_j|\right\} = \mathrm{sign}(z_j)\max\big(|z_j| - \eta\lambda,\; 0\big)
$$

Pure Lasso exhibits two structural weaknesses: when $d > n$, polyhedral vertex geometry restricts Lasso to selecting at most $n$ non-zero features before saturating; and across tightly correlated feature pairs ($\rho_{jk} \approx 0.98$), Lasso lacks strict convexity and selects one twin arbitrarily across bootstrap draws. *Elastic Net* resolves both pathologies by blending $\frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda\big(\alpha\|\mathbf{w}\|_1 + \frac{1-\alpha}{2}\|\mathbf{w}\|_2^2\big)$ ($\alpha \in (0, 1)$), rounding polytope edges just enough to group correlated twins and unlock $>n$ active predictors while preserving sharp axial corners for exact sparsity.

```mermaid
flowchart LR
    LOSS["Elliptical Loss Contours L(w) = c"] --> L1["L1 Ball norm_1(w) <= r: Polyhedral Cross-Polytope"]
    LOSS --> L2["L2 Ball norm_2(w) <= r: Smooth Isotropic Hypersphere"]
    L1 -->|"Wide (d-1)-dim normal cone at axis vertex +/- r e_j"| SPARSE["Exact Coordinate Sparsity (w_j = 0)"]
    L2 -->|"Single-ray radial normal w / norm_2(w) off-axis"| DENSE["Dense Spectral Shrinkage (w_j != 0)"]
```

Figure 4.1 contrasts these two constraint geometries directly against identical elliptical least-squares contours, showing how the polyhedral $L_1$ normal cone captures loss gradients at an exact coordinate-zero vertex while the smooth $L_2$ circle touches tangentially off-axis.

![Figure 4.1 — Polyhedral L1 Normal-Cone Sparsity vs. Smooth L2 Isotropy](../figures/fig04_l1_l2_geometry.svg)

Engineers moving between mathematical papers and Python production code must guard against a notorious API discrepancy: **`scikit-learn`'s inconsistent sample-size scaling across linear estimators**. Comparing numeric `alpha` values directly between `Ridge` and `Lasso`—or refitting `Ridge(alpha)` and `LogisticRegression(C)` on $100\%$ of training data after $K$-fold cross-validation without rescaling `alpha` by $K/(K-1)$ (and `C` by $(K-1)/K$)—alters effective regularization strength in production:

| `scikit-learn` Estimator | Exact Objective Minimized by Library | Mapping to Sample-Invariant $\lambda$ | $K$-Fold CV ($n_{\mathrm{fold}}$) to Full Refit ($n$) Rule |
| :--- | :--- | :--- | :--- |
| `Lasso(alpha)` | $\frac{1}{2n}\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert_2^2 + \alpha_{\mathrm{Lasso}}\lVert\mathbf{w}\rVert_1$ | $\alpha_{\mathrm{Lasso}} = \lambda$ ($n$-invariant) | Keep `alpha` unchanged ($\alpha_{\mathrm{full}} = \alpha_{\mathrm{fold}}$). |
| `ElasticNet(alpha, l1_ratio)` | $\frac{1}{2n}\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert_2^2 + \alpha\big(\rho\lVert\mathbf{w}\rVert_1 + \frac{1-\rho}{2}\lVert\mathbf{w}\rVert_2^2\big)$ | $\alpha_{\mathrm{EN}} = \lambda$ ($n$-invariant) | Keep `alpha` and `l1_ratio` unchanged. |
| `Ridge(alpha)` | $\lVert\mathbf{y}-\mathbf{X}\mathbf{w}\rVert_2^2 + \alpha_{\mathrm{Ridge}}\lVert\mathbf{w}\rVert_2^2$ (unaveraged!) | $\alpha_{\mathrm{Ridge}} = n\lambda$ | Multiply by $n / n_{\mathrm{fold}} = K / (K - 1)$. |
| `LogisticRegression(C)` | $\sum_{i=1}^n \ell_{\mathrm{BCE},i} + \frac{1}{2C}\lVert\mathbf{w}\rVert_2^2$ (unaveraged!) | $C = \frac{1}{n\lambda}$ | Multiply $C$ by $n_{\mathrm{fold}} / n = (K - 1) / K$. |

## 4.3 Generalized Linear Models and Global Convexity of Logistic Regression

A *Generalized Linear Model (`GLM`)* links linear predictor $\eta_i = \mathbf{w}^\top\mathbf{x}_i + b$ to conditional expectation $\mu_i = \mathbb{E}[y_i \mid \mathbf{x}_i]$ via an invertible canonical link $g(\mu_i) = \eta_i$ paired with an exponential-family noise law: identity link with Gaussian noise yields `OLS`; log link $\ln\mu_i = \eta_i$ with Poisson counts models arrival rates; logit link $\ln\frac{p_i}{1 - p_i} = \eta_i$ with Bernoulli outcomes yields *Logistic Regression*; and softmax link with Categorical outcomes yields multinomial classification.

For binary targets $y_i \in \{0, 1\}$ and $p_i = \sigma(\mathbf{w}^\top\mathbf{x}_i) = \big(1 + \exp(-\mathbf{w}^\top\mathbf{x}_i)\big)^{-1}$ (satisfying $\sigma'(z) = \sigma(z)(1 - \sigma(z))$), minimizing sample-averaged Binary Cross-Entropy

$$
\mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = -\frac{1}{n}\sum_{i=1}^n \big[y_i\ln p_i + (1 - y_i)\ln(1 - p_i)\big] = \frac{1}{n}\sum_{i=1}^n \Big[\ln\big(1 + \exp(\mathbf{w}^\top\mathbf{x}_i)\big) - y_i\mathbf{w}^\top\mathbf{x}_i\Big]
$$

produces gradient $\nabla_{\mathbf{w}}\mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top(\mathbf{p} - \mathbf{y})$ and exact Hessian

$$
\mathbf{H}(\mathbf{w}) = \nabla_{\mathbf{w}}^2 \mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top\mathbf{D}\mathbf{X}, \qquad \mathbf{D} = \mathrm{diag}\!\big(p_1(1 - p_1), \dots, p_n(1 - p_n)\big)
$$

Global convexity follows immediately: for every finite logit, $p_i \in (0, 1) \implies 0 < D_{ii} = p_i(1 - p_i) \le \frac{1}{4}$. For any test vector $\mathbf{v} \in \mathbb{R}^d$, $\mathbf{v}^\top\mathbf{H}(\mathbf{w})\mathbf{v} = \frac{1}{n}\sum_{i=1}^n p_i(1 - p_i)(\mathbf{x}_i^\top\mathbf{v})^2 \ge 0$, proving $\mathbf{H}(\mathbf{w}) \succeq \mathbf{0}$ everywhere on $\mathbb{R}^d$. A subtle degeneracy arises, however, under *complete linear separation* ($y_i = 1 \iff \mathbf{w}_0^\top\mathbf{x}_i > 0$): without regularization, $\mathcal{L}_{\mathrm{BCE}}(c\mathbf{w}_0) \to 0$ only as scale $c \to +\infty$, causing unpenalized Newton iterates to diverge and standard errors to explode (*Hauck-Donner phenomenon*). Adding $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ ($\lambda > 0$) lifts curvature to $\mathbf{H}(\mathbf{w}) + \lambda\mathbf{I}_d \succeq \lambda\mathbf{I}_d \succ \mathbf{0}$, guaranteeing $\lambda$-strong convexity and a unique, finite, well-calibrated global minimizer.

## 4.4 First- and Second-Order Convex Optimization: From Lipschitz Bounds to `FISTA` and `IRLS`

Let differentiable convex objective $f: \mathbb{R}^d \to \mathbb{R}$ possess *$L$-Lipschitz continuous gradients*, $\|\nabla f(\mathbf{u}) - \nabla f(\mathbf{v})\|_2 \le L\|\mathbf{u} - \mathbf{v}\|_2$ (equivalently $\nabla^2 f(\mathbf{w}) \preceq L\mathbf{I}_d$; for `OLS` $L = \frac{1}{n}\|\mathbf{X}\|_2^2$, and for $L_2$-regularized Logistic Regression $L \le \frac{1}{4n}\|\mathbf{X}\|_2^2 + \lambda$ since $D_{ii} \le 1/4$). Integrating the fundamental theorem of calculus yields the quadratic *Descent Lemma* at step $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\nabla f(\mathbf{w}_t)$:

$$
f\big(\mathbf{w}_t - \eta\nabla f(\mathbf{w}_t)\big) \le f(\mathbf{w}_t) - \eta\!\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{w}_t)\|_2^2
$$

Choosing $0 < \eta \le \frac{1}{L}$ guarantees monotonic loss reduction of at least $\frac{\eta}{2}\|\nabla f(\mathbf{w}_t)\|_2^2$ per step (whereas $\eta > 2/L$ diverges). When $f$ is also $\mu$-strongly convex ($\nabla^2 f(\mathbf{w}) \succeq \mu\mathbf{I}_d$), the optimization condition number $\kappa = L/\mu$ separates six canonical solver families:

| Convex Optimizer | Core Iteration Rule | Per-Step FLOPs | Rate ($\mu$-Strongly Convex) | Optimal Production Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Full-Batch GD** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\nabla f(\mathbf{w}_t),\;\eta \le 1/L$ | $O(nd)$ | Linear $O\big((1 - 1/\kappa)^t\big)$ | Small dense tables & gradient sanity checks. |
| **Mini-Batch SGD** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta_t\hat{\mathbf{g}}_B(\mathbf{w}_t)$ | $O(Bd)$ | Sublinear $O\big(1/(\mu t)\big)$ | Streaming / massive $n > 10^7$ datasets (`SAGA` restores linear rate). |
| **Polyak Heavy-Ball** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\nabla f(\mathbf{w}_t) + \beta(\mathbf{w}_t - \mathbf{w}_{t-1})$ | $O(nd)$ | Local / quadratic $O\big((1 - 1/\sqrt{\kappa})^t\big)$ | Strictly quadratic subproblems; can cycle globally on general GLMs. |
| **Nesterov (`NAG` / `FISTA`)** | $\mathbf{y}_t = \mathbf{w}_t + \beta_t(\mathbf{w}_t - \mathbf{w}_{t-1});\;\mathbf{w}_{t+1} = \mathrm{prox}_{\eta h}(\mathbf{y}_t - \eta\nabla f(\mathbf{y}_t))$ | $O(nd)$ | **Global optimal** $O\big((1 - 1/\sqrt{\kappa})^t\big)$ | Ill-conditioned smooth GLMs and nonsmooth $L_1$/Elastic-Net (`FISTA`). |
| **Newton-Raphson (`IRLS`)** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha_t\mathbf{H}(\mathbf{w}_t)^{-1}\nabla f(\mathbf{w}_t)$ | $O(nd^2 + d^3)$ | **Quadratic** $\|\mathbf{e}_{t+1}\| \le C\|\mathbf{e}_t\|^2$ | Compact GLMs ($d \le 500$); converges to $10^{-8}$ in $5\text{--}8$ damped steps. |
| **Quasi-Newton (`L-BFGS`)** | Two-loop rank-2 inverse-Hessian from last $m \approx 10$ pairs | $O(nd + md)$ | Superlinear ($O(md)$ RAM) | Default medium-scale smooth GLM solver ($d \le 10^5$). |

Understanding *why Nesterov lookahead outperforms Polyak Heavy-Ball globally* illuminates modern optimizer design. Polyak Heavy-Ball evaluates $\nabla f(\mathbf{w}_t)$ at the *current* iterate before adding momentum $\beta(\mathbf{w}_t - \mathbf{w}_{t-1})$; while optimal on pure quadratics, on non-quadratic $L$-smooth $\mu$-strongly convex losses (such as saturated logistic tails) it can overshoot and enter limit cycles (Lessard et al., 2016). **Nesterov Accelerated Gradient (`NAG`)** extrapolates momentum *first* to lookahead point $\mathbf{y}_t$ and evaluates $\nabla f(\mathbf{y}_t)$ *there*, sensing rising curvature ahead of time to brake overshoot and achieve the Nemirovski-Yudin optimal global $O((1 - 1/\sqrt{\kappa})^t)$ rate (and $O(1/t^2)$ when $\mu = 0$). Combining `NAG` with `soft_threshold` yields **FISTA** (*Fast Iterative Shrinkage-Thresholding Algorithm*); pairing FISTA with *O'Donoghue-Candès adaptive gradient restart* (resetting momentum whenever $(\mathbf{z}_t - \mathbf{w}_{t+1})^\top(\mathbf{w}_{t+1} - \mathbf{w}_t) > 0$) eliminates underdamped ripples, while stopping on the true KKT composite gradient mapping $\|(\mathbf{z}_t - \mathbf{w}_{t+1})/\eta\|_2 \le \mathrm{tol}\cdot\max(1, \|\mathbf{z}_t\|_2)$ prevents premature termination when small $\eta$ masks unfinished convergence.

### Worked Numerical Example 4.1 — Step-Size Bounds and Acceleration Speedup

Suppose we fit $L_2$-regularized logistic regression ($\lambda = 10^{-3}$) on $n = 2{,}500$ rows whose design matrix has leading singular value $\sigma_{\max}(\mathbf{X}) = 100$. Because $p_i(1 - p_i) \le 0.25$, the smooth Lipschitz constant is bounded by $L = \frac{1}{4n}\sigma_{\max}(\mathbf{X})^2 + \lambda = \frac{10{,}000}{10{,}000} + 0.001 = 1.001$, giving guaranteed safe gradient step size $\eta = 1/L \approx 0.9990$. Strong convexity has floor $\mu = \lambda = 10^{-3}$, yielding condition ratio $\kappa = L/\mu = 1.001 / 0.001 = 1{,}001$. To shrink initial suboptimality by $10^{-6}$ ($\ln(10^6) \approx 13.8155$), unaccelerated full-batch Gradient Descent requires roughly $\kappa\ln(10^6) \approx 1{,}001 \times 13.8155 \approx 13{,}829$ passes over the dataset, whereas Nesterov `NAG` requires roughly $\sqrt{\kappa}\ln(10^6) \approx 31.6386 \times 13.8155 \approx 437$ passes—a **$31.6\times$ reduction in training epochs** at identical $O(nd)$ cost per pass! If $d = 80$ is compact, damped `Newton-IRLS` forms the $80 \times 80$ weighted Hessian in $O(nd^2)$ FLOPs and reaches $10^{-8}$ accuracy in just $6$ iterations.

### Listing 4.1 — Restarted KKT-Checked FISTA Elastic Net and Armijo-Damped Newton-IRLS Logistic GLM

```python
import numpy as np


def soft_threshold(z: np.ndarray, tau: float) -> np.ndarray:
    """Closed-form proximal mapping for tau * ||w||_1."""
    return np.sign(z) * np.maximum(np.abs(z) - tau, 0.0)


def fit_fista_elastic_net(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 0.05,
    l1_ratio: float = 0.7,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Accelerated Proximal Gradient (FISTA) Elastic Net with adaptive restart & KKT stopping."""
    n, d = X.shape
    x_mean, y_mean = np.mean(X, axis=0), float(np.mean(y))
    Xc, yc = X - x_mean, y - y_mean

    l2_reg = lam * (1.0 - l1_ratio)
    l1_reg = lam * l1_ratio
    s_max = float(np.linalg.svd(Xc, compute_uv=False)[0])
    eta = 1.0 / ((s_max**2) / n + l2_reg)

    w = np.zeros(d, dtype=np.float64)
    z = w.copy()
    t_k = 1.0

    for _ in range(max_iter):
        grad_smooth = (Xc.T @ (Xc @ z - yc)) / n + l2_reg * z
        w_next = soft_threshold(z - eta * grad_smooth, eta * l1_reg)
        # True KKT composite gradient mapping norm ||(z - w_next)/eta||_2
        if np.linalg.norm(w_next - z) <= tol * eta * max(1.0, float(np.linalg.norm(z))):
            w = w_next
            break
        # O'Donoghue-Candes (2015) adaptive gradient restart
        if float((z - w_next) @ (w_next - w)) > 0.0:
            z = w_next.copy()
            t_k = 1.0
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * (t_k**2)))
            z = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            t_k = t_next
        w = w_next

    return w, y_mean - float(x_mean @ w)


def fit_logistic_newton_irls(
    X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-2, max_iter: int = 25, tol: float = 1e-7
) -> tuple[np.ndarray, float]:
    """Damped Newton-Raphson (IRLS) L2-logistic regression with unpenalized bias and Armijo search."""
    n, d = X.shape
    X_aug = np.column_stack([X, np.ones(n)])
    pen = np.diag(np.append(np.full(d, l2_reg), 0.0))
    theta = np.zeros(d + 1, dtype=np.float64)

    def obj(th: np.ndarray) -> float:
        raw = X_aug @ th
        return float(np.mean(np.logaddexp(0.0, raw) - y * raw) + 0.5 * (th @ (pen @ th)))

    for _ in range(max_iter):
        logits = np.clip(X_aug @ theta, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (X_aug.T @ (probs - y)) / n + pen @ theta
        d_diag = np.clip(probs * (1.0 - probs), 1e-9, 0.25)
        hess = (X_aug.T * d_diag) @ X_aug / n + pen
        step = np.linalg.solve(hess, grad)

        f0, slope, alpha = obj(theta), float(grad @ step), 1.0
        while alpha > 1e-8 and obj(theta - alpha * step) > f0 - 1e-4 * alpha * slope:
            alpha *= 0.5

        theta -= alpha * step
        if alpha * float(np.linalg.norm(step)) <= tol:
            break
    return theta[:d], float(theta[d])


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    X_sim = rng.standard_normal((320, 12))
    w_star = np.array([2.2, -1.6, 0.9] + [0.0] * 9)
    w_en, b_en = fit_fista_elastic_net(X_sim, X_sim @ w_star + 0.4 + 0.1 * rng.standard_normal(320))
    y_cls = (X_sim @ w_star + 0.4 > 0.0).astype(float)
    w_lr, b_lr = fit_logistic_newton_irls(X_sim, y_cls)
    assert np.count_nonzero(w_en[3:]) <= 2 and np.all(np.sign(w_lr[:3]) == np.sign(w_star[:3]))
    print("Active Elastic-Net coords:", int(np.count_nonzero(w_en)), "| Logistic top-3:", np.round(w_lr[:3], 3))
```

> **Production Postmortem — Unscaled Features Under L1/L2 Regularization:** A mortgage credit-scoring service replaced an unregularized GLM with an Elastic-Net logistic pipeline to prune forty candidate ratios down to a regulator-auditable core set. Upstream ETL passed `annual_income_usd` in raw dollars ($\sigma \approx 45{,}000$) alongside `debt_to_income_ratio` as a decimal fraction ($\sigma \approx 0.14$), and concatenated an explicit constant `1.0` column directly into `X` with `fit_intercept=False`. Because neither $\|\mathbf{w}\|_1$ nor $\|\mathbf{w}\|_2^2$ is scale-invariant, moving predicted log-odds by $+0.5$ required a minuscule weight $w_{\mathrm{inc}} \approx 1.1 \times 10^{-5}$ on raw dollar income—incurring virtually zero $L_1$ penalty—while requiring $w_{\mathrm{dti}} \approx 3.6$ on `debt_to_income_ratio`, which incurs a $320{,}000\times$ heavier penalty per unit standardized effect! Soft-thresholding zeroed `debt_to_income_ratio` completely at moderate $\lambda$, while penalizing the manual intercept column pulled average predicted default probabilities $40\%$ above true base prevalence. Enforcing fold-scoped `z`-score standardization across all continuous inputs prior to penalized fitting—and keeping the intercept strictly unpenalized—restored both calibration and domain-valid feature selection.

## Key Engineering Takeaways

1. **Match least-squares solvers to conditioning and sparsity:** Use Householder QR or thin SVD on dense tables and Golub-Kahan `LSQR` ($O(\kappa(\mathbf{X}))$ steps) on large sparse matrices, avoiding squared $\kappa(\mathbf{X})^2$ normal equations unless strongly $L_2$-damped.
2. **Biased spectral damping beats BLUE under multicollinearity:** Gauss-Markov guarantees `OLS` minimal variance among *unbiased* linear estimators, yet $\sum_j \sigma^2/\sigma_j(\mathbf{X})^2$ explodes when $\sigma_{\min} \to 0$; Ridge and Elastic Net trade slight bias for dramatic MSE reduction.
3. **Respect `scikit-learn` sample-size scaling and feature standardization:** Standardize features inside training folds, never penalize the intercept, and remember $\alpha_{\mathrm{Ridge}} = n\lambda$ and $C = 1/(n\lambda)$ scale with sample count $n$ whereas $\alpha_{\mathrm{Lasso}} = \lambda$ does not.
4. **Deploy Nesterov `FISTA` (with restart) for nonsmooth $L_1$ and `Newton-IRLS` / `L-BFGS` for smooth GLMs:** Lookahead gradients $\nabla f(\mathbf{y}_t)$ cut iteration complexity from $O(\kappa)$ to $O(\sqrt{\kappa})$ globally without Heavy-Ball cycling.

Linear models excel on high-dimensional sparse representations and monotonic trends, yet their global hyperplane bias cannot automatically carve irregular, non-additive feature interactions on heterogeneous tables. Chapter 5 crosses that boundary into axis-aligned recursive partitioning, second-order Gradient Boosted Decision Trees (`XGBoost`, `LightGBM`, `CatBoost`), and in-context Tabular Foundation Models (`TabPFN-v2`).

## Exercises

**Exercise 4.1 (Gauss-Markov Variance Explosion versus Ridge Shrinkage and `alpha` Rescaling):** Let a centered design matrix $\mathbf{X} \in \mathbb{R}^{500 \times 2}$ have singular values $\sigma_1 = 30$ and $\sigma_2 = 0.5$ aligned with canonical right singular axes $\mathbf{v}_1 = [1, 0]^\top, \mathbf{v}_2 = [0, 1]^\top$, true weights $\mathbf{w}^* = [1.0, 1.0]^\top$, and homoscedastic noise variance $\sigma^2 = 1.0$. (a) Compute exact expected squared parameter error $\mathbb{E}[\|\hat{\mathbf{w}}_{\mathrm{OLS}} - \mathbf{w}^*\|_2^2]$ for unbiased `OLS`. (b) Evaluate exact coordinate bias and variance of Ridge estimator $\hat{\mathbf{w}}_{\mathrm{Ridge}}$ at $\lambda = 0.005$ ($n\lambda = 2.5$), proving $\mathbb{E}[\|\hat{\mathbf{w}}_{\mathrm{Ridge}} - \mathbf{w}^*\|_2^2] < \mathbb{E}[\|\hat{\mathbf{w}}_{\mathrm{OLS}} - \mathbf{w}^*\|_2^2]$. (c) If 5-fold cross-validation ($n_{\mathrm{fold}} = 400$ training rows) selects `Ridge(alpha=2.0)` and `Lasso(alpha=0.005)` in `scikit-learn`, what exact `alpha` parameters must be passed when refitting on all $n = 500$ rows to maintain identical $\lambda$?

**Exercise 4.2 (Proximal Soft-Thresholding Proof and Exact Lasso Zeroing Threshold $\lambda_{\max}$):** (a) Using the convex subdifferential of $|w|$ across cases $w > 0$, $w < 0$, and $w = 0$, prove from $0 \in \partial_w\big[\frac{1}{2}(w - z)^2 + \tau|w|\big]$ ($\tau > 0$) that the unique minimizer is $S_\tau(z) = \mathrm{sign}(z)\max(|z| - \tau, 0)$. (b) For $\mathcal{F}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda\|\mathbf{w}\|_1$, derive the smallest penalty $\lambda_{\max}$ for which $\hat{\mathbf{w}} = \mathbf{0}$ satisfies $\mathbf{0} \in \partial\mathcal{F}(\mathbf{0})$, and compute $\lambda_{\max}$ numerically when $n = 100$ and $\mathbf{X}^\top\mathbf{y} = [18.0, -42.0, 25.0]^\top$.

**Exercise 4.3 (Logistic Smoothness Bound, Safe Step Size, and `NAG` Speedup):** Consider $L_2$-regularized logistic regression $\mathcal{L}(\mathbf{w}) = \mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ on $n = 1{,}000$ samples with $\sigma_{\max}(\mathbf{X}) = 200$ and $\lambda = 10^{-3}$. (a) Prove $\mu\mathbf{I}_d \preceq \nabla^2\mathcal{L}(\mathbf{w}) \preceq L\mathbf{I}_d$ with $\mu = \lambda$ and $L = \frac{1}{4n}\sigma_{\max}(\mathbf{X})^2 + \lambda$, and compute $L$, $\mu$, $\kappa = L/\mu$, and safe step size $\eta = 1/L$. (b) Estimate full-batch passes required to reduce error by $10^{-6}$ ($\ln 10^6 \approx 13.8155$) for Gradient Descent ($\kappa\ln 10^6$) versus Nesterov Accelerated Gradient ($\sqrt{\kappa}\ln 10^6$), and explain why evaluating $\nabla\mathcal{L}$ at lookahead $\mathbf{y}_t$ avoids Heavy-Ball overshoot.
