# Chapter 2.1: Linear Models, Convex Optimization & Regularization

Linear and generalized linear models (GLMs) form the bedrock of interpretable statistics, microsecond-latency serving, and convex optimization theory. Even inside billion-parameter foundation models, the final classification head, linear probe, and LoRA weight update reduce directly to regularized convex subproblems developed in this chapter.

---

## 1. Ordinary Least Squares, Numerical Solvers & Gauss-Markov Theory

Given design matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ (with an unpenalized intercept handled cleanly by centering $\mathbf{X}$ and $\mathbf{y}$) and continuous targets $\mathbf{y} \in \mathbb{R}^n$, **Ordinary Least Squares (OLS)** minimizes empirical squared risk $\mathcal{L}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2$. Setting the gradient $\nabla_{\mathbf{w}}\mathcal{L}(\mathbf{w}) = -\frac{1}{n}\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) = \mathbf{0}$ yields the **Normal Equations**:

$$
\mathbf{X}^\top \mathbf{X}\hat{\mathbf{w}}_{\mathrm{OLS}} = \mathbf{X}^\top \mathbf{y} \quad \Longrightarrow \quad \hat{\mathbf{w}}_{\mathrm{OLS}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y} \quad (\text{when }\mathrm{rank}(\mathbf{X}) = d)
$$

### Numerical Least-Squares Solver Architecture
Never blindly evaluate `np.linalg.inv(X.T @ X) @ X.T @ y` in production code:

| Solver Strategy | Factorization / Update | FLOP Complexity | Effective Conditioning | Production Guidance |
| :--- | :--- | :--- | :--- | :--- |
| **Normal Equations + Cholesky** | $\mathbf{X}^\top\mathbf{X} = \mathbf{L}\mathbf{L}^\top$ | $nd^2 + \frac{1}{3}d^3$ | $\kappa(\mathbf{X})^2$ (**squared!**) | Fast only when $\mathbf{X}$ is well-conditioned or heavily $L_2$-damped. |
| **Householder QR** | $\mathbf{X} = \mathbf{Q}\mathbf{R} \implies \mathbf{R}\hat{\mathbf{w}} = \mathbf{Q}^\top\mathbf{y}$ | $2nd^2 - \frac{2}{3}d^3$ | $\kappa(\mathbf{X})$ | Standard numerically stable solver for full-rank dense tables. |
| **Thin SVD Pseudoinverse** | $\hat{\mathbf{w}} = \mathbf{V}\boldsymbol{\Sigma}^\dagger\mathbf{U}^\top\mathbf{y}$ | $O(nd\min(n, d))$ | $\kappa(\mathbf{X})$ | `scipy.linalg.lstsq` default; returns min-$L_2$-norm fit if rank-deficient. |
| **Krylov Least Squares (`LSQR`)** | Golub-Kahan bidiagonal matvecs | $O(T \cdot \mathrm{nnz}(\mathbf{X}))$ | $O(\kappa(\mathbf{X}))$ steps (avoids explicitly squaring $\mathbf{X}^\top\mathbf{X}$ in floating point) | Mandatory for sparse high-dimensional matrices ($d \ge 10^5$). |

### The Gauss-Markov Theorem (BLUE) vs. Bias-Variance Trade-Off
Assume the data-generating process $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$ satisfies the four **Gauss-Markov assumptions**:
1. **Linearity in parameters:** $\mathbf{y} = \mathbf{X}\mathbf{w}^* + \boldsymbol{\epsilon}$.
2. **Strict exogeneity:** $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{X}] = \mathbf{0}$.
3. **Full column rank (no perfect collinearity):** $\mathrm{rank}(\mathbf{X}) = d$.
4. **Spherical errors (homoscedasticity & no autocorrelation):** $\mathrm{Cov}(\boldsymbol{\epsilon} \mid \mathbf{X}) = \sigma^2 \mathbf{I}_n$.

Under (1)–(4) (without requiring Gaussianity of $\boldsymbol{\epsilon}$!), $\hat{\mathbf{w}}_{\mathrm{OLS}}$ is **BLUE** (*Best Linear Unbiased Estimator*): for every other linear unbiased estimator $\tilde{\mathbf{w}} = \mathbf{C}\mathbf{y}$ satisfying $\mathbb{E}[\tilde{\mathbf{w}} \mid \mathbf{X}] = \mathbf{w}^*$, the covariance difference $\mathrm{Cov}(\tilde{\mathbf{w}}) - \mathrm{Cov}(\hat{\mathbf{w}}_{\mathrm{OLS}}) \succeq \mathbf{0}$ is positive semi-definite, where:

$$
\mathrm{Cov}(\hat{\mathbf{w}}_{\mathrm{OLS}} \mid \mathbf{X}) = \sigma^2 (\mathbf{X}^\top \mathbf{X})^{-1}, \qquad \mathbb{E}\!\left[\|\hat{\mathbf{w}}_{\mathrm{OLS}} - \mathbf{w}^*\|_2^2\right] = \sigma^2 \mathrm{Tr}\!\big((\mathbf{X}^\top \mathbf{X})^{-1}\big) = \sigma^2 \sum_{j=1}^d \frac{1}{\sigma_j(\mathbf{X})^2}
$$

**Why Biased Shrinkage Beats BLUE:** Inspect the rightmost sum! Whenever features are collinear ($\sigma_{\min}(\mathbf{X}) \to 0$), forcing zero bias causes $\mathrm{Var}(\hat{\mathbf{w}}_{\mathrm{OLS}}) \to \infty$. Regularization deliberately accepts a small deterministic bias to annihilate the $1/\sigma_{\min}^2$ variance explosion.

---

## 2. Regularization Geometry: Ridge, Lasso, Subgradients & Elastic Net

### Ridge Regression ($L_2$ Tikhonov Regularization)
Minimizing $\mathcal{L}_{\mathrm{Ridge}}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ ($\lambda > 0$, corresponding to an isotropic Gaussian prior $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$) shifts every eigenvalue of $\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ upward by $\lambda$, guaranteeing invertibility even when $d \gg n$:

$$
\hat{\mathbf{w}}_{\mathrm{Ridge}} = (\mathbf{X}^\top \mathbf{X} + n\lambda \mathbf{I}_d)^{-1}\mathbf{X}^\top \mathbf{y} = \sum_{j=1}^r \left(\frac{\sigma_j}{\sigma_j^2 + n\lambda}\right)(\mathbf{u}_j^\top \mathbf{y})\,\mathbf{v}_j
$$

Because the $L_2$ ball $\|\mathbf{w}\|_2 \le t$ is a smooth hypersphere with no corners, Ridge shrinks correlated weights smoothly toward each other without setting coordinates identically to zero.

### Lasso ($L_1$), Subgradients, and the Soft-Thresholding Operator
**Lasso** minimizes the nonsmooth convex objective $\mathcal{F}(\mathbf{w}) = \frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda \|\mathbf{w}\|_1$ (corresponding to an independent Laplace prior). Geometrically, elliptical loss contours expand until hitting the polyhedral $L_1$ cross-polytope $\|\mathbf{w}\|_1 \le t$, whose sharp vertices sit directly on coordinate axes—inducing **exact parameter sparsity**.

Because $|w_j|$ has a kink at $0$, optimality relies on the convex **subdifferential**:

$$
\partial |w_j| = \begin{cases} \{-1\} & \text{if } w_j < 0, \\ [-1, +1] & \text{if } w_j = 0, \\ \{+1\} & \text{if } w_j > 0. \end{cases}
$$

Fermat's optimality condition $\mathbf{0} \in \partial \mathcal{F}(\hat{\mathbf{w}})$ implies $\hat{w}_j = 0$ whenever the partial residual correlation satisfies $\frac{1}{n}\big|\mathbf{x}_{:,j}^\top (\mathbf{y} - \mathbf{X}_{-j}\hat{\mathbf{w}}_{-j})\big| \le \lambda$. Splitting smooth loss $g(\mathbf{w})$ and nonsmooth penalty $\lambda\|\mathbf{w}\|_1$ via **Proximal Gradient Descent (ISTA / FISTA)** applies a standard gradient step $\mathbf{z} = \mathbf{w}_t - \eta \nabla g(\mathbf{w}_t)$ followed by the closed-form **Soft-Thresholding Proximal Operator**:

$$
\big[S_{\eta\lambda}(\mathbf{z})\big]_j = \arg\min_{w_j \in \mathbb{R}} \left\{ \frac{1}{2}(w_j - z_j)^2 + \eta\lambda |w_j| \right\} = \mathrm{sign}(z_j)\max\big(|z_j| - \eta\lambda,\; 0\big)
$$

### Elastic Net ($L_1 + L_2$ Grouping & $d > n$ Regimes)
Pure Lasso fails in two common regimes: (1) when $d > n$, convex polytope geometry limits Lasso to selecting at most $n$ nonzero variables; and (2) among tightly correlated twins ($\rho_{jk} \approx 0.98$), Lasso arbitrarily picks one variable at random across resamples. **Elastic Net** minimizes $\frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda\big(\alpha \|\mathbf{w}\|_1 + \frac{1-\alpha}{2}\|\mathbf{w}\|_2^2\big)$ ($\alpha \in (0, 1)$), restoring strict convexity, unlocking $>n$ selected features, and enforcing equalized weights across correlated feature clusters.

### Constraint Geometry ($L_1$ Cross-Polytope vs. $L_2$ Hypersphere) & `scikit-learn` Scaling Trap

```mermaid
flowchart LR
    ELL["Elliptical Loss Contours (L(w) = c)"] --> L1["L1 Ball norm_1(w) <= r: Polyhedral Cross-Polytope"]
    ELL --> L2["L2 Ball norm_2(w) <= r: Smooth Isotropic Hypersphere"]
    L1 -->|"First contact hits axis vertex +/- r e_j (wide normal cone)"| SPARSE["Exact Coordinate Sparsity (w_j = 0)"]
    L2 -->|"Smooth radial normal w / norm_2(w) (off-axis tangency)"| DENSE["Dense Proportional Shrinkage (w_j != 0)"]
```

- **Why $L_1$ Zeros Coordinates While $L_2$ Does Not:** At an axis vertex $r\mathbf{e}_1$ of the $L_1$ diamond, the outward normal cone spans an entire $(d-1)$-dimensional wedge $\{ \mathbf{g} : |g_j| \le g_1\;\forall j \ge 2 \}$, capturing a positive-volume family of elliptical loss gradients $-\nabla \mathcal{L}(r\mathbf{e}_1)$. On the smooth $L_2$ sphere, the normal cone at $r\mathbf{e}_1$ is the single ray $\{\gamma \mathbf{e}_1 : \gamma \ge 0\}$ (measure zero), so generic correlated features yield strictly nonzero $\hat{w}_j$.
- **Practitioner Trap — `scikit-learn` `Ridge(alpha)` vs. `Lasso(alpha)` Objective Scaling:**
  - `sklearn.linear_model.Ridge(alpha)` minimizes the **unaveraged sum** $\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \alpha_{\mathrm{Ridge}}\|\mathbf{w}\|_2^2$, so matching our sample-invariant objective $\frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$ requires **$\alpha_{\mathrm{Ridge}} = n\lambda$**!
  - By contrast, `sklearn.linear_model.Lasso(alpha)` and `ElasticNet(alpha)` minimize the **$1/(2n)$-averaged** objective $\frac{1}{2n}\|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \alpha_{\mathrm{Lasso}}\|\mathbf{w}\|_1$, so **$\alpha_{\mathrm{Lasso}} = \lambda$** (independent of $n$), whereas `LogisticRegression(C)` minimizes the unaveraged sum $\sum_{i=1}^n \ell_{\mathrm{BCE},i} + \frac{1}{2C}\|\mathbf{w}\|_2^2$ (**$C = \frac{1}{n\lambda}$**).
  - Never compare numeric `alpha` values directly across `Ridge` and `Lasso`, and always rescale `Ridge(alpha)` proportionally to $n$ (and `LogisticRegression(C)` inversely to $n$) when moving from $K$-fold CV splits to a full-dataset refit!

---

## 3. Generalized Linear Models & Logistic Regression Convexity

A **Generalized Linear Model (GLM)** couples linear predictor $\eta_i = \mathbf{w}^\top \mathbf{x}_i + b$ to conditional mean $\mu_i = \mathbb{E}[y_i \mid \mathbf{x}_i]$ through an invertible canonical link $g(\mu_i) = \eta_i$ paired with an exponential-family likelihood (Identity/Gaussian $\to$ OLS; Log/Poisson $\to$ event-rate regression; Logit/Bernoulli $\to$ Logistic Regression; Softmax/Categorical $\to$ Multinomial Logistic).

For binary classification $y_i \in \{0, 1\}$, **Logistic Regression** models log-odds $\log \frac{p_i}{1 - p_i} = \mathbf{w}^\top \mathbf{x}_i$, mapping margins through the logistic sigmoid $p_i = \sigma(\mathbf{w}^\top \mathbf{x}_i) = \frac{1}{1 + \exp(-\mathbf{w}^\top \mathbf{x}_i)}$ (where $\sigma'(z) = \sigma(z)(1 - \sigma(z))$). Minimizing Binary Cross-Entropy (negative log-likelihood):

$$
\mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = -\frac{1}{n}\sum_{i=1}^n \big[ y_i \log p_i + (1 - y_i)\log(1 - p_i) \big] = \frac{1}{n}\sum_{i=1}^n \Big[ \log\big(1 + \exp(\mathbf{w}^\top \mathbf{x}_i)\big) - y_i \mathbf{w}^\top \mathbf{x}_i \Big]
$$

yields gradient $\nabla_{\mathbf{w}} \mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top (\mathbf{p} - \mathbf{y})$ and exact Hessian matrix:

$$
\mathbf{H}(\mathbf{w}) = \nabla_{\mathbf{w}}^2 \mathcal{L}_{\mathrm{BCE}}(\mathbf{w}) = \frac{1}{n}\mathbf{X}^\top \mathbf{D} \mathbf{X}, \qquad \mathbf{D} = \mathrm{diag}\!\big(p_1(1 - p_1), \dots, p_n(1 - p_n)\big)
$$

**Proof Sketch of Global Convexity:** For every finite logit $\mathbf{w}^\top \mathbf{x}_i \in \mathbb{R}$, $p_i \in (0, 1)$, so every diagonal weight satisfies $0 < D_{ii} = p_i(1 - p_i) \le \frac{1}{4}$. Multiplying on both sides by any vector $\mathbf{v} \in \mathbb{R}^d$ gives $\mathbf{v}^\top \mathbf{H}(\mathbf{w})\mathbf{v} = \frac{1}{n}(\mathbf{X}\mathbf{v})^\top \mathbf{D}(\mathbf{X}\mathbf{v}) = \frac{1}{n}\sum_{i=1}^n p_i(1 - p_i)(\mathbf{x}_i^\top \mathbf{v})^2 \ge 0$. Thus $\mathbf{H}(\mathbf{w}) \succeq \mathbf{0}$ everywhere on $\mathbb{R}^d$: $\mathcal{L}_{\mathrm{BCE}}$ is globally convex with no spurious local minima, and adding $\frac{\lambda}{2}\|\mathbf{w}\|_2^2$ makes $\mathbf{H}(\mathbf{w}) + \lambda \mathbf{I}_d \succ \mathbf{0}$ strictly ($\lambda$-strongly) convex with a unique finite minimizer.

---

## 4. First- & Second-Order Convex Optimization

Suppose differentiable $f: \mathbb{R}^d \to \mathbb{R}$ has **$L$-Lipschitz continuous gradients**: $\|\nabla f(\mathbf{u}) - \nabla f(\mathbf{v})\|_2 \le L\|\mathbf{u} - \mathbf{v}\|_2$ ($\nabla^2 f(\mathbf{w}) \preceq L\mathbf{I}$; for OLS $L = \frac{1}{n}\|\mathbf{X}\|_2^2$, and for Logistic Regression $L \le \frac{1}{4n}\|\mathbf{X}\|_2^2$ since $D_{ii} \le 1/4$). The **Descent Lemma** upper-bounds $f$ quadratically at every step $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)$:

$$
f(\mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)) \le f(\mathbf{w}_t) - \eta\!\left(1 - \frac{L\eta}{2}\right)\|\nabla f(\mathbf{w}_t)\|_2^2
$$

Any step size $0 < \eta \le \frac{1}{L}$ guarantees monotonic objective reduction of at least $\frac{\eta}{2}\|\nabla f(\mathbf{w}_t)\|_2^2$ per step (diverging when $\eta > 2/L$). When $f$ is also **$\mu$-strongly convex** ($\nabla^2 f(\mathbf{w}) \succeq \mu \mathbf{I}$, condition number $\kappa = L/\mu$), convergence accelerates dramatically across first- and second-order methods:

| Optimizer | Iteration Update | Per-Step Cost | Rate ($\mu$-Strongly Convex) | Optimal Production Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Full-Batch GD** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta \nabla f(\mathbf{w}_t)$, $\eta \le 1/L$ | $O(nd)$ | Linear $O\big((1 - 1/\kappa)^t\big)$ | Small dense problems; baseline check |
| **Mini-Batch SGD** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta_t \hat{\mathbf{g}}_B(\mathbf{w}_t)$ | $O(Bd)$ | Sublinear $O\big(1/(\mu t)\big)$ ($\eta_t \propto 1/t$) | Streaming / huge $n > 10^7$ datasets |
| **Polyak Heavy-Ball** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\nabla f(\mathbf{w}_t) + \beta(\mathbf{w}_t - \mathbf{w}_{t-1})$ | $O(nd)$ | Quadratic / local $O\big((1 - 1/\sqrt{\kappa})^t\big)$ only | Quadratic subproblems & deep-net SGD momentum |
| **Nesterov Accelerated (NAG)** | $\mathbf{y}_t = \mathbf{w}_t + \beta(\mathbf{w}_t - \mathbf{w}_{t-1})$; $\mathbf{w}_{t+1} = \mathbf{y}_t - \eta\nabla f(\mathbf{y}_t)$ | $O(nd)$ | **Optimal global** $O\big((1 - 1/\sqrt{\kappa})^t\big)$ | Ill-conditioned smooth GLMs & FISTA proximal basis |
| **Newton-Raphson / IRLS** | $\mathbf{w}_{t+1} = \mathbf{w}_t - \alpha_t \mathbf{H}(\mathbf{w}_t)^{-1}\nabla f(\mathbf{w}_t)$ | $O(nd^2 + d^3)$ | **Quadratic** $\lVert\mathbf{e}_{t+1}\rVert \le C\lVert\mathbf{e}_t\rVert^2$ (local) | Compact GLMs ($d \le 500$, 5–8 damped steps) |
| **Quasi-Newton (L-BFGS)** | Rank-2 inverse-Hessian approx from last $m \approx 10$ steps | $O(nd + md)$ | Superlinear ($O(md)$ memory!) | Default medium-scale GLM solver ($d \le 10^5$) |

**Why Nesterov Lookahead Beats Polyak Heavy-Ball Globally:** Polyak Heavy-Ball evaluates $\nabla f(\mathbf{w}_t)$ *before* adding momentum $\beta(\mathbf{w}_t - \mathbf{w}_{t-1})$; while optimal on strictly convex quadratics (and locally near $\mathbf{w}^*$), it can overshoot and cycle on general $L$-smooth $\mu$-strongly convex non-quadratic losses (Lessard et al., 2016). **Nesterov Accelerated Gradient (NAG)** evaluates the **lookahead gradient** $\nabla f(\mathbf{y}_t)$ *after* the momentum extrapolation step, braking overshoot early to achieve the Nemirovski-Yudin optimal global $O\big((1 - 1/\sqrt{\kappa})^t\big)$ rate (and $O(1/t^2)$ on general convex $f$).

```mermaid
flowchart TD
    A["Linear / GLM Optimization Problem"] --> B{"Nonsmooth L1 Term Present?"}
    B -->|"Yes (Lasso / Elastic Net)"| C{"Dataset Scale (n, d)?"}
    C -->|"Moderate Dense"| D["Coordinate Descent or Accelerated Proximal FISTA"]
    C -->|"Large Sparse"| E["SAGA Variance-Reduced Stochastic Proximal Solver"]
    B -->|"No (Smooth OLS / Ridge / L2-GLM)"| F{"Squared Loss or General GLM?"}
    F -->|"OLS / Ridge"| G["d <= 5000: QR / Thin SVD; Huge Sparse: Conjugate Gradient (LSQR)"]
    F -->|"Logistic / Poisson GLM"| H["d <= 500: Newton IRLS; d <= 10^5: L-BFGS; Huge n: Mini-Batch / SAGA"]
```

---

## 5. Reference Implementation: FISTA Elastic Net & Newton-IRLS Logistic GLM

```python
import numpy as np


def soft_threshold(z: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form proximal operator for alpha * ||w||_1."""
    return np.sign(z) * np.maximum(np.abs(z) - alpha, 0.0)


def fit_fista_elastic_net(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 0.05,
    l1_ratio: float = 0.7,
    max_iter: int = 1000,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Accelerated Proximal Gradient (FISTA) Elastic Net with unpenalized centered intercept."""
    n, d = X.shape
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean
    yc = y - y_mean

    l2_reg = lam * (1.0 - l1_ratio)
    l1_reg = lam * l1_ratio
    # Exact Lipschitz constant L = ||Xc||_2^2 / n + l2_reg guarantees safe step eta = 1 / L
    s_max = float(np.linalg.svd(Xc, compute_uv=False)[0])
    eta = 1.0 / ((s_max**2) / n + l2_reg)

    w = np.zeros(d, dtype=np.float64)
    z = w.copy()
    t_k = 1.0

    for _ in range(max_iter):
        grad_smooth = (Xc.T @ (Xc @ z - yc)) / n + l2_reg * z
        w_next = soft_threshold(z - eta * grad_smooth, eta * l1_reg)
        # True KKT composite-gradient-mapping stopping check ||(z - w_next)/eta||_2 <= tol * max(1, ||z||_2)
        if np.linalg.norm(w_next - z) <= tol * eta * max(1.0, float(np.linalg.norm(z))):
            w = w_next
            break
        # O'Donoghue-Candes (2015) adaptive gradient restart prevents momentum ripples
        if float((z - w_next) @ (w_next - w)) > 0.0:
            z = w_next.copy()
            t_k = 1.0
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * (t_k**2)))
            z = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            t_k = t_next
        w = w_next

    intercept = y_mean - float(x_mean @ w)
    return w, intercept


def fit_logistic_newton_irls(
    X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-2, max_iter: int = 25, tol: float = 1e-7
) -> tuple[np.ndarray, float]:
    """Damped Newton-Raphson (IRLS) L2-regularized logistic regression with Armijo backtracking."""
    n, d = X.shape
    X_aug = np.column_stack([X, np.ones(n)])
    penalty = np.diag(np.append(np.full(d, l2_reg), 0.0))
    theta = np.zeros(d + 1, dtype=np.float64)

    def reg_bce_loss(th: np.ndarray) -> float:
        raw = X_aug @ th
        return float(np.mean(np.logaddexp(0.0, raw) - y * raw) + 0.5 * (th @ (penalty @ th)))

    for _ in range(max_iter):
        logits = np.clip(X_aug @ theta, -35.0, 35.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = (X_aug.T @ (probs - y)) / n + penalty @ theta
        weights_d = np.clip(probs * (1.0 - probs), 1e-9, 0.25)
        hess = (X_aug.T * weights_d) @ X_aug / n + penalty
        step = np.linalg.solve(hess, grad)

        # Armijo backtracking step-halving guarantees global descent from flat saturation regions
        f_cur = reg_bce_loss(theta)
        slope = float(grad @ step)
        step_scale = 1.0
        while step_scale > 1e-8 and reg_bce_loss(theta - step_scale * step) > f_cur - 1e-4 * step_scale * slope:
            step_scale *= 0.5

        theta -= step_scale * step
        if step_scale * float(np.linalg.norm(step)) <= tol:
            break
    return theta[:d], float(theta[d])


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    X_demo = rng.standard_normal((300, 12))
    w_true = np.array([2.0, -1.5, 0.8] + [0.0] * 9)
    w_en, b_en = fit_fista_elastic_net(X_demo, X_demo @ w_true + 0.5 + 0.1 * rng.standard_normal(300))
    y_bin = (X_demo @ w_true > 0.0).astype(float)
    w_lr, b_lr = fit_logistic_newton_irls(X_demo, y_bin)
    assert np.count_nonzero(w_en[3:]) <= 3 and np.sign(w_lr[0]) == 1.0
```

---

## 6. Production Pitfalls in Linear & GLM Deployments

- **Unstandardized Features & Intercept Penalization Under $L_1$/$L_2$:** Because $\|\mathbf{w}\|_1$ and $\|\mathbf{w}\|_2^2$ are **not scale-invariant**, measuring a distance column in meters vs. kilometers multiplies its weight by $10^{-3}$, causing Ridge/Lasso to over-penalize narrow-range columns while leaving wide-range columns effectively unregularized. Always standardize continuous features ($\mu=0, \sigma=1$ fit on `X_train` only) and **never** include the intercept $b$ in the penalty norm.
- **Multicollinearity, Dummy-Variable Trap & Sign Flipping:** Including all $K$ one-hot columns alongside an unpenalized intercept creates exact rank deficiency ($\sum_{k=1}^K \mathbf{x}_{:,k} = \mathbf{1}$), while near-collinear features ($\rho > 0.98$, Variance Inflation Factor $\mathrm{VIF}_j = \frac{1}{1 - R_j^2} > 10$) produce wildly oscillating opposite-sign weights ($+5000 x_1 - 4998 x_2$) that invalidate stakeholder attributions. Drop one reference category for unregularized OLS, audit VIFs, or apply Ridge/Elastic Net.
- **Complete Separation in Unregularized Logistic Regression:** Whenever a hyperplane **perfectly** separates classes ($y_i = 1 \iff \mathbf{w}^\top \mathbf{x}_i > 0$), the unregularized BCE loss approaches $0$ only as $\|\mathbf{w}\|_2 \to \infty$! Newton steps diverge, Wald standard errors explode (**Hauck-Donner phenomenon**), and serving probabilities collapse to brittle hard `0.0`/`1.0` step functions. Always enforce positive $L_2$ regularization ($\lambda > 0$) in production logistic classifiers.

---

**Navigation:** Previous: [Part II Overview](../02-classical-ml/README.md) | Part Index: [Part II: Classical Machine Learning](../02-classical-ml/README.md) | Next: [Chapter 2.2: Trees, Ensembles & Gradient Boosting](./02-trees-ensembles-and-gradient-boosting.md)
