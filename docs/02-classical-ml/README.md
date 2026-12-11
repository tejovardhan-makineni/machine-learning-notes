# Part II: Classical Machine Learning

Even in an engineering landscape transformed by foundation models and agentic workflows, classical machine learning algorithms—regularized Generalized Linear Models (GLMs), Gradient Boosted Decision Trees (GBDTs), kernel machines, calibrated probabilistic estimators, and unsupervised manifold/clustering methods—power the majority of sub-10-millisecond revenue, risk, clinical, supply-chain, and ranking decisions in production. Inside modern GenAI stacks, classical models likewise serve as hybrid retrieval rerankers, query routers, guardrail classifiers, anomaly detectors, and propensity estimators.

Part II develops the statistical learning theory, convex and functional optimization mechanics, algorithmic trade-offs, calibration mathematics, and leak-proof cross-validation topologies governing classical ML.

---

## 1. Full Bias-Variance-Irreducible Noise Decomposition Derivation

Suppose observations follow $y = f^*(\mathbf{x}) + \epsilon$, where $f^*(\mathbf{x}) = \mathbb{E}[y \mid \mathbf{x}]$ is the deterministic Bayes-optimal regression function and $\epsilon$ is zero-mean observation noise with conditional variance $\mathbb{E}[\epsilon \mid \mathbf{x}] = 0$ and $\mathrm{Var}(\epsilon \mid \mathbf{x}) = \mathbb{E}[\epsilon^2 \mid \mathbf{x}] = \sigma_\epsilon^2$.

Let $\hat{f}_{\mathcal{D}}(\mathbf{x})$ denote an estimator trained on a random size-$n$ dataset $\mathcal{D} \sim P^n$, and define the **expected predictor** across all training draws of size $n$ as $\bar{f}(\mathbf{x}) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x})]$. Expanding expected out-of-sample squared error at test point $\mathbf{x}$ over both training-set randomness $\mathcal{D}$ and independent test noise $y = f^*(\mathbf{x}) + \epsilon$:

$$
\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2 \,\Big|\, \mathbf{x}\right] = \mathbb{E}_{\mathcal{D}, \epsilon}\left[\left((f^*(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})) + \epsilon\right)^2 \,\Big|\, \mathbf{x}\right]
$$

Expanding the outer square produces $\mathbb{E}_{\mathcal{D}}[(f^*(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2] + 2\,\mathbb{E}_{\mathcal{D}}[f^*(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})]\,\mathbb{E}[\epsilon \mid \mathbf{x}] + \mathbb{E}[\epsilon^2 \mid \mathbf{x}]$. Because test noise $\epsilon$ is independent of $\mathcal{D}$ and satisfies $\mathbb{E}[\epsilon \mid \mathbf{x}] = 0$, the cross-term vanishes identically while $\mathbb{E}[\epsilon^2 \mid \mathbf{x}] = \sigma_\epsilon^2$.

Next, subtract and add $\bar{f}(\mathbf{x})$ inside $(f^*(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2$:

$$
\mathbb{E}_{\mathcal{D}}\left[(f^*(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2\right] = \mathbb{E}_{\mathcal{D}}\left[\left((f^*(\mathbf{x}) - \bar{f}(\mathbf{x})) + (\bar{f}(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x}))\right)^2\right]
$$

Because $(f^*(\mathbf{x}) - \bar{f}(\mathbf{x}))$ is constant with respect to $\mathcal{D}$ and $\mathbb{E}_{\mathcal{D}}[\bar{f}(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})] = \bar{f}(\mathbf{x}) - \bar{f}(\mathbf{x}) = 0$, the second cross-term $2(f^*(\mathbf{x}) - \bar{f}(\mathbf{x}))\,\mathbb{E}_{\mathcal{D}}[\bar{f}(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})]$ also vanishes, completing the exact **Bias-Variance-Noise Decomposition**:

$$
\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2 \,\Big|\, \mathbf{x}\right] = \underbrace{\left(\bar{f}(\mathbf{x}) - f^*(\mathbf{x})\right)^2}_{\mathrm{Bias}^2(\hat{f}(\mathbf{x}))} + \underbrace{\mathbb{E}_{\mathcal{D}}\left[\left(\hat{f}_{\mathcal{D}}(\mathbf{x}) - \bar{f}(\mathbf{x})\right)^2\right]}_{\mathrm{Var}(\hat{f}(\mathbf{x}))} + \underbrace{\sigma_\epsilon^2}_{\text{Irreducible Noise}}
$$

| Diagnostic / Regularization Lever | Effect on $\mathrm{Bias}^2$ | Effect on $\mathrm{Var}$ | Operational Mechanism |
| :--- | :--- | :--- | :--- |
| **Increase Ridge / Lasso $\lambda$** | Increases monotonically | Decreases monotonically | Shrinks weight norm $\lVert\mathbf{w}\rVert$ toward zero, trading small bias for huge variance reduction under collinearity. |
| **Increase Random Forest Trees $B$** | Unchanged | Decreases to $\rho \sigma^2$ floor | Averages decorrelated bootstrap trees; **cannot overfit** as $B \to \infty$. |
| **Increase GBDT Boosting Rounds $M$** | Decreases rapidly | Increases gradually | Sequential Newton functional steps; controlled via learning rate $\eta$ and early stopping. |
| **Irreducible Noise Ceiling $\sigma_\epsilon^2$** | Unchanged by HPO | Unchanged by HPO | Both train & val losses plateau high; only richer causal features or cleaner labels reduce $\sigma_\epsilon^2$. |

---

## 2. No Free Lunch Intuition & Inductive Bias

Wolpert and Macready's **No Free Lunch (NFL) Theorem** proves that when out-of-sample error is averaged *uniformly over all mathematically possible target functions* $f: \mathcal{X} \to \mathcal{Y}$, every learning algorithm—whether LightGBM, an RBF-SVM, a 70B Transformer, or memorization plus coin-flipping—achieves identical expected accuracy on unseen inputs.

Generalization is possible in practice **only** because real-world physical, biological, and behavioral processes occupy structured subsets of function space, and every algorithm wins precisely where its **inductive bias** aligns with that structure:

- **Regularized GLMs**: Global hyperplane monotonicity $\mathbf{w}^\top\mathbf{x} + b$ and additive coordinate effects ($L_2$ favors distributed small weights; $L_1$ assumes coordinate sparsity).
- **CART / Random Forests / GBDTs**: Piecewise-constant axis-aligned threshold interactions invariant to strictly monotone feature rescaling (excelling on irregular tabular cutoffs while failing to extrapolate linear trends outside training bounds).
- **Tabular Foundation Models (`TabPFN-v2`)**: In-context approximation to a synthetic Structural Causal Model (SCM) prior predictive distribution $p(y \mid \mathbf{x}, \mathcal{D}_{\mathrm{train}})$ in a single Transformer forward pass without gradient tuning.
- **$K$-NN / RBF-Kernel SVMs**: Local Euclidean metric smoothness ($f(\mathbf{x}) \approx f(\mathbf{x}')$ when $\|\mathbf{x} - \mathbf{x}'\|_2$ is small—degrading rapidly under high-$d$ distance concentration).
- **Naive Bayes**: Class-conditional coordinate independence $p(\mathbf{x} \mid y) = \prod_{j=1}^d p(x_j \mid y)$, enabling $O(d)$ parameter estimation even at tiny $n$.

---

## 3. Comprehensive Algorithm Selection Matrix

Below, $n$ is training row count ($\mathbf{X} \in \mathbb{R}^{n \times d}$), $d$ is feature count, $B$ is bagging replicate count, $M$ is boosting tree count, $D$ is tree depth, and $L$ is tree leaf count:

| Algorithm Family | Best $(n, d)$ Regime | Feature Types & Scaling Need | Native Missingness | Intrinsic Interpretability | Training Complexity | Inference Latency | Native Calibration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ridge / Lasso / Elastic-Net GLM** | Any $n$; excels when $d \gg n$ (sparse text/genomics, $d \sim 10^6$) | Numeric + one-hot; **strict standardization required** | None (impute + `_isna` mask) | **High** (signed log-odds / marginal elasticities) | $O(nd)$ per proximal/L-BFGS iter (or $O(nd^2)$ direct) | **$O(d)$** ($< 10\,\mu\text{s}$ dot product) | **Strong** (canonical log-loss MLE; check high-$\lambda$ shrinkage) |
| **CART Decision Tree** | Small-to-medium $n$; small $d$ | Mixed numeric + categorical; **scale-invariant** | Surrogate / default child routing | **High** (explicit white-box rule path for $D \le 4$) | $O(n d \log n)$ | **$O(D)$** (pointer traversal) | Poor (unsmoothed leaf ratios; overconfident at depth) |
| **Random Forest** | Medium $n$ ($10^3\text{--}10^6$), medium $d$; low tuning budget | Mixed tabular; **scale-invariant** | Library-dependent (`sklearn` supports `NaN` splits) | Medium (Permutation importance / TreeSHAP) | $O(B \cdot m_{\text{try}} n \log n)$ (embarrassingly parallel) | $O(B \cdot D)$ (higher L3 cache footprint than GBDT) | Moderate-to-poor (tree averaging pushes $\hat{p}$ away from $0$ and $1$) |
| **Histogram GBDT (`XGBoost` / `LightGBM` / `CatBoost`)** | Medium-to-large $n$ ($500\text{--}10^8$), heterogeneous $d \le 5000$ | Heterogeneous numeric + high-cardinality categorical; **scale-invariant** | **First-class** (learned loss-minimizing default child) | Medium-High (exact $O(M L D^2)$ TreeSHAP + monotone bounds) | $O(n d + M(n d D + L \cdot \#\text{bins} \cdot d))$ | **$O(M \cdot D)$** ($\sim 0.05\text{--}2\text{ ms}$, branchless $2^D$ SIMD in CatBoost) | Good under log-loss + early stopping; apply Platt/Isotonic for risk pricing |
| **Tabular Foundation Models (`TabPFN-v2` / `TabM`)** | Small-to-medium **$n \le 50{,}000$, $d \le 500$** | Mixed numeric + categorical; automatic internal scaling | **First-class** (native in-context missingness encoding) | Low-Medium (permutation / KernelSHAP wrapper) | **Zero-HPO** in-context forward pass (`TabPFN-v2`); $O(E B d_{\mathrm{hid}}^2)$ (`TabM`) | $10\text{--}200\text{ ms}$ GPU (`TabPFN-v2`); $\sim 1\text{ ms}$ (`TabM`) | **Strong** (approximates Bayesian posterior predictive) |
| **Kernel SVM (RBF / Poly)** | Small-to-medium $n$ ($\le 5 \times 10^4$), dense moderate $d$ | Continuous dense; **strict standardization required** | None (must impute) | Low (dual support-vector expansion) | $O(n^2 d)$ to $O(n^3)$ (prohibitive at large $n$) | $O(n_{\mathrm{SV}} d)$ | **None natively** (hinge margin; requires internal CV Platt scaling) |
| **$K$-Nearest Neighbors** | Small-to-medium $n$, **low $d \le 20$** (or learned low-$d$ embeddings) | Continuous / cosine embeddings; **strict metric scaling** | None (distance undefined without imputation) | Local example-based ("5 closest historical cases") | $O(1)$ lazy (or $O(n d \log n)$ KD/HNSW index build) | $O(nd)$ brute-force; $O(\log n)$ ANN | Coarse discrete step fractions $k_+ / K$ |
| **Naive Bayes (Gaussian / Multinomial)** | Tiny $n$ (cold-start) or ultra-fast high-$d$ sparse bag-of-words | Continuous (Gaussian) or discrete counts (Multinomial) | Ignores missing coordinate $j$ cleanly at inference | **High** (additive per-feature log-likelihood ratios) | **$O(nd)$** single streaming pass | **$O(K d)$** | **Very Poor** (double-counting correlated features pushes $\hat{p} \to 0$ or $1$) |

```mermaid
flowchart TD
    START["Structured / Tabular Supervised Problem"] --> Q1{"High-dimensional sparse (d >> n) or strict sub-50us linear SLA?"}
    Q1 -->|"Yes"| GLM["Ch 2.1: Regularized GLM (Logistic / Ridge / Elastic Net)"]
    Q1 -->|"No"| Q2{"Time-series trend extrapolation beyond training range?"}
    Q2 -->|"Yes"| HYB["Ch 2.1 + 2.4: Detrend / Zero-Shot TSFM (Chronos-2) + GBDT on Residuals"]
    Q2 -->|"No"| Q3{"n <= 50,000, d <= 500 with GPU & Zero-HPO Priority?"}
    Q3 -->|"Yes"| TFM["Ch 2.2: Tabular Foundation Model (TabPFN-v2) or TabM"]
    Q3 -->|"No (Large n, Sub-ms CPU SLA, or Monotone Constraints)"| GBDT["Ch 2.2 + 2.4: Tuned GBDT (LightGBM / CatBoost / XGBoost) + Calibration"]
```

---

## 4. Monte Carlo Bias-Variance Verification in NumPy

```python
import numpy as np


def verify_bias_variance_decomposition(
    n_trials: int = 400, n_train: int = 35, noise_std: float = 0.30, seed: int = 42
) -> list[dict[str, float]]:
    """Empirically verify Expected Test MSE = Bias^2 + Variance + sigma_eps^2 for Ridge regression."""
    rng = np.random.default_rng(seed)
    degree = 9
    x_test = np.linspace(-1.0, 1.0, 80)
    f_star = np.sin(np.pi * x_test) + 0.35 * (x_test**2)
    X_test_poly = np.vander(x_test, N=degree + 1, increasing=True)

    results: list[dict[str, float]] = []
    for lam in (1e-6, 1e-2, 2.0):
        preds = np.zeros((n_trials, len(x_test)))
        test_mses = np.zeros(n_trials)

        for t in range(n_trials):
            x_tr = rng.uniform(-1.0, 1.0, size=n_train)
            y_tr = np.sin(np.pi * x_tr) + 0.35 * (x_tr**2) + rng.normal(0.0, noise_std, size=n_train)
            X_tr_poly = np.vander(x_tr, N=degree + 1, increasing=True)

            reg = lam * np.eye(degree + 1)
            reg[0, 0] = 0.0  # keep intercept unpenalized
            w_hat = np.linalg.solve(X_tr_poly.T @ X_tr_poly + n_train * reg, X_tr_poly.T @ y_tr)
            preds[t] = X_test_poly @ w_hat

            y_te_noisy = f_star + rng.normal(0.0, noise_std, size=len(x_test))
            test_mses[t] = np.mean((y_te_noisy - preds[t]) ** 2)

        f_bar = preds.mean(axis=0)
        bias_sq = float(np.mean((f_bar - f_star) ** 2))
        variance = float(np.mean(np.mean((preds - f_bar) ** 2, axis=0)))
        irred = noise_std**2
        results.append(
            {
                "lambda": lam,
                "bias_sq": bias_sq,
                "variance": variance,
                "noise_sq": irred,
                "sum_decomp": bias_sq + variance + irred,
                "empirical_mse": float(test_mses.mean()),
            }
        )
    return results


if __name__ == "__main__":
    for row in verify_bias_variance_decomposition():
        print(row)
```

---

## 5. Part II Chapter Map

1. **[Chapter 2.1: Linear Models, Convex Optimization & Regularization](01-linear-models-optimization-and-regularization.md)** — Geometric OLS projections, normal equations vs. QR/SVD/LSQR stability, Ridge ($L_2$) vs. Lasso ($L_1$ cross-polytope subgradients & soft-thresholding), `scikit-learn` $\alpha$-scaling traps, Elastic Net, Logistic/Softmax GLMs, and convex optimization (Polyak Heavy-Ball vs. Nesterov NAG, Armijo Newton-IRLS, L-BFGS, restarted FISTA).
2. **[Chapter 2.2: Decision Trees, Random Forests & Gradient Boosting](02-trees-ensembles-and-gradient-boosting.md)** — CART splitting & cost-complexity pruning, Random Forest variance floor $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ & i.i.d.-only OOB caveats, permutation/TreeSHAP vs. MDI, second-order Newton steps in XGBoost ($w_j^* = -G_j/(H_j+\lambda)$), LightGBM histograms, CatBoost $2^D$ oblivious trees, and the 2026 tabular frontier (`TabPFN-v2`, `TabICL`, `TabM` vs. GBDTs).
3. **[Chapter 2.3: Kernels, Neighbors, Probabilistic Models & Unsupervised Learning](03-kernels-neighbors-probabilistic-and-unsupervised.md)** — High-dimensional distance concentration, $K$-NN, log-space Naive Bayes, Soft-Margin SVMs, Mercer kernels & Random Fourier Features, Gaussian Processes ($\mathcal{O}(n^3)$ posterior uncertainty), $K$-Means++, GMM & Expectation-Maximization (ELBO precursor), HDBSCAN, SVD-PCA, t-SNE vs. UMAP, Isolation Forests, and biased ALS Matrix Factorization.
4. **[Chapter 2.4: Evaluation, Calibration, Algorithmic Fairness & Time Series](04-evaluation-calibration-fairness-and-time-series.md)** — Imbalanced metrics (PR-AUC vs. ROC-AUC, MCC, $\tau^*$), Platt/Isotonic calibration, Conformal Prediction (Split, CQR, APS), Purged/Embargoed Walk-Forward CV, right-censored Cox/GBDT survival analysis, Time-Series Foundation Models (`Chronos-2`, `TimesFM`, `Moirai`), Bayesian HPO (`TPE` & `ASHA`), and Chouldechova's fairness impossibility theorem.

---

## Companion Offline Notebooks

Hands-on executable notebooks covering every estimator, solver, and diagnostic in Part II are provided in notebooks **`04` through `17`** at [https://github.com/tejovardhan-makineni/mlearning](https://github.com/tejovardhan-makineni/mlearning):

| Notebook Range | Core Algorithms & Diagnostics Covered | Key Engineering Deliverable |
| :--- | :--- | :--- |
| **`04`–`07`** | OLS QR/SVD solvers, Ridge/Lasso/Elastic-Net paths, Logistic/Softmax GLMs, L-BFGS & FISTA | Custom penalized GLM solver & collinearity/regularization profilers |
| **`08`–`12`** | CART pruning, Random Forests, MDI vs. Permutation/TreeSHAP, XGBoost, LightGBM, CatBoost | Production GBDT tuning pipeline, OOF stacker, and attribution suite |
| **`13`–`16`** | $K$-NN, log-space Naive Bayes, Soft-Margin/RBF SVMs, $K$-Means++, HDBSCAN, SVD-PCA, UMAP, Isolation Forest, ALS | Unsupervised embedding clustering & tabular anomaly scorer |
| **`17`** | PR-AUC, MCC, Platt/Isotonic calibration, Fairness parity audits, Purged Walk-Forward Time Series | Horizon-purged forecaster & Bayes cost-optimal threshold simulator |

---

**Navigation:** Previous: [Chapter 1.3: Data-Centric ML, EDA & Problem Framing](../01-foundations/03-data-centric-ml-eda-and-problem-framing.md) | Handbook Index: [Handbook Home](../index.md) | **Part II Overview** | Next: [Chapter 2.1: Linear Models, Convex Optimization & Regularization](01-linear-models-optimization-and-regularization.md)
