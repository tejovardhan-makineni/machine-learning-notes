# Part II: Classical Machine Learning

Even in an engineering landscape transformed by foundation models and agentic workflows, classical machine learning algorithms—regularized Generalized Linear Models (GLMs), Gradient Boosted Decision Trees (GBDTs), kernel machines, calibrated probabilistic estimators, and unsupervised manifold/clustering methods—power the majority of sub-10-millisecond revenue, risk, clinical, supply-chain, and ranking decisions in production. Inside modern GenAI stacks, classical models likewise serve as hybrid retrieval rerankers, query routers, guardrail classifiers, anomaly detectors, and propensity estimators.

Part II develops the statistical learning theory, convex and functional optimization mechanics, algorithmic trade-offs, calibration mathematics, and leak-proof cross-validation topologies governing classical ML.

---

## 1. Full Bias-Variance-Irreducible Noise Decomposition Derivation

Suppose observations follow $y = f^*(x) + \epsilon$, where $f^*(x) = \mathbb{E}[y \mid x]$ is the deterministic Bayes-optimal regression function and $\epsilon$ is zero-mean observation noise with conditional variance $\mathbb{E}[\epsilon \mid x] = 0$ and $\mathrm{Var}(\epsilon \mid x) = \mathbb{E}[\epsilon^2 \mid x] = \sigma_\epsilon^2$.

Let $\hat{f}_{\mathcal{D}}(x)$ denote an estimator trained on a random size-$N$ dataset $\mathcal{D} \sim P^N$, and define the **expected predictor** across all training draws of size $N$ as $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(x)]$. Expanding expected out-of-sample squared error at test point $x$ over both training-set randomness $\mathcal{D}$ and independent test noise $y = f^*(x) + \epsilon$:

$$
\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat{f}_{\mathcal{D}}(x))^2 \,\Big|\, x\right] = \mathbb{E}_{\mathcal{D}, \epsilon}\left[\left((f^*(x) - \hat{f}_{\mathcal{D}}(x)) + \epsilon\right)^2 \,\Big|\, x\right]
$$

Expanding the outer square produces $\mathbb{E}_{\mathcal{D}}[(f^*(x) - \hat{f}_{\mathcal{D}}(x))^2] + 2\,\mathbb{E}_{\mathcal{D}}[f^*(x) - \hat{f}_{\mathcal{D}}(x)]\,\mathbb{E}[\epsilon \mid x] + \mathbb{E}[\epsilon^2 \mid x]$. Because test noise $\epsilon$ is independent of $\mathcal{D}$ and satisfies $\mathbb{E}[\epsilon \mid x] = 0$, the cross-term vanishes identically while $\mathbb{E}[\epsilon^2 \mid x] = \sigma_\epsilon^2$.

Next, subtract and add $\bar{f}(x)$ inside $(f^*(x) - \hat{f}_{\mathcal{D}}(x))^2$:

$$
\mathbb{E}_{\mathcal{D}}\left[(f^*(x) - \hat{f}_{\mathcal{D}}(x))^2\right] = \mathbb{E}_{\mathcal{D}}\left[\left((f^*(x) - \bar{f}(x)) + (\bar{f}(x) - \hat{f}_{\mathcal{D}}(x))\right)^2\right]
$$

Because $(f^*(x) - \bar{f}(x))$ is constant with respect to $\mathcal{D}$ and $\mathbb{E}_{\mathcal{D}}[\bar{f}(x) - \hat{f}_{\mathcal{D}}(x)] = \bar{f}(x) - \bar{f}(x) = 0$, the second cross-term $2(f^*(x) - \bar{f}(x))\,\mathbb{E}_{\mathcal{D}}[\bar{f}(x) - \hat{f}_{\mathcal{D}}(x)]$ also vanishes, completing the exact **Bias-Variance-Noise Decomposition**:

$$
\mathbb{E}_{\mathcal{D}, y}\left[(y - \hat{f}_{\mathcal{D}}(x))^2 \,\Big|\, x\right] = \underbrace{\left(\bar{f}(x) - f^*(x)\right)^2}_{\mathrm{Bias}^2(\hat{f}(x))} + \underbrace{\mathbb{E}_{\mathcal{D}}\left[\left(\hat{f}_{\mathcal{D}}(x) - \bar{f}(x)\right)^2\right]}_{\mathrm{Var}(\hat{f}(x))} + \underbrace{\sigma_\epsilon^2}_{\text{Irreducible Noise}}
$$

| Diagnostic / Regularization Lever | Effect on $\mathrm{Bias}^2$ | Effect on $\mathrm{Var}$ | Operational Mechanism |
| :--- | :--- | :--- | :--- |
| **Increase Ridge / Lasso $\lambda$** | Increases monotonically | Decreases monotonically | Shrinks weight norm toward zero, trading small bias for huge variance reduction under collinearity. |
| **Increase Random Forest Trees $B$** | Unchanged | Decreases to $\rho \sigma^2$ floor | Averages decorrelated bootstrap trees; **cannot overfit** as $B \to \infty$. |
| **Increase GBDT Boosting Rounds $T$** | Decreases rapidly | Increases gradually | Sequential Newton functional steps; controlled via learning rate $\eta$ and early stopping. |
| **Irreducible Noise Ceiling $\sigma_\epsilon^2$** | Unchanged by HPO | Unchanged by HPO | Both train & val losses plateau high; only richer causal features or cleaner labels reduce $\sigma_\epsilon^2$. |

---

## 2. No Free Lunch Intuition & Inductive Bias

Wolpert and Macready's **No Free Lunch (NFL) Theorem** proves that when out-of-sample error is averaged *uniformly over all mathematically possible target functions* $f: \mathcal{X} \to \mathcal{Y}$, every learning algorithm—whether LightGBM, an RBF-SVM, a 70B Transformer, or memorization plus coin-flipping—achieves identical expected accuracy on unseen inputs.

Generalization is possible in practice **only** because real-world physical, biological, and behavioral processes occupy structured subsets of function space, and every algorithm wins precisely where its **inductive bias** aligns with that structure:

- **Regularized GLMs**: Global hyperplane monotonicity and additive coordinate effects ($L_2$ favors distributed small weights; $L_1$ assumes coordinate sparsity).
- **CART / Random Forests / GBDTs**: Piecewise-constant axis-aligned threshold interactions invariant to strictly monotone feature rescaling (excelling on irregular tabular cutoffs while failing to extrapolate linear trends outside training bounds).
- **$K$-NN / RBF-Kernel SVMs**: Local Euclidean metric smoothness ($f(x) \approx f(x')$ when $\|x - x'\|_2$ is small—degrading rapidly under high-$d$ distance concentration).
- **Naive Bayes**: Class-conditional coordinate independence $p(x \mid y) = \prod_{j=1}^d p(x_j \mid y)$, enabling $O(d)$ parameter estimation even at tiny $N$.

---

## 3. Comprehensive Algorithm Selection Matrix

| Algorithm Family | Best $(N, d)$ Regime | Feature Types & Scaling Need | Native Missingness | Intrinsic Interpretability | Training Complexity | Inference Latency | Native Calibration |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ridge / Lasso / Elastic-Net GLM** | Any $N$; excels when $d \gg N$ (sparse text/genomics, $d \sim 10^6$) | Numeric + one-hot; **strict standardization required** | None (impute + `_isna` mask) | **High** (signed log-odds / marginal elasticities) | $O(Nd)$ per proximal/L-BFGS iter (or $O(Nd^2)$ direct) | **$O(d)$** ($< 10\,\mu\text{s}$ dot product) | **Strong** (canonical log-loss MLE; check high-$\lambda$ shrinkage) |
| **CART Decision Tree** | Small-to-medium $N$; small $d$ | Mixed numeric + categorical; **scale-invariant** | Surrogate / default child routing | **High** (explicit white-box rule path for $D \le 4$) | $O(N d \log N)$ | **$O(D)$** (pointer traversal) | Poor (unsmoothed leaf ratios; overconfident at depth) |
| **Random Forest** | Medium $N$ ($10^3\text{--}10^6$), medium $d$; low tuning budget | Mixed tabular; **scale-invariant** | Library-dependent (`sklearn` supports `NaN` splits) | Medium (Permutation importance / TreeSHAP) | $O(B \cdot m_{\text{try}} N \log N)$ (embarrassingly parallel) | $O(B \cdot D)$ (higher L3 cache footprint than GBDT) | Moderate-to-poor (tree averaging pushes $\hat{p}$ away from $0$ and $1$) |
| **GBDT (`XGBoost` / `LightGBM` / `CatBoost`)** | Medium-to-large $N$ ($500\text{--}10^8$), heterogeneous $d \le 5000$ | Heterogeneous numeric + high-cardinality categorical; **scale-invariant** | **First-class** (learned loss-minimizing default child) | Medium-High (exact $O(T L D^2)$ TreeSHAP + monotone bounds) | $O(T \cdot \#\text{bins} \cdot d + T N)$ (`hist` / oblivious trees) | **$O(T \cdot D)$** ($\sim 0.1\text{--}2\text{ ms}$, ultra-fast SIMD in CatBoost) | Good under log-loss + early stopping; apply Platt/Isotonic for risk pricing |
| **Kernel SVM (RBF / Poly)** | Small-to-medium $N$ ($\le 5 \times 10^4$), dense moderate $d$ | Continuous dense; **strict standardization required** | None (must impute) | Low (dual support-vector expansion) | $O(N^2 d)$ to $O(N^3)$ (prohibitive at large $N$) | $O(N_{\mathrm{SV}} d)$ | **None natively** (hinge margin; requires internal CV Platt scaling) |
| **$K$-Nearest Neighbors** | Small-to-medium $N$, **low $d \le 20$** (or learned low-$d$ embeddings) | Continuous / cosine embeddings; **strict metric scaling** | None (distance undefined without imputation) | Local example-based ("5 closest historical cases") | $O(1)$ lazy (or $O(N d \log N)$ KD/HNSW index build) | $O(Nd)$ brute-force; $O(\log N)$ ANN | Coarse discrete step fractions $k_+ / K$ |
| **Naive Bayes (Gaussian / Multinomial)** | Tiny $N$ (cold-start) or ultra-fast high-$d$ sparse bag-of-words | Continuous (Gaussian) or discrete counts (Multinomial) | Ignores missing coordinate $j$ cleanly at inference | **High** (additive per-feature log-likelihood ratios) | **$O(Nd)$** single streaming pass | **$O(K d)$** | **Very Poor** (double-counting correlated features pushes $\hat{p} \to 0$ or $1$) |

```mermaid
flowchart TD
    START["Structured / Tabular Supervised Problem"] --> Q1{"High-dimensional sparse (d >> N) or strict sub-50us linear SLA?"}
    Q1 -->|"Yes"| GLM["Ch 2.1: Regularized GLM (Logistic / Ridge / Elastic Net)"]
    Q1 -->|"No"| Q2{"Time-series trend extrapolation beyond training range?"}
    Q2 -->|"Yes"| HYB["Ch 2.1 + 2.2: Detrend with Linear / ARIMA + GBDT on Residuals"]
    Q2 -->|"No"| Q3{"Sample size N < 500 or cold-start strict regulatory scorecard?"}
    Q3 -->|"Yes"| SMALL["Ch 2.1 / 2.3: Penalized GLM, Naive Bayes, or Shallow Monotone Tree"]
    Q3 -->|"No (Heterogeneous Tabular)"| GBDT["Ch 2.2 + 2.4: Tuned GBDT (LightGBM / CatBoost / XGBoost) + Calibration"]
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

1. **[Chapter 2.1: Linear Models, Convex Optimization & Regularization](01-linear-models-optimization-and-regularization.md)** — Geometric OLS projections, normal equations vs. QR/SVD numerical stability, Ridge ($L_2$), Lasso ($L_1$ subgradients and soft-thresholding exact sparsity), Elastic Net, Logistic/Softmax GLMs, and convex optimization (Lipschitz smoothness, strong convexity, GD, Mini-batch SGD, Momentum, Nesterov, L-BFGS, FISTA).
2. **[Chapter 2.2: Decision Trees, Random Forests & Gradient Boosting](02-trees-ensembles-and-gradient-boosting.md)** — CART splitting criteria & cost-complexity pruning, Bagging & Random Forest variance correlation floor $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$, OOB & permutation vs. MDI feature importance, second-order Newton Taylor expansion in XGBoost ($w_j^* = -G_j/(H_j+\lambda)$), LightGBM histograms/leaf-wise growth, CatBoost ordered target encoding, stacking, and why GBDTs remain SOTA on heterogeneous tabular data.
3. **[Chapter 2.3: Kernels, Neighbors, Probabilistic Models & Unsupervised Learning](03-kernels-neighbors-probabilistic-and-unsupervised.md)** — High-dimensional distance concentration, $K$-NN, log-space Naive Bayes with Laplace smoothing, primal/dual soft-margin SVMs & Mercer kernels, $K$-Means++, Hierarchical & DBSCAN/HDBSCAN clustering, SVD-PCA, t-SNE vs. UMAP failure modes, Isolation Forests, and Matrix Factorization.
4. **[Chapter 2.4: Evaluation, Calibration, Algorithmic Fairness & Time Series](04-evaluation-calibration-fairness-and-time-series.md)** — Imbalanced classification metrics (ROC-AUC vs. PR-AUC, $F_\beta$, MCC, cost-sensitive thresholding), proper scoring rules, reliability diagrams & Platt/Isotonic calibration, Stratified/Group/Nested/Purged Walk-Forward CV, forecasting stationarity & MASE/sMAPE, and the Chouldechova-Kleinberg fairness impossibility theorem.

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
