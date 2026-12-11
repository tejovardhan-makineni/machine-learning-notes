# Part II: Classical Machine Learning and Tabular Systems

Even in an engineering era headlined by hundred-billion-parameter language models and multimodal agents,
classical machine learning estimators—penalized Generalized Linear Models (`GLM`s), Gradient Boosted Decision Trees (`GBDT`s),
tabular foundation models, kernel machines, unsupervised manifold clusterers, and conformal calibrators—execute
the overwhelming majority of sub-ten-millisecond revenue, credit, clinical, supply-chain, and ranking decisions in production.
Within generative AI architectures themselves, these same estimators form indispensable control planes:
fast sparse-plus-dense hybrid rerankers, prompt-intent routers, toxicity and leakage guardrails, drift detectors, and causal propensity models.
Mastering classical machine learning is not a historical detour before deep learning;
it is the study of convex and functional optimization, inductive bias on structured schemas, and finite-sample uncertainty guarantees under strict latency and interpretability constraints.

Every supervised estimator in Part II is governed by a fundamental statistical conservation law.
Suppose nature generates observations $y = f^*(\mathbf{x}) + \epsilon$, where $f^*(\mathbf{x}) = \mathbb{E}[y \mid \mathbf{x}]$ is the Bayes-optimal regression surface
and $\epsilon$ is independent zero-mean observation noise ($\mathbb{E}[\epsilon \mid \mathbf{x}] = 0$, $\mathrm{Var}(\epsilon \mid \mathbf{x}) = \sigma_\epsilon^2$).
Training a learning algorithm on a random size-$n$ dataset $\mathcal{D} \sim P^n$ yields predictor $\hat{f}_{\mathcal{D}}(\mathbf{x})$ with population average $\bar{f}(\mathbf{x}) = \mathbb{E}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}(\mathbf{x})]$.
Expanding expected out-of-sample squared error $\mathbb{E}_{\mathcal{D}, y}\big[(y - \hat{f}_{\mathcal{D}}(\mathbf{x}))^2 \mid \mathbf{x}\big] = \mathbb{E}_{\mathcal{D}, \epsilon}\big[((f^*(\mathbf{x}) - \bar{f}(\mathbf{x})) + (\bar{f}(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})) + \epsilon)^2 \mid \mathbf{x}\big]$
annihilates all three pairwise cross-terms (since $\mathbb{E}[\epsilon \mid \mathbf{x}] = 0$ independently of $\mathcal{D}$ and $\mathbb{E}_{\mathcal{D}}[\bar{f}(\mathbf{x}) - \hat{f}_{\mathcal{D}}(\mathbf{x})] = 0$),
proving the exact *Bias-Variance-Noise Decomposition*:

$$
\mathbb{E}_{\mathcal{D}, y}\!\left[\big(y - \hat{f}_{\mathcal{D}}(\mathbf{x})\big)^2 \,\Big|\, \mathbf{x}\right] = \underbrace{\big(\bar{f}(\mathbf{x}) - f^*(\mathbf{x})\big)^2}_{\mathrm{Bias}^2(\hat{f}(\mathbf{x}))} + \underbrace{\mathbb{E}_{\mathcal{D}}\!\left[\big(\hat{f}_{\mathcal{D}}(\mathbf{x}) - \bar{f}(\mathbf{x})\big)^2\right]}_{\mathrm{Var}(\hat{f}(\mathbf{x}))} + \underbrace{\sigma_\epsilon^2}_{\text{Irreducible Noise}}
$$

Wolpert and Macready's *No Free Lunch Theorem* complements this identity by proving that when out-of-sample risk is averaged uniformly across *all* mathematically possible functions $f: \mathcal{X} \to \mathcal{Y}$,
no learning algorithm outperforms any other.
Real-world generalization succeeds solely because physical and behavioral processes inhabit structured subsets of function space,
and each estimator family wins precisely where its *inductive bias* matches that geometry:
global additive hyperplanes and coordinate sparsity for regularized `GLM`s;
scale-invariant axis-aligned threshold interactions for `GBDT`s;
synthetic Structural Causal Model (`SCM`) prior predictive inference in a single forward pass for tabular Transformers (`TabPFN-v2`);
or local metric smoothness in reproducing kernel Hilbert spaces for `SVM`s and Gaussian Processes.

```mermaid
flowchart TD
    TAB["Structured / Tabular Supervised Workload"] --> Q1{"Ultra-sparse high-d (d >> n) or sub-50us CPU SLA?"}
    Q1 -->|"Yes"| CH4["Ch 4: Regularized GLM (Ridge / Elastic Net / L2-Logistic)"]
    Q1 -->|"No"| Q2{"Requires trend extrapolation or purged horizon forecasting?"}
    Q2 -->|"Yes"| CH7["Ch 4 + Ch 7: Linear / TSFM (Chronos-2) Trend + GBDT Residuals"]
    Q2 -->|"No"| Q3{"Small-to-medium table (n <= 50k, d <= 500) with GPU & zero-HPO priority?"}
    Q3 -->|"Yes"| TFM["Ch 5: Tabular Foundation Model (TabPFN-v2) or TabM"]
    Q3 -->|"No (Large n, sub-ms CPU SLA, or monotone risk constraints)"| GBDT["Ch 5 + Ch 7: Histogram GBDT (LightGBM / CatBoost / XGBoost) + Conformal Calibration"]
```

Part II develops these estimator families, their exact optimization solvers, and their production verification harnesses across four chapters.
**Chapter 4** derives Ordinary Least Squares solver stability (`QR`/`SVD`/`LSQR` vs. normal equations), the Gauss-Markov theorem,
$L_1$/$L_2$/Elastic-Net sparsity geometry (exposing `scikit-learn`'s sample-size scaling trap), `GLM` convexity,
Nesterov accelerated proximal methods (`FISTA` with adaptive restart), and damped Newton-`IRLS` / `L-BFGS`.
**Chapter 5** builds `CART` pruning, Random Forest variance floors, unbiased permutation and `TreeSHAP` attributions,
second-order Newton `GBDT` mechanics across `XGBoost`, `LightGBM`, and oblivious-tree `CatBoost`,
and benchmarks the 2026 tabular boundary against zero-shot `TabPFN-v2` and `TabM`.
**Chapter 6** analyzes high-dimensional Euclidean distance concentration, log-space Naive Bayes, Soft-Margin `SVM` duals,
Gaussian Process posterior uncertainty, `K-Means++`, `GMM` Expectation-Maximization, `HDBSCAN`, `SVD-PCA`,
`t-SNE`/`UMAP` distortion traps, Isolation Forests, and `ALS` matrix factorization.
**Chapter 7** completes the tabular lifecycle with proper scoring rules, Platt and tie-safe PAVA isotonic calibration,
finite-sample *Conformal Prediction* (`Split`, `CQR`, `APS`), right-censored survival analysis,
purged walk-forward time-series validation (`Chronos-2`/`TimesFM`), Bayesian hyperparameter optimization (`TPE`/`ASHA`),
and Chouldechova-Kleinberg algorithmic fairness impossibility theorems.

| Estimator Family | Sweet-Spot $(n, d)$ Regime | Feature Scaling & Nulls | Serving Latency | Native Calibration & Uncertainty |
| :--- | :--- | :--- | :--- | :--- |
| **Regularized GLM (Ch 4)** | Any $n$; excels at sparse $d \gg n$ ($10^7$) | Strict `z`-score + `_isna` mask | $< 10\,\mu\text{s}$ ($O(d)$ dot) | Strong log-loss MLE (audit high-$\lambda$ bias) |
| **Histogram GBDT (Ch 5)** | $n \in [500, 10^8]$, mixed $d \le 5{,}000$ | Scale-invariant; native `NaN` routing | $0.05\text{--}2\text{ ms}$ ($O(MD)$) | Good with early stop; wrap in Isotonic / Conformal |
| **`TabPFN-v2` / `TabM` (Ch 5)** | $n \le 50{,}000, d \le 500$ (GPU) | Internal scaling & `NaN` tokens | $1\text{--}150\text{ ms}$ (GPU) | Strong Bayesian posterior predictive approximation |
| **Kernel SVM / GP (Ch 6)** | Dense $n \le 3 \times 10^4$, moderate $d$ | Strict metric scaling; must impute | $O(n_{\mathrm{SV}}d)$ to $O(n^2)$ | None (`SVM` hinge) vs. exact analytic posterior (`GP`) |
| **Conformal Wrappers (Ch 7)** | Any base model + $n_{\mathrm{cal}} \ge 500$ | Inherits base pipeline | $+1\,\mu\text{s}$ quantile lookup | Exact finite-sample $1 - \alpha$ marginal coverage |
