# Chapter 2.2: Decision Trees, Bagging Ensembles & Gradient Boosting

Axis-aligned decision trees and their ensembles—Random Forests and Gradient Boosted Decision Trees (GBDTs)—are the workhorse architectures of structured tabular machine learning. Understanding their exact splitting criteria, variance-correlation bounds, and second-order functional Newton steps explains both why GBDTs routinely outperform deep neural networks on heterogeneous tables and where tree ensembles fail silently in production.

---

## 1. CART Decision Trees & Cost-Complexity Pruning

A **Classification and Regression Tree (CART)** recursively partitions $\mathbb{R}^d$ into $T$ disjoint axis-aligned hyper-rectangles $\{R_1, \dots, R_T\}$, assigning a constant prediction $\hat{c}_m$ to every observation falling in leaf $R_m$. At internal node $m$ holding $n_m$ training observations, greedy top-down induction evaluates candidate feature-threshold pairs $(j, s)$ partitioning $R_m$ into $R_L(j, s) = \{\mathbf{x} \in R_m : x_j \le s\}$ and $R_R(j, s) = \{\mathbf{x} \in R_m : x_j > s\}$ to maximize weighted impurity reduction:

$$
\Delta I(j, s) = I(R_m) - \frac{n_L}{n_m} I(R_L) - \frac{n_R}{n_m} I(R_R)
$$

### Node Impurity Functions & Optimal Leaf Predictions

Let $\hat{p}_{mk} = \frac{1}{n_m}\sum_{i \in R_m} \mathbb{I}[y_i = k]$ denote empirical class-$k$ proportion in node $m$:

| Task & Criterion | Node Impurity Formula $I(R_m)$ | Optimal Leaf Constant $\hat{c}_m$ | Computational & Splitting Behavior |
| :--- | :--- | :--- | :--- |
| **Gini Impurity** (Classification) | $\sum_{k=1}^K \hat{p}_{mk}(1 - \hat{p}_{mk}) = 1 - \sum_{k=1}^K \hat{p}_{mk}^2$ | $\arg\max_k \hat{p}_{mk}$ (or vector $\hat{\mathbf{p}}_m$) | Fast (no `log`); tends to isolate dominant class into pure branch. |
| **Shannon Entropy** (Classification) | $-\sum_{k=1}^K \hat{p}_{mk} \log \hat{p}_{mk}$ | $\arg\max_k \hat{p}_{mk}$ (or vector $\hat{\mathbf{p}}_m$) | Information gain; produces slightly more balanced binary splits. |
| **MSE Variance** (Regression) | $\frac{1}{n_m}\sum_{i \in R_m} (y_i - \bar{y}_m)^2$ | Sample mean $\bar{y}_m$ | Fast prefix-sum $O(n_m)$ evaluation; sensitive to extreme $y$ outliers. |
| **MAE Deviation** (Robust Reg.) | $\frac{1}{n_m}\sum_{i \in R_m} \lvert y_i - \tilde{y}_m \rvert$ | Sample median $\tilde{y}_m$ | Outlier-resistant ($50\%$ breakdown), slower split search than MSE. |

### Minimal Cost-Complexity Pruning
Unconstrained trees split until leaves reach $n_m = 1$, achieving near-zero bias and severe high-variance step boundaries. **Cost-Complexity Pruning** grows a large tree $\mathcal{T}_0$ and minimizes the penalized subtree risk over subtrees $\mathcal{T} \subset \mathcal{T}_0$:

$$
R_\alpha(\mathcal{T}) = \sum_{m=1}^{|\mathcal{T}|} n_m I(R_m) + \alpha |\mathcal{T}|, \qquad \alpha \ge 0
$$

As $\alpha$ increases continuously from $0$, internal branches collapse in a deterministic, nested **weakest-link** sequence $\mathcal{T}_0 \supset \mathcal{T}_1 \supset \dots \supset \mathcal{T}_{\mathrm{root}}$ computable in closed form via per-branch effective $\alpha_{\mathrm{eff}}(t) = \frac{R(t) - R(\mathcal{T}_t)}{|\mathcal{T}_t| - 1}$, with $\alpha^*$ chosen by cross-validation.

---

## 2. Bootstrap Aggregation (Bagging) & Random Forests

Suppose we average $B$ identically distributed base estimators $\{\hat{f}_b(\mathbf{x})\}_{b=1}^B$, each having marginal variance $\sigma^2 = \mathrm{Var}[\hat{f}_b(\mathbf{x})]$ and average pairwise correlation $\rho = \mathrm{Corr}\big(\hat{f}_b(\mathbf{x}), \hat{f}_{b'}(\mathbf{x})\big)$ ($b \ne b'$). Expanding $\mathrm{Var}\big(\frac{1}{B}\sum_{b=1}^B \hat{f}_b(\mathbf{x})\big) = \frac{1}{B^2}\big(B\sigma^2 + B(B-1)\rho\sigma^2\big)$ gives:

$$
\mathrm{Var}\!\left(\frac{1}{B}\sum_{b=1}^B \hat{f}_b(\mathbf{x})\right) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2
$$

1. **Bootstrap Sampling & Out-of-Bag (OOB) Validation (i.i.d. Only!):** Drawing $n$ rows with replacement leaves each observation excluded from tree $b$ with probability $(1 - \frac{1}{n})^n \xrightarrow{n \to \infty} e^{-1} \approx 0.368$. Scoring each row $\mathbf{x}_i$ exclusively across the $\approx 0.368 B$ trees that never saw row $i$ yields an unbiased **OOB validation score** at zero extra training cost **strictly when observations are exchangeable i.i.d. draws**. *Critical caveat:* on **grouped/clustered entities** (`patient_id`, `user_id`) or **autocorrelated time-series data**, row-level bootstrapping places sibling entity rows and future $t + 1$ timestamps inside the training bags of trees scoring row $i$, causing severe entity and look-ahead OOB leakage—always validate those regimes on external `GroupKFold` or purged walk-forward splits!
2. **Why Feature Subsampling ($m_{\mathrm{try}}$) Unlocks Random Forests:** In pure bagging ($m_{\mathrm{try}} = d$), if one or two strong predictors dominate root splits, every bootstrap tree shares nearly identical upper topology ($\rho \approx 0.8$), trapping ensemble variance at the $\rho \sigma^2$ floor regardless of how large $B$ grows. **Random Forests** sample a fresh random subset of $m_{\mathrm{try}}$ candidate features *at every node* ($m_{\mathrm{try}} = \lfloor\sqrt{d}\rfloor$ for classification; $\lfloor d/3 \rfloor$ for regression), decorrelating trees ($\rho \downarrow$) so ensemble variance drops sharply. Note that **increasing $B$ in a Random Forest never causes overfitting**—it strictly reduces Monte Carlo variance $(1-\rho)\sigma^2/B \to 0$.
3. **MDI Impurity Bias vs. Permutation Importance & TreeSHAP:**

| Attribution Method | Computation Scope | High-Cardinality Noise Bias | Collinear Twin Behavior | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Mean Decrease in Impurity (MDI)** | In-sample training splits | **Severely biased** (favors continuous/ID cols with many cutpoints) | Arbitrarily dilutes credit | Avoid for feature selection or reporting. |
| **Permutation Importance** | Held-out validation fold | **Unbiased** (shuffling noise col yields $\Delta\text{metric} \approx 0$) | Understates *both* twins when shuffled singly | Strong model-agnostic validation audit. |
| **Exact TreeSHAP** | Train or held-out fold | Low bias on held-out loss; local + global additivity | Splits game-theoretic Shapley credit fairly | **Production gold standard** for GBDT/RF explanations. |

---

## 3. Gradient Boosted Decision Trees (GBDT): Second-Order Derivation

Whereas Random Forests average *independent deep* trees to reduce **variance**, **Gradient Boosting** fits *sequential shallow* trees ($t = 1, \dots, M$) to reduce **bias**: $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)$ with shrinkage $\eta \in (0, 0.3]$.

Following **XGBoost** (Chen & Guestrin, 2016), stage $t$ minimizes the regularized empirical risk $\mathcal{L}^{(t)} = \sum_{i=1}^n \ell\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \Omega(f_t)$, where tree complexity $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$ penalizes leaf count $T$ ($\gamma \ge 0$) and squared leaf weights ($\lambda \ge 0$). Expanding $\ell$ via **second-order Taylor series** around $\hat{y}_i^{(t-1)}$ using gradient $g_i = \partial_{\hat{y}^{(t-1)}} \ell(y_i, \hat{y}_i^{(t-1)})$ and curvature (Hessian) $h_i = \partial_{\hat{y}^{(t-1)}}^2 \ell(y_i, \hat{y}_i^{(t-1)})$ (for squared error $\frac{1}{2}(y - \hat{y})^2$: $g_i = \hat{y}_i - y_i, h_i = 1$; for logistic log-loss: $g_i = p_i - y_i, h_i = p_i(1 - p_i)$) and dropping constants:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2
$$

Let $I_j = \{i : q(\mathbf{x}_i) = j\}$ index rows routed to leaf $j$ with weight $w_j$, and define leaf sums $G_j = \sum_{i \in I_j} g_i$ and $H_j = \sum_{i \in I_j} h_i$. Re-indexing the sum over leaves decouples into $T$ independent 1D quadratics:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^T \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T
$$

Setting $\frac{\partial \tilde{\mathcal{L}}^{(t)}}{\partial w_j} = G_j + (H_j + \lambda)w_j = 0$ yields the **closed-form Newton leaf weight** $w_j^*$ and optimal tree score $\tilde{\mathcal{L}}^{(t)*}$:

$$
w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)*} = -\frac{1}{2}\sum_{j=1}^T \frac{G_j^2}{H_j + \lambda} + \gamma T
$$

Evaluating any candidate split partitioning parent node $I = I_L \cup I_R$ therefore yields the exact **GBDT Split Gain**:

$$
\mathcal{G}_{\mathrm{split}} = \frac{1}{2}\left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
$$

For **missing (`NaN`) entries**, sparsity-aware split search scans only observed values while testing routing the entire `NaN` block `(G_nan, H_nan)` either Left or Right—learning optimal MNAR missing-value branches automatically!

---

## 4. 2026 Tabular Landscape: GBDTs vs. Tabular Foundation Models (`TabPFN-v2`, `TabICL`) & `TabM`

```mermaid
flowchart LR
    A["Tabular Architecture Selection"] --> B{"Scale, Hardware & Governance Constraints?"}
    B -->|"n <= 50,000, d <= 500 + GPU + Zero-HPO Speed"| TFM["TabPFN-v2 / TabICL: Single-Pass In-Context PFN"]
    B -->|"End-to-End Multimodal Backprop / Neural Fusion"| TABM["TabM: PLE Numeric Embeddings + Rank-1 BatchEnsemble MLP"]
    B -->|"Large n (>10^5), Fast HPO, High Sparsity"| C["LightGBM: Leaf-Wise + Histograms + GOSS + EFB"]
    B -->|"High-Cardinality Categoricals / Sub-100us CPU SLA"| D["CatBoost: Oblivious Symmetric 2^D Table + Ordered Stats"]
    B -->|"Monotone Constraints / Distributed Multi-GPU"| E["XGBoost (tree_method='hist'): Depth-Wise + Quantile Sketch"]
```

| Architectural Dimension | XGBoost | LightGBM | CatBoost |
| :--- | :--- | :--- | :--- |
| **Tree Growth Policy** | **Depth-wise** level-by-level up to `max_depth` (or `lossguide`) | **Leaf-wise** best-first expanding max-gain leaf up to `num_leaves` | **Oblivious (Symmetric) Trees** (same feature & cut across entire depth $k$) |
| **Histogram & Sampling** | $h_i$-weighted quantile sketch + 256-bin `hist` | Histogram subtraction + **GOSS** (keeps top-$a\%$ large-$\lvert g_i \rvert$ rows, upweights $b\%$ small-$\lvert g_i \rvert$ sample) + **EFB** (bundles exclusive sparse cols) | Vectorized symmetric histograms + Minimum Variance Sampling |
| **Categorical Features** | Partition-based / one-hot | Optimal split sorting bins by $G_{\mathrm{cat}} / H_{\mathrm{cat}}$ | **Ordered Target Statistics** (online permutation priors + auto combinations) |
| **Serving & Overfit Profile** | Predictable depth control | Fastest training; overfits small $n$ if `num_leaves` unconstrained | **Fastest branchless SIMD lookup** ($2^D$ flat table for tree depth $D \approx 6$); strongest implicit reg. |

### Why GBDTs Beat Classic MLPs—and How `TabPFN-v2` & `TabM` Changed Small-to-Medium Tables
Classic benchmarks (Grinsztajn et al., NeurIPS 2022) isolated three inductive-bias advantages of GBDTs over standard MLPs: (1) **rotational non-invariance** (axis-aligned splits ignore uninformative noise columns that degrade rotationally invariant dense layers); (2) **sharp step discontinuities** (capturing hard domain cutoffs without neural spectral smoothing); and (3) **strict monotonic-scale invariance**.

By 2026, two deep architectures closed the gap on small-to-medium tables while leaving large-scale/low-latency production firmly in GBDT territory:
- **Tabular Foundation Models (`TabPFN-v2`, `TabICL`):** Pretrained offline across millions of synthetic Structural Causal Model (SCM) tasks to approximate the Bayesian posterior predictive distribution $p(y_{\mathrm{test}} \mid \mathbf{x}_{\mathrm{test}}, \mathcal{D}_{\mathrm{train}})$ via two-way row/column attention **in a single forward pass with zero gradient updates or HPO**.
- **Parameter-Efficient Deep Ensembles (`TabM`):** Combines piecewise-linear/periodic numerical embeddings (`PLE`) with shared-backbone rank-1 `BatchEnsemble` adapters, delivering competitive accuracy when differentiable end-to-end gradient flow into text/vision encoders is required.
- **Concrete Production Decision Rule:**
  1. **Default to `TabPFN-v2` / `TabICL`** when **$n \le 5 \times 10^4$ and $d \le 500$**, a GPU is available ($10\text{--}200\text{ ms}$ batch inference), and zero-HPO statistical efficiency on scarce data is paramount.
  2. **Default to `LightGBM` / `CatBoost` / `XGBoost`** whenever **$n > 10^5$** (up to $10^8+$ rows), **sub-millisecond CPU serving** ($0.05\text{--}1\text{ ms}$) is required, **regulatory monotonicity constraints** (`monotone_constraints`) or exact `TreeSHAP` adverse-action codes are mandated, or wide sparse schemas exceed $d > 500$.

---

## 5. Reference Implementation: Sparsity-Aware Second-Order GBDT Booster

```python
from dataclasses import dataclass
import numpy as np


@dataclass
class StumpNode:
    feature_idx: int
    threshold: float
    nan_go_left: bool
    weight_left: float
    weight_right: float


def best_gbdt_split_1d(
    x_col: np.ndarray, grad: np.ndarray, hess: np.ndarray, reg_lambda: float = 1.0, gamma: float = 0.0, min_hess: float = 1.0
) -> tuple[float, float, bool, float, float]:
    """Exact 2nd-order split search evaluating both interior cutpoints and pure observed-vs-NaN splits."""
    g_tot, h_tot = float(np.sum(grad)), float(np.sum(hess))
    parent_term = (g_tot**2) / (h_tot + reg_lambda)

    obs = ~np.isnan(x_col)
    if not np.any(obs):
        return 0.0, float("nan"), True, 0.0, 0.0
    x_o, g_o, h_o = x_col[obs], grad[obs], hess[obs]
    g_obs, h_obs = float(np.sum(g_o)), float(np.sum(h_o))
    g_nan, h_nan = g_tot - g_obs, h_tot - h_obs

    best = (0.0, float("nan"), True, 0.0, 0.0)
    # 1. Pure missingness split (thr = +inf routes all observed Left; nan_left = False routes NaNs Right)
    if h_obs >= min_hess and h_nan >= min_hess:
        gain_miss = 0.5 * ((g_obs**2) / (h_obs + reg_lambda) + (g_nan**2) / (h_nan + reg_lambda) - parent_term) - gamma
        if gain_miss > best[0]:
            wl = float(-g_obs / (h_obs + reg_lambda))
            wr = float(-g_nan / (h_nan + reg_lambda))
            best = (float(gain_miss), float("inf"), False, wl, wr)

    # 2. Interior numeric threshold splits across distinct observed values
    if x_o.size < 2:
        return best
    order = np.argsort(x_o)
    xs, gs, hs = x_o[order], g_o[order], h_o[order]
    cuts = np.where(xs[:-1] < xs[1:])[0]
    if cuts.size == 0:
        return best

    gp, hp = np.cumsum(gs)[cuts], np.cumsum(hs)[cuts]
    thrs = 0.5 * (xs[cuts] + xs[cuts + 1])

    for nan_left in (True, False):
        gl = gp + (g_nan if nan_left else 0.0)
        hl = hp + (h_nan if nan_left else 0.0)
        gr, hr = g_tot - gl, h_tot - hl
        ok = (hl >= min_hess) & (hr >= min_hess)
        if not np.any(ok):
            continue
        gains = 0.5 * ((gl[ok] ** 2) / (hl[ok] + reg_lambda) + (gr[ok] ** 2) / (hr[ok] + reg_lambda) - parent_term) - gamma
        k = int(np.argmax(gains))
        if gains[k] > best[0]:
            wl = float(-gl[ok][k] / (hl[ok][k] + reg_lambda))
            wr = float(-gr[ok][k] / (hr[ok][k] + reg_lambda))
            best = (float(gains[k]), float(thrs[ok][k]), nan_left, wl, wr)
    return best


class MiniLogisticGBDT:
    """Minimal 2nd-order Newton GBDT classifier using sparsity-aware decision stumps."""

    def __init__(self, n_estimators: int = 40, lr: float = 0.2, reg_lambda: float = 1.0) -> None:
        self.n_estimators = n_estimators
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.base_logit_: float = 0.0
        self.trees_: list[StumpNode] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MiniLogisticGBDT":
        p0 = float(np.clip(np.mean(y), 1e-6, 1.0 - 1e-6))
        self.base_logit_ = float(np.log(p0 / (1.0 - p0)))
        raw = np.full(X.shape[0], self.base_logit_, dtype=np.float64)
        self.trees_ = []

        for _ in range(self.n_estimators):
            probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
            grad = probs - y
            hess = np.clip(probs * (1.0 - probs), 1e-6, 0.25)
            best_feat, best_tuple = -1, (0.0, float("nan"), True, 0.0, 0.0)
            for j in range(X.shape[1]):
                cand = best_gbdt_split_1d(X[:, j], grad, hess, reg_lambda=self.reg_lambda)
                if cand[0] > best_tuple[0]:
                    best_feat, best_tuple = j, cand
            if best_feat < 0:
                break
            _, thr, nan_left, wl, wr = best_tuple
            node = StumpNode(best_feat, thr, nan_left, wl, wr)
            self.trees_.append(node)
            col = X[:, best_feat]
            go_left = np.where(np.isnan(col), nan_left, col <= thr)
            raw += self.lr * np.where(go_left, wl, wr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return predicted positive-class probabilities P(Y = 1 | X) of shape (n,)."""
        raw = np.full(X.shape[0], self.base_logit_, dtype=np.float64)
        for node in self.trees_:
            col = X[:, node.feature_idx]
            go_left = np.where(np.isnan(col), node.nan_go_left, col <= node.threshold)
            raw += self.lr * np.where(go_left, node.weight_left, node.weight_right)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    X_syn = rng.standard_normal((250, 4))
    # Column 0 is constant 1.0 when observed and NaN when missing (pure MNAR badge!)
    X_syn[:, 0] = np.where(rng.random(250) < 0.25, np.nan, 1.0)
    y_syn = (np.isnan(X_syn[:, 0]) | (X_syn[:, 1] > 0.2)).astype(float)
    booster = MiniLogisticGBDT(n_estimators=25, lr=0.25).fit(X_syn, y_syn)
    probs_syn = booster.predict_proba(X_syn)
    assert any(np.isposinf(t.threshold) and not t.nan_go_left for t in booster.trees_)
    assert float(np.mean((probs_syn >= 0.5) == y_syn)) > 0.92
```

---

## 6. Production GBDT Failure Modes & Tuning Guardrails

- **Inability to Extrapolate Linear Trends Outside Training Bounds:** Every decision tree is a piecewise-constant step function over $\mathbb{R}^d$. If historical house prices or server load span $[10, 100]$ and live traffic rises to $135$, **every tree clamps predictions flat at the $x = 100$ boundary leaf**! Never feed raw non-stationary trending targets or cumulative counters into GBDTs—model first differences $\Delta y_t$, log-returns, or residuals on top of a regularized linear trend model.
- **Unconstrained Leaf-Wise Overfitting in LightGBM:** Because LightGBM splits leaf-wise (`num_leaves`), setting `num_leaves = 255` on $n = 8{,}000$ rows builds lopsided depth-25 paths memorizing single outlier rows. Always enforce `num_leaves <= 2**max_depth - 1` (e.g., `max_depth=6, num_leaves=31..45`), tune `min_child_samples >= 30` (or `min_sum_hessian_in_leaf`), use column subsampling (`colsample_bytree = 0.7..0.9`), and determine `n_estimators` via early stopping (`learning_rate = 0.03`) on an out-of-time fold.
- **In-Fold Target Encoding Leakage ("Prediction Shift"):** Replacing high-cardinality `merchant_id` with global or same-fold target mean $\bar{y}_c$ leaks row $i$'s own label $y_i$ into its feature, tricking GBDTs into splitting almost exclusively on `merchant_id` during training and failing on cold-start or live traffic. Use CatBoost's native ordered target statistics or strict out-of-fold M-estimate smoothing $\frac{\sum_{i \in c} y_i + m\bar{y}}{n_c + m}$.

---

**Navigation:** Previous: [Chapter 2.1: Linear Models, Optimization & Regularization](./01-linear-models-optimization-and-regularization.md) | Part Index: [Part II: Classical Machine Learning](../02-classical-ml/README.md) | Next: [Chapter 2.3: Kernels, Neighbors, Probabilistic & Unsupervised Learning](./03-kernels-neighbors-probabilistic-and-unsupervised.md)
