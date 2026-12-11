# Chapter 5: Decision Trees, Gradient Boosting Machines, and Tabular Foundation Models

Why did axis-aligned decision tree ensembles continue to dominate enterprise credit scoring, fraud detection, click-through estimation, and clinical risk tables long after deep neural networks conquered computer vision and natural language? Unlike pixels on a regular spatial grid or subword tokens in a causal sequence, columns in a relational table lack shared metric geometry: an applicant's `debt_to_income` ratio, a categorical `merchant_mcc` code, an integer `days_since_delinquency` counter, and a structurally missing `prior_bankruptcy_date` carry heterogeneous units, heavy-tailed skew, sharp policy cutoffs, and high proportions of uninformative noise columns. Rotational invariance—an asset for dense multilayer perceptrons operating on isotropic embeddings—becomes a statistical liability on raw tables, mixing noisy coordinates into every hidden unit and smoothing over hard regulatory step boundaries (Grinsztajn et al., 2022). Only in 2025–2026 did in-context **Tabular Foundation Models** (`TabPFN-v2`, `TabICL`) and parameter-efficient deep tabular ensembles (`TabM`) redraw the small-to-medium regime of that boundary, while second-order **Gradient Boosted Decision Trees (GBDTs)** remain unchallenged at web scale and sub-millisecond CPU latency.

## 5.1 Recursive Partitioning and Cost-Complexity Pruning

Whereas the penalized generalized linear models of Chapter 4 slice $\mathbb{R}^d$ with global hyperplanes, a **Classification and Regression Tree (CART)** recursively partitions the feature space into $T$ disjoint, axis-aligned hyper-rectangles $\{R_1, R_2, \dots, R_T\}$ and assigns a constant prediction $\hat{c}_m$ to every observation falling inside leaf $R_m$. Because globally optimal binary tree construction is NP-hard, CART grows trees top-down via a greedy one-step lookahead. At an internal node $m$ holding $n_m$ training observations, the induction loop evaluates candidate feature-threshold pairs $(j, s)$ that divide $R_m$ into a left child $R_L(j, s) = \{\mathbf{x} \in R_m : x_j \le s\}$ of size $n_L$ and a right child $R_R(j, s) = \{\mathbf{x} \in R_m : x_j > s\}$ of size $n_R$, selecting $(j^*, s^*)$ to maximize the weighted reduction in node impurity:

$$
\Delta I(j, s) = I(R_m) - \frac{n_L}{n_m} I(R_L) - \frac{n_R}{n_m} I(R_R)
$$

Because inequality comparisons $x_j \le s$ depend solely on coordinate rank order, tree induction is invariant to any strictly increasing monotonic transformation of individual features—logarithmic scaling, quantile normalization, or unit conversion leaves every split decision unchanged. Letting $\hat{p}_{mk} = \frac{1}{n_m}\sum_{i \in R_m} \mathbb{I}[y_i = k]$ denote the empirical proportion of class $k \in \{1, \dots, K\}$ inside node $m$, standard CART implementations pair task-specific impurity measures with their exact risk-minimizing leaf constants:

| Task & Criterion | Node Impurity Formula $I(R_m)$ | Optimal Leaf Constant $\hat{c}_m$ | Computational & Splitting Behavior |
| :--- | :--- | :--- | :--- |
| **Gini Impurity** (Classification) | $\sum_{k=1}^K \hat{p}_{mk}(1 - \hat{p}_{mk}) = 1 - \sum_{k=1}^K \hat{p}_{mk}^2$ | $\arg\max_k \hat{p}_{mk}$ (or vector $\hat{\mathbf{p}}_m$) | Fast arithmetic (no `log`); tends to isolate the dominant class into a pure branch. |
| **Shannon Entropy** (Classification) | $-\sum_{k=1}^K \hat{p}_{mk} \ln \hat{p}_{mk}$ | $\arg\max_k \hat{p}_{mk}$ (or vector $\hat{\mathbf{p}}_m$) | Mutual-information gain; produces slightly more balanced binary child sizes. |
| **MSE Variance** (Regression) | $\frac{1}{n_m}\sum_{i \in R_m} (y_i - \bar{y}_m)^2$ | Sample mean $\bar{y}_m$ | Prefix-sum $O(n_m)$ evaluation after sorting; sensitive to extreme $y$ outliers. |
| **MAE Deviation** (Robust Reg.) | $\frac{1}{n_m}\sum_{i \in R_m} \lvert y_i - \tilde{y}_m \rvert$ | Sample median $\tilde{y}_m$ | Outlier-resistant ($50\%$ breakdown point), but slower split scans than MSE. |

Left unconstrained, greedy partitioning continues until every leaf isolates a single training row ($n_m = 1$) or identical feature ties, yielding near-zero training bias at the cost of extreme variance: a tiny perturbation of the sample shifts root thresholds and cascades into a completely altered lower topology. **Minimal Cost-Complexity Pruning** tames this instability by growing a deep tree $\mathcal{T}_0$ (subject to a small minimum leaf size) and minimizing a leaf-penalized empirical risk across pruned subtrees $\mathcal{T} \subset \mathcal{T}_0$:

$$
R_\alpha(\mathcal{T}) = \sum_{m=1}^{|\mathcal{T}|} n_m I(R_m) + \alpha |\mathcal{T}|, \qquad \alpha \ge 0
$$

As the complexity parameter $\alpha$ increases continuously from $0$, internal subtrees collapse in a finite, deterministic, nested **weakest-link** sequence $\mathcal{T}_0 \supset \mathcal{T}_1 \supset \dots \supset \mathcal{T}_{\mathrm{root}}$. Each internal node $t$ carrying subtree $\mathcal{T}_t$ admits a closed-form collapse threshold $\alpha_{\mathrm{eff}}(t) = \frac{R(t) - R(\mathcal{T}_t)}{|\mathcal{T}_t| - 1}$, enabling cross-validation to select the optimal $\alpha^*$. Even after optimal pruning, a fundamental geometric limitation governs every tree-based predictor: because $\hat{f}(\mathbf{x}) = \sum_{m=1}^T \hat{c}_m \mathbb{I}[\mathbf{x} \in R_m]$ is a piecewise-constant step function, **no decision tree or tree ensemble can extrapolate linear or monotonic trends outside the bounding box of its training coordinates**. If historical server load or housing prices span $[10, 100]$ and live traffic drifts to $135$, every tree clamps its prediction flat at the $x = 100$ boundary leaf; non-stationary series must therefore be differenced, detrended with a linear base model, or expressed as stationary ratios prior to tree fitting.

## 5.2 Bagging Variance Floors, Random Forests, and Feature Attribution

Even an optimally pruned single CART tree remains brittle compared to smooth functional estimators. **Bootstrap Aggregation (Bagging)** attacks prediction variance directly by averaging $B$ deep, low-bias base trees $\{\hat{f}_b(\mathbf{x})\}_{b=1}^B$ trained on independent $n$-row bootstrap resamples drawn with replacement. To quantify exactly how far averaging can compress error, suppose the $B$ base estimators are identically distributed at query point $\mathbf{x}$ with marginal variance $\sigma^2 = \mathrm{Var}[\hat{f}_b(\mathbf{x})]$ and average pairwise correlation $\rho = \mathrm{Corr}\big(\hat{f}_b(\mathbf{x}), \hat{f}_{b'}(\mathbf{x})\big)$ for $b \ne b'$. Expanding the variance of the sample mean $\frac{1}{B}\sum_{b=1}^B \hat{f}_b(\mathbf{x})$ separates $B$ diagonal variance terms from $B(B - 1)$ off-diagonal covariance terms:

$$
\mathrm{Var}\!\left(\frac{1}{B}\sum_{b=1}^B \hat{f}_b(\mathbf{x})\right) = \frac{1}{B^2}\Big(B\sigma^2 + B(B - 1)\rho\sigma^2\Big) = \rho \sigma^2 + \frac{1 - \rho}{B}\sigma^2
$$

This decomposition exposes both the strength and the structural ceiling of ensemble averaging. First, **increasing the number of trees $B$ in a bagging or Random Forest ensemble never causes overfitting**: as $B \to \infty$, the Monte Carlo sampling term $\frac{1 - \rho}{B}\sigma^2$ decays monotonically to zero while single-tree bias remains invariant. Second, pure bagging ($m_{\mathrm{try}} = d$) hits a hard **correlation floor** $\rho \sigma^2$. Whenever one or two high-signal predictors dominate the table, virtually every bootstrap resample selects those same features at its top splits, inducing heavily correlated upper tree topologies ($\rho \approx 0.7\text{--}0.85$) that trap ensemble variance near $\rho \sigma^2$ even at $B = 10{,}000$. **Random Forests** (Breiman, 2001) break this structural correlation by drawing a fresh uniform random subset of $m_{\mathrm{try}}$ candidate features *at every internal node split* (conventionally $m_{\mathrm{try}} = \lfloor\sqrt{d}\rfloor$ for classification and $\lfloor d / 3 \rfloor$ for regression). Temporarily withholding dominant predictors forces trees to split on secondary signals, driving $\rho$ sharply downward so the floor $\rho \sigma^2$ drops far more than single-tree variance $\sigma^2$ rises.

Because bootstrap sampling draws $n$ rows with replacement, any specific observation $i$ avoids selection in tree $b$ with probability $(1 - \frac{1}{n})^n \xrightarrow{n \to \infty} e^{-1} \approx 0.368$. Scoring each training row $\mathbf{x}_i$ exclusively across the $\approx 0.368 B$ trees whose bootstrap bags excluded row $i$ provides an **Out-of-Bag (OOB)** generalization estimate at zero extra fitting cost—**strictly when training rows are exchangeable i.i.d. draws**. On grouped longitudinal records (`patient_id`, `merchant_id`, `session_id`) or autocorrelated time series, row-level bootstrapping places sibling records from the same entity and future $t + 1$ timestamps directly inside the training bags of trees evaluating row $i$ at time $t$, producing severe OOB lookahead and entity-memorization leakage. Non-i.i.d. tables must always disable OOB model selection in favor of external `GroupKFold` or purged chronological splits (Chapter 3 and Chapter 7).

Extracting trustworthy explanations from tree ensembles demands equal statistical care. Summing in-sample impurity reductions across all splits on feature $j$—known as **Mean Decrease in Impurity (MDI)**—is severely biased toward continuous columns and high-cardinality identifiers (`zip_code`, `request_uuid`) simply because columns with hundreds of distinct cutpoints offer more random degrees of freedom to shave training impurity by chance. Evaluating attribution cleanly requires moving either to held-out perturbation or exact cooperative game theory:

| Attribution Method | Computation Scope | High-Cardinality Noise Bias | Collinear Twin Behavior | Production Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **Mean Decrease in Impurity (MDI)** | In-sample training splits | **Severely biased** (inflates continuous & ID noise columns) | Arbitrarily dilutes credit across twins | Avoid for feature pruning, governance, or reporting. |
| **Permutation Importance** | Held-out validation fold | **Unbiased** (shuffling pure noise yields $\Delta\text{loss} \approx 0$) | Understates *both* twins when shuffled singly | Reliable model-agnostic global validation audit. |
| **Exact TreeSHAP** | Train or held-out fold | Low bias on held-out loss; exact local + global additivity | Splits game-theoretic Shapley credit fairly | **Production gold standard** for local & global GBDT explanations. |

**Exact TreeSHAP** (Lundberg et al., 2020) exploits the recursive tree structure to compute exact Shapley values across all $2^d$ feature coalitions in $O(T L D^2)$ polynomial time (where $L$ is maximum leaves and $D$ is maximum depth), decomposing every individual prediction $\hat{f}(\mathbf{x}_i) = \phi_0 + \sum_{j=1}^d \phi_{ij}$ into auditable local feature contributions suited for regulated adverse-action disclosures.

## 5.3 Second-Order Functional Newton Boosting and Sparsity-Aware Splits

Random Forests attack variance by averaging *independent deep* trees; **Gradient Boosted Decision Trees (GBDTs)** attack bias by fitting *sequential shallow* trees ($t = 1, \dots, M$) additively in function space, updating predictions via $\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + \eta f_t(\mathbf{x}_i)$ with learning-rate shrinkage $\eta \in (0, 0.3]$. Following the regularized second-order formulation of **XGBoost** (Chen & Guestrin, 2016), stage $t$ chooses regression tree $f_t$ to minimize the penalized empirical risk $\mathcal{L}^{(t)} = \sum_{i=1}^n \ell\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big) + \Omega(f_t)$, where $\Omega(f_t) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$ penalizes leaf count $T$ ($\gamma \ge 0$) and squared leaf weights ($\lambda \ge 0$). Expanding smooth loss $\ell$ to second order around the current margin $\hat{y}_i^{(t-1)}$ via per-row gradient $g_i = \partial_{\hat{y}^{(t-1)}} \ell(y_i, \hat{y}_i^{(t-1)})$ and curvature (Hessian) $h_i = \partial_{\hat{y}^{(t-1)}}^2 \ell(y_i, \hat{y}_i^{(t-1)})$—where squared error $\frac{1}{2}(y - \hat{y})^2$ gives $g_i = \hat{y}_i - y_i, h_i = 1$, and binary logistic log-loss gives $g_i = p_i - y_i, h_i = p_i(1 - p_i)$ with $p_i = \sigma(\hat{y}_i^{(t-1)})$—and dropping the constant $\ell(y_i, \hat{y}_i^{(t-1)})$ yields the quadratic surrogate objective:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^n \left[ g_i f_t(\mathbf{x}_i) + \frac{1}{2} h_i f_t^2(\mathbf{x}_i) \right] + \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2
$$

Let $I_j = \{i : q(\mathbf{x}_i) = j\}$ index the training rows routed to leaf $j$ with scalar leaf output $w_j$, and define aggregated leaf gradient and Hessian statistics $G_j = \sum_{i \in I_j} g_i$ and $H_j = \sum_{i \in I_j} h_i$. Re-indexing the sum over the $T$ disjoint leaves decouples the objective into $T$ independent one-dimensional quadratics:

$$
\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^T \left[ G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2 \right] + \gamma T
$$

Setting $\frac{\partial \tilde{\mathcal{L}}^{(t)}}{\partial w_j} = G_j + (H_j + \lambda)w_j = 0$ solves for the exact **damped Newton leaf weight** $w_j^*$ and corresponding optimal tree objective $\tilde{\mathcal{L}}^{(t)*}$:

$$
w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \tilde{\mathcal{L}}^{(t)*} = -\frac{1}{2}\sum_{j=1}^T \frac{G_j^2}{H_j + \lambda} + \gamma T
$$

Subtracting the optimal child score from the unsplit parent score over $I = I_L \cup I_R$ (with $G_L + G_R = G$ and $H_L + H_R = H$) produces the universal **GBDT Split Gain**:

$$
\mathcal{G}_{\mathrm{split}} = \frac{1}{2}\left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right] - \gamma
$$

Whenever missing (`NaN`) feature values occur, **sparsity-aware split finding** sorts only the observed entries while evaluating both default routing directions—adding the aggregated missing block $(G_{\mathrm{nan}}, H_{\mathrm{nan}})$ either to $(G_L, H_L)$ or to $(G_R, H_R)$—as well as testing a **pure missingness split** ($x_j \le +\infty$ with `NaN` routed Right) that isolates informative Missing-Not-At-Random (`MNAR`, Chapter 3) indicators even when all non-missing entries share a constant value.

### Worked Numerical Example 5.1 — Second-Order Sparsity-Aware Split Gain

Consider a binary fraud-detection root node holding $n = 5$ transactions initialized at uniform base probability $p_i = 0.50$ ($\hat{y}_i^{(0)} = 0$), with regularization $\lambda = 1.0$ and leaf penalty $\gamma = 0.10$. Under logistic log-loss, every row has curvature $h_i = 0.50(1 - 0.50) = 0.25$ and gradient $g_i = 0.50 - y_i$. Suppose feature $x$ (device age in days) and true fraud labels $y$ take values: Row 1 ($x_1 = 2, y_1 = 1 \Rightarrow g_1 = -0.50$), Row 2 ($x_2 = 5, y_2 = 1 \Rightarrow g_2 = -0.50$), Row 3 ($x_3 = 30, y_3 = 0 \Rightarrow g_3 = +0.50$), Row 4 ($x_4 = 90, y_4 = 0 \Rightarrow g_4 = +0.50$), and Row 5 ($x_5 = \text{NaN}$ from a privacy-stripped burner session, $y_5 = 1 \Rightarrow g_5 = -0.50$).

Summing across all five rows yields parent statistics $G = -0.50$ and $H = 1.25$, giving parent baseline term $\frac{G^2}{H + \lambda} = \frac{0.25}{2.25} = \frac{1}{9} \approx 0.1111$. Testing candidate cutpoint $s = 17.5$ (midpoint between $x_2 = 5$ and $x_3 = 30$) separates observed rows into $\{1, 2\}$ ($G_{\mathrm{obs},L} = -1.00, H_{\mathrm{obs},L} = 0.50$) and $\{3, 4\}$ ($G_{\mathrm{obs},R} = +1.00, H_{\mathrm{obs},R} = 0.50$), leaving missing block $(G_{\mathrm{nan}}, H_{\mathrm{nan}}) = (-0.50, 0.25)$. Evaluating both `NaN` default directions yields:

1. **Route `NaN` Left (`nan_go_left = True`):** $G_L = -1.50, H_L = 0.75$ and $G_R = +1.00, H_R = 0.50$. Substituting into the split-gain equation produces $\mathcal{G}_{\mathrm{left}} = \frac{1}{2}\!\left(\frac{2.25}{1.75} + \frac{1.00}{1.50} - \frac{1}{9}\right) - 0.10 = \frac{1}{2}\!\left(\frac{9}{7} + \frac{2}{3} - \frac{1}{9}\right) - 0.10 = \frac{58}{63} - \frac{1}{10} = \frac{517}{630} \approx \mathbf{0.8206}$.
2. **Route `NaN` Right (`nan_go_left = False`):** $G_L = -1.00, H_L = 0.50$ and $G_R = +0.50, H_R = 0.75$, giving $\mathcal{G}_{\mathrm{right}} = \frac{1}{2}\!\left(\frac{1.00}{1.50} + \frac{0.25}{1.75} - \frac{1}{9}\right) - 0.10 = \frac{22}{63} - \frac{1}{10} = \frac{157}{630} \approx \mathbf{0.2492}$.

Because $\mathcal{G}_{\mathrm{left}} > \mathcal{G}_{\mathrm{right}} > 0$, the splitter commits to $(s = 17.5, \text{nan\_go\_left} = \text{True})$, pairing unverified `NaN` sessions with brand-new devices and assigning closed-form Newton logit updates $w_L^* = -\frac{-1.50}{1.75} = +\frac{6}{7} \approx +0.8571$ (raising fraud probability) and $w_R^* = -\frac{1.00}{1.50} = -\frac{2}{3} \approx -0.6667$ (lowering fraud probability).

## 5.4 XGBoost, LightGBM, CatBoost, and the Tabular Foundation Frontier

Sorting continuous columns at every node costs $O(n d \log n)$, which bottlenecks multi-million-row training. Modern GBDT engines bucket continuous features once upfront into $B_{\mathrm{bins}} = 256$ discrete integer bins so node histograms accumulate $(G, H)$ in $O(n_{\mathrm{node}} d)$ cache-contiguous integer lookups—and compute the larger sibling child for free via **histogram subtraction** ($G_R = G_{\mathrm{parent}} - G_L$)—while diverging sharply across tree topology, subsampling, and categorical handling:

| Architectural Dimension | XGBoost (`tree_method="hist"`) | LightGBM | CatBoost |
| :--- | :--- | :--- | :--- |
| **Tree Growth Policy** | **Depth-wise** level-by-level up to `max_depth` (or `lossguide`) | **Leaf-wise** best-first expanding max-gain leaf up to `num_leaves` | **Oblivious (Symmetric) Trees** (identical feature & cut across entire depth $k$) |
| **Histogram & Sampling** | $h_i$-weighted distributed quantile sketch + 256-bin histograms | Histogram subtraction + **GOSS** (top-$a\%$ $\lvert g_i \rvert$ + $\frac{1-a}{b}$-weighted $b\%$ small-$\lvert g_i \rvert$) + **EFB** | Vectorized symmetric histograms + Minimum Variance Sampling |
| **Categorical Features** | Partition-based optimal splits / one-hot | Exact $O(K_{\mathrm{cat}} \log K_{\mathrm{cat}})$ bin sorting by $G_{\mathrm{cat}} / H_{\mathrm{cat}}$ | **Ordered Target Statistics** (online permutation priors + auto combinations) |
| **Serving & Overfit Profile** | Balanced depth predictability; strong multi-GPU scaling | Fastest training throughput; **overfits small $n$ if `num_leaves` unconstrained** | **Fastest branchless SIMD lookup** ($2^D$ flat array for depth $D \approx 6$); strongest implicit reg. |

**LightGBM** (Ke et al., 2017) accelerates histogram construction through two structural approximations: **Gradient-based One-Side Sampling (`GOSS`)**, which retains all top-$a\%$ instances with large absolute gradients (poorly fitted rows) while randomly sampling $b\%$ of small-gradient rows and scaling their contributions by $\frac{1 - a}{b}$ to preserve unbiased gradient sums; and **Exclusive Feature Bundling (`EFB`)**, which packs mutually exclusive sparse indicator columns into single dense histogram columns via greedy graph coloring. Because leaf-wise expansion greedily deepens high-gain branches, unconstrained `num_leaves` (e.g., `255` on $n = 8{,}000$ rows) grows lopsided depth-25 chains that memorize isolated outliers; production pipelines enforce `num_leaves <= 2**max_depth - 1` (typically `max_depth = 6`, `num_leaves = 31..45`) alongside `min_child_samples >= 30`. **CatBoost** (Prokhorenkova et al., 2018) takes the opposite structural stance: **oblivious decision trees** enforce the exact same feature and threshold across all $2^{k-1}$ nodes at depth $k \in \{1, \dots, D\}$. Evaluating a depth-$D$ oblivious tree reduces at serving time to $D$ independent vectorized comparisons packed into a $D$-bit integer index (`0` to $2^D - 1$) into a flat $2^D$ float array—eliminating data-dependent branch mispredictions and delivering sub-100-microsecond CPU batch latency—while **Ordered Target Statistics** compute smoothed historical class rates $\frac{\sum_{p < i} \mathbb{I}[x_p = x_i] y_p + m \bar{y}}{\sum_{p < i} \mathbb{I}[x_p = x_i] + m}$ strictly over preceding rows in random training permutations to defeat target-encoding leakage.

```mermaid
flowchart LR
    A["Tabular Architecture Selection"] --> B{"Scale, Hardware & Governance Constraints?"}
    B -->|"n <= 50,000, d <= 500 + GPU + Zero-HPO Speed"| TFM["TabPFN-v2 / TabICL: Single-Pass In-Context PFN"]
    B -->|"End-to-End Multimodal Backprop / Neural Fusion"| TABM["TabM: PLE Numeric Embeddings + Rank-1 BatchEnsemble"]
    B -->|"Large n (> 100,000), Fast HPO, High Sparsity"| C["LightGBM: Leaf-Wise + Histograms + GOSS + EFB"]
    B -->|"High-Cardinality Categoricals / Sub-100us CPU SLA"| D["CatBoost: Oblivious Symmetric 2^D Table + Ordered Stats"]
    B -->|"Monotone Constraints / Distributed Multi-GPU"| E["XGBoost (tree_method=hist): Depth-Wise + Quantile Sketch"]
```

Between 2024 and 2026, two neural paradigms finally closed GBDTs' accuracy lead on small-to-medium tables while leaving large-scale and latency-constrained serving firmly in GBDT territory. First, **Prior-Data Fitted Networks (`TabPFN-v2`, `TabICL`)** pretrain a Transformer offline across millions of synthetic datasets generated from random Structural Causal Models (SCMs) and Bayesian neural priors. At deployment, the entire labeled training table $\mathcal{D}_{\mathrm{train}}$ and unlabeled test rows $\mathbf{X}_{\mathrm{test}}$ pass together as context through alternating two-way row-and-column attention layers, approximating the exact Bayesian posterior predictive distribution $p(y_{\mathrm{test}} \mid \mathbf{x}_{\mathrm{test}}, \mathcal{D}_{\mathrm{train}})$ **in a single forward pass with zero gradient updates and zero hyperparameter tuning**. Second, **`TabM`** pairs piecewise-linear and periodic numerical embeddings (`PLE`, curing neural spectral bias on sharp cutoffs) with rank-1 `BatchEnsemble` adapters sharing a dense backbone, enabling competitive tabular representations inside end-to-end differentiable multimodal pipelines (joint tabular + text/image training).

These mechanics yield a crisp **2026 Production Tabular Decision Rule**:
1. **Default to `TabPFN-v2` / `TabICL`** when **$n \le 5 \times 10^4$ and $d \le 500$**, GPU accelerator inference ($10\text{--}200\text{ ms}$ per batch) is acceptable, and zero-HPO statistical efficiency on scarce data outweighs custom loss constraints—or choose **`TabM`** when end-to-end backpropagation into text or vision encoders is required.
2. **Default to `LightGBM`, `CatBoost`, or `XGBoost`** whenever **$n > 10^5$** (scaling cleanly past $10^8$ rows), **sub-millisecond CPU inference** ($0.05\text{--}1.0\text{ ms}$) is mandated, **regulatory monotonicity constraints** (`monotone_constraints`) or exact `TreeSHAP` adverse-action disclosures are legally required, or wide sparse schemas exceed $d > 500$.

Listing 5.1 implements a self-contained NumPy second-order logistic GBDT booster whose split finder evaluates both interior numerical cutpoints (routing `NaN` blocks optimally left or right) and pure observed-versus-`NaN` missingness splits (`threshold = +inf`, `nan_go_left = False`).

### Listing 5.1 — Sparsity-Aware Second-Order Newton GBDT with Pure Missingness Splits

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
    x_col: np.ndarray,
    grad: np.ndarray,
    hess: np.ndarray,
    reg_lambda: float = 1.0,
    gamma: float = 0.0,
    min_hess: float = 1.0,
) -> tuple[float, float, bool, float, float]:
    """Exact 2nd-order split search evaluating interior cutpoints and pure observed-vs-NaN splits."""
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
    # Column 0 is constant 1.0 when observed and NaN when missing (pure MNAR badge)
    X_syn[:, 0] = np.where(rng.random(250) < 0.25, np.nan, 1.0)
    y_syn = (np.isnan(X_syn[:, 0]) | (X_syn[:, 1] > 0.2)).astype(float)
    booster = MiniLogisticGBDT(n_estimators=25, lr=0.25).fit(X_syn, y_syn)
    probs_syn = booster.predict_proba(X_syn)
    assert any(np.isposinf(t.threshold) and not t.nan_go_left for t in booster.trees_)
    assert float(np.mean((probs_syn >= 0.5) == y_syn)) > 0.92
```

> **Production Postmortem — High-Cardinality Target Encoding and Row-OOB Temporal Leakage:** A payment processor replaced a legacy logistic regression fraud filter with a 400-tree `LightGBM` model and a companion Random Forest benchmark after offline validation showed PR-AUC jumping from `0.41` to `0.78`. Within 48 hours of rollout, live precision at the $1\%$ block-rate budget fell to `0.19`—worse than the retired linear baseline—while newly onboarded merchants suffered a $6\times$ surge in false declines. Feature-importance inspection showed `LightGBM` allocating $74\%$ of its root and depth-2 splits to a single precomputed column: an engineer had replaced raw `merchant_id` ($180{,}000$ distinct merchants) with its full-dataset historical chargeback rate $\bar{y}_c$ prior to splitting. For tail merchants with $n_c = 1$ or $2$ transactions, $\bar{y}_c$ memorized row $i$'s own label $y_i$ directly (`0.0` or `1.0`), inducing severe prediction shift that starved behavioral velocity signals and left live cold-start merchants unguarded. Offline benchmarks had missed this memorization completely because model selection relied on Random Forest Out-of-Bag scores and random row-shuffled CV across six months of sequential card traffic, placing future transactions from the same compromised card and merchant inside the training bags of trees scoring earlier events. Rebuilding the pipeline with out-of-time causal target statistics ($m = 20$ M-estimate smoothing computed strictly over matured prior timestamps `label_end_ts < t_event`, paired with CatBoost ordered encoding) and validating on purged walk-forward splits restored honest offline PR-AUC (`0.53`) that held steady at `0.52` in live production.

## Key Engineering Takeaways

1. **Piecewise-Constant Geometry and Non-Extrapolation:** Axis-aligned splits grant trees monotonic-scale invariance, automatic sharp-threshold detection, and resilience against uninformative noise columns, but clamp predictions flat outside historical coordinate bounds—always difference or detrend non-stationary targets before tree induction.
2. **Decorrelation Over Raw Ensemble Size:** Random Forest variance $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ never overfits as $B \to \infty$ yet stalls at $\rho\sigma^2$ unless node-level feature subsampling ($m_{\mathrm{try}}$) breaks dominant-feature correlation; never trust row-level OOB scores on grouped entities or time series, and prefer held-out permutation importance or exact `TreeSHAP` over biased in-sample MDI.
3. **Second-Order Newton Boosting and the 2026 Tabular Split:** Closed-form Newton leaf weights $w_j^* = -G_j / (H_j + \lambda)$ and sparsity-aware histograms power `XGBoost`, `LightGBM` (`GOSS`/`EFB`), and `CatBoost` ($2^D$ oblivious lookup tables + ordered target statistics). Deploy zero-HPO `TabPFN-v2` / `TabICL` on GPU-backed tables with $n \le 5 \times 10^4, d \le 500$, `TabM` when end-to-end multimodal gradients are required, and GBDTs whenever scale ($n > 10^5$), sub-millisecond CPU SLAs, monotonicity constraints, or regulated `TreeSHAP` reason codes govern deployment.

Axis-aligned hyper-rectangles excel when individual coordinates carry standalone semantic meaning, yet many learning problems hinge instead on smooth pairwise similarity, class-conditional generative densities, low-rank latent manifolds, or unlabeled cluster topology. Chapter 6 leaves coordinate-aligned step functions behind to examine metric geometry under high-dimensional distance concentration, Mercer kernel duals, probabilistic mixture models via Expectation-Maximization, spectral projections, and collaborative matrix factorization.

## Exercises

**Exercise 5.1 (Random Forest Correlation Floor and Feature Subsampling):** Suppose an ensemble averages $B = 200$ unpruned regression trees, each having zero bias and pointwise prediction variance $\sigma^2 = 4.0$ at query $\mathbf{x}$ on an i.i.d. target with additive irreducible noise variance $\sigma_\epsilon^2 = 1.0$. (a) Under pure bagging ($m_{\mathrm{try}} = d$), a dominant root predictor induces average pairwise tree correlation $\rho_{\mathrm{bag}} = 0.75$. Compute the $200$-tree ensemble variance, total expected MSE, and the asymptotic $B \to \infty$ MSE floor. (b) Enabling node-level feature subsampling ($m_{\mathrm{try}} = \lfloor d / 3 \rfloor$) lowers pairwise correlation to $\rho_{\mathrm{rf}} = 0.20$ while raising single-tree variance slightly to $\sigma_{\mathrm{rf}}^2 = 4.8$. Compute the subsampled $200$-tree ensemble variance and total MSE, and determine the minimum tree count $B_{\min}$ at which this Random Forest strictly achieves lower expected MSE than an infinite-tree ($B \to \infty$) pure bagging ensemble.

**Exercise 5.2 (Exact Second-Order GBDT Pure Missingness Split and Pruning Threshold):** Consider a GBDT parent node trained under squared-error loss $\ell(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$ from initial margin $\hat{y}^{(0)} = 0$, holding $n_{\mathrm{obs}} = 8$ observed rows with identical feature value $x_i = 10.0$ and target sum $\sum_{i \in \mathrm{obs}} y_i = 4.0$, alongside $n_{\mathrm{nan}} = 4$ missing rows (`x_i = NaN`) with target sum $\sum_{i \in \mathrm{nan}} y_i = 12.0$. Set $L_2$ leaf regularization $\lambda = 2.0$ and leaf complexity penalty $\gamma = 0.50$. (a) Compute $(G_{\mathrm{obs}}, H_{\mathrm{obs}})$ and $(G_{\mathrm{nan}}, H_{\mathrm{nan}})$, explain why interior numerical threshold search finds zero candidate cuts, and derive the exact split gain $\mathcal{G}_{\mathrm{miss}}$ and closed-form Newton leaf weights $(w_L^*, w_R^*)$ of a pure missingness split ($x_i \le +\infty$ routing observed rows Left and `NaN` rows Right). (b) Compute the exact threshold $\gamma_{\max}$ above which cost-complexity split pruning rejects this missingness branch.

**Exercise 5.3 (System Design — TabPFN-v2 vs. Oblivious and Leaf-Wise GBDTs in Credit Underwriting):** A financial institution operates two production credit models: (i) a cold-start B2B equipment-leasing scorecard with $n = 12{,}000$ historical contracts, $d = 140$ heterogeneous accounting ratios, nightly GPU batch inference, and no regulatory monotonicity constraint; and (ii) an inline consumer card authorization model trained on $n = 4.5 \times 10^7$ transactions across $d = 620$ sparse behavioral and high-cardinality merchant features, governed by a strict $p_{99} \le 1.5\text{ ms}$ CPU-only SLA, legally enforced monotonicity on debt-to-income ratio, and per-decline adverse-action reason codes. Specify and justify the model family, categorical encoding pipeline, CPU memory-access mechanics (contrasting depth-$6$ oblivious $2^D$ lookup tables against leaf-wise pointer traversal), and attribution method for each system.
