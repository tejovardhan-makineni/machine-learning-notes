# Chapter 7: Calibration, Conformal Uncertainty, Time Series, and Algorithmic Fairness

Consider an intensive-care clinical risk team deploying a boosted sepsis classifier that achieves `0.88 ROC-AUC` on held-out hospital encounters. To combat a $1.5\%$ live sepsis prevalence during training, the team set `scale_pos_weight = 10`, shifting the model's internal log-odds upward by $\ln(10) \approx +2.30$ while leaving rank order untouched. Downstream, an automated clinical alerting service applies the Bayes cost-optimal threshold $\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}} = 0.06$ derived in Chapter 3, assuming the model's output represents an honest probability $P(Y = 1 \mid \mathbf{x})$, while an accompanying bed-capacity regressor emits bare point estimates without valid confidence intervals. Within hours of activation, $42\%$ of non-septic ward patients receive predicted probabilities above $0.06$, overwhelming rapid-response nurses with false alarms and masking genuine deteriorating cases. Strong rank discrimination is never sufficient for autonomous decision-making: trustworthy production systems require calibrated probabilities governed by strictly proper scoring rules, distribution-free finite-sample uncertainty sets, leakage-proof temporal validation topologies, and explicit resolution of mathematical fairness trade-offs.

## 7.1 Proper Scoring Rules, Prior Shift, and Tie-Aware Calibration

Rank-order metrics such as `ROC-AUC` and `PR-AUC` (Chapter 3) remain completely invariant under any strictly increasing transformation of raw model scores $\hat{s}(\mathbf{x})$; multiplying every predicted probability by $5$ (clipped below $1$) or passing margins through $\hat{s}^3$ leaves every ROC curve identical while wrecking expected-utility policies, dynamic financial pricing, and multi-stage risk multiplication. Training and auditing honest probabilities requires **Strictly Proper Scoring Rules**—loss functions uniquely minimized in expectation if and only if forecasted probability $\hat{p}$ equals true conditional probability $p = P(Y = 1 \mid \mathbf{x})$. Two proper rules anchor production evaluation: **Log-Loss (Binary Cross-Entropy)** $-\frac{1}{n}\sum_{i=1}^n \big(y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\big)$, which penalizes overconfident errors logarithmically, and the quadratic **Brier Score** $\frac{1}{n}\sum_{i=1}^n (y_i - \hat{p}_i)^2$, which decomposes algebraically (Murphy, 1973) into $\text{Reliability (Calibration Error)} - \text{Resolution (Sharpness)} + \text{Uncertainty } \pi(1 - \pi)$.

Empirical calibration is audited by partitioning held-out predictions into $B$ probability bins $\{I_b\}_{b=1}^B$, comparing bin-level empirical event rate $\mathrm{acc}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} y_i$ against mean predicted probability $\mathrm{conf}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} \hat{p}_i$ on a reliability diagram, and aggregating **Expected Calibration Error (ECE)**:

$$
\mathrm{ECE} = \sum_{b=1}^B \frac{|I_b|}{n} \big|\mathrm{acc}(I_b) - \mathrm{conf}(I_b)\big|
$$

On rare-event streams ($\pi \ll 0.05$) where $99\%$ of predictions fall inside $[0.0, 0.03]$, standard 10-bin *equal-width* ECE places virtually all live traffic inside the lowest bin, hiding a $3\times$ over-prediction discrepancy between $\hat{p} = 0.005$ and $\hat{p} = 0.015$; production telemetry must instead compute **quantile (equal-mass) ECE** alongside per-segment Predicted-to-Observed ratios ($\mathrm{P/O} = \sum \hat{p}_i / \sum y_i \approx 1.00$). Furthermore, whenever negative downsampling or class reweighting alters training prevalence from $\pi_{\mathrm{real}}$ to $\pi_{\mathrm{train}}$, Bayes' theorem shifts log-odds by a constant offset across all feature vectors, requiring exact analytical **prior-shift recalibration** prior to thresholding at $\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}$:

$$
\mathrm{logit}\big(\hat{p}_{\mathrm{real}}(\mathbf{x})\big) = \mathrm{logit}\big(\hat{p}_{\mathrm{train}}(\mathbf{x})\big) + \ln\frac{\pi_{\mathrm{real}}}{1 - \pi_{\mathrm{real}}} - \ln\frac{\pi_{\mathrm{train}}}{1 - \pi_{\mathrm{train}}}
$$

Beyond prior shifts, structural model biases distort score calibration—RBF-SVMs and boosted trees concentrate margins away from extremes (producing sigmoid-shaped reliability curves), Naive Bayes double-counts correlated features toward $0$ and $1$, and deep neural networks grow overconfident as cross-entropy overfits logits. Post-hoc calibrators correct these distortions **strictly on a disjoint calibration holdout** (fitting a calibrator on training predictions memorizes labels and ruins test calibration):

| Post-Hoc Calibrator | Parametric Form | Calibration Sample Regime | Operational Strengths & Failure Modes |
| :--- | :--- | :--- | :--- |
| **Platt Scaling** | $\sigma(A z_i + B)$ on raw logits/margins | Small ($n_{\mathrm{cal}} \in [200, 1500]$) | 2 scalar parameters resist overfitting; corrects S-shaped SVM/GBDT margins. |
| **Temperature Scaling** | $\mathrm{softmax}(\mathbf{z}_i / T)$ ($T > 0$ scalar) | Multiclass / Deep nets ($n_{\mathrm{cal}} \ge 200$) | Preserves top-1 `argmax` accuracy 100% while rescaling predictive entropy. |
| **Isotonic Regression** | Non-parametric monotonic PAVA step map | Large ($n_{\mathrm{cal}} \ge 2{,}000+$) | Repairs arbitrary monotonic warps; **overfits step cliffs when $n_{\mathrm{cal}} < 1000$**. |

Implementing **Isotonic Regression** via the **Pool-Adjacent-Violators Algorithm (PAVA)** requires one critical engineering safeguard for tree ensembles: shallow decision trees and quantized GBDTs emit *discrete tied scores* shared across hundreds of calibration rows. A naive sample-by-sample PAVA loop that sorts `(score_i, y_i)` without first aggregating identical unique scores into weighted blocks $(\sum_{i: s_i = u} w_i y_i,\; \sum_{i: s_i = u} w_i)$ produces calibrated step functions that depend arbitrarily on the accidental ordering of `y = 0` and `y = 1` labels inside a tie! Pre-aggregating unique score levels via `np.unique` and `np.bincount` (`Listing 7.1`) guarantees strict permutation invariance in $O(n_{\mathrm{cal}} \log n_{\mathrm{cal}})$ time.

## 7.2 Distribution-Free Finite-Sample Uncertainty: Conformal Prediction

Post-hoc probability calibration holds only asymptotically and offers zero finite-sample coverage guarantee for continuous regression intervals. Suppose we possess *any* fitted predictor $\hat{f}$ (a GBDT, kernel machine, or deep network) and a disjoint **exchangeable** calibration split $\mathcal{D}_{\mathrm{cal}} = \{(\mathbf{X}_i, Y_i)\}_{i=1}^{n_{\mathrm{cal}}}$ ($n = n_{\mathrm{cal}}$). **Conformal Prediction** (Vovk et al., 2005; Angelopoulos & Bates, 2023) evaluates a scalar **nonconformity score** $s_i = s(\mathbf{X}_i, Y_i)$ measuring how poorly $\hat{f}$ anticipates $Y_i$ on each calibration point, and—for any miscoverage tolerance $\alpha \ge \frac{1}{n_{\mathrm{cal}} + 1}$—extracts the finite-sample order-statistic threshold $\hat{q}_{1-\alpha} = \mathrm{Quantile}\!\left(\frac{\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil}{n_{\mathrm{cal}}};\; \{s_1, \dots, s_{n_{\mathrm{cal}}}\}\right)$, that is, the $k$-th smallest calibration score where $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil \le n_{\mathrm{cal}}$ (setting $\hat{q}_{1-\alpha} = +\infty$ and $\hat{\mathcal{C}}(\mathbf{x}) = \mathcal{Y}$ whenever $\alpha < \frac{1}{n_{\mathrm{cal}} + 1}$, since $k > n_{\mathrm{cal}}$ exceeds the finite sample's resolution). Because $(s_1, \dots, s_n, s_{n+1})$ are exchangeable random variables, the rank of an unseen test score $s_{n+1} = s(\mathbf{X}_{n+1}, Y_{n+1})$ among all $n + 1$ values is discrete uniform on $\{1, \dots, n + 1\}$. Defining prediction set $\hat{\mathcal{C}}(\mathbf{x}) = \{y \in \mathcal{Y} : s(\mathbf{x}, y) \le \hat{q}_{1-\alpha}\}$ immediately guarantees **distribution-free finite-sample marginal coverage** without Gaussian, homoscedastic, or model-correctness assumptions:

$$
1 - \alpha \le \mathbb{P}\!\big(Y_{n+1} \in \hat{\mathcal{C}}(\mathbf{X}_{n+1})\big) \le 1 - \alpha + \frac{1}{n + 1}
$$

where the tight upper bound holds whenever nonconformity scores are continuous (tie-free). Three score formulations power modern systems:

1. **Split Conformal Regression:** Setting $s_i = |y_i - \hat{f}(\mathbf{x}_i)|$ yields symmetric intervals $[\hat{f}(\mathbf{x}) - \hat{q}_{1-\alpha},\; \hat{f}(\mathbf{x}) + \hat{q}_{1-\alpha}]$—valid marginally, yet limited to constant width $2\hat{q}_{1-\alpha}$ across easy and volatile inputs alike.
2. **Conformalized Quantile Regression (`CQR`, Romano et al., 2019):** Fits lower and upper conditional quantile models $(\hat{f}_{\alpha/2}, \hat{f}_{1-\alpha/2})$ using Pinball Loss, computes signed boundary exceedance $s_i = \max\!\big(\hat{f}_{\alpha/2}(\mathbf{x}_i) - y_i,\; y_i - \hat{f}_{1-\alpha/2}(\mathbf{x}_i)\big)$, and emits **heteroscedastic input-adaptive intervals** $[\hat{f}_{\alpha/2}(\mathbf{x}) - \hat{q}_{1-\alpha},\; \hat{f}_{1-\alpha/2}(\mathbf{x}) + \hat{q}_{1-\alpha}]$ that automatically widen ($\hat{q}_{1-\alpha} > 0$) when base quantile models under-cover and tighten ($\hat{q}_{1-\alpha} < 0$) when base intervals are overly conservative.
3. **Adaptive Prediction Sets (`APS`) for Classification:** Sorts predicted class probabilities $\hat{p}_{(1)}(\mathbf{x}) \ge \dots \ge \hat{p}_{(K)}(\mathbf{x})$, defines $s(\mathbf{x}, y)$ as the cumulative probability mass needed to reach true class $y$ (randomized uniformly across the boundary class mass), and outputs variable-size label sets $\hat{\mathcal{C}}(\mathbf{x}) \subseteq \{1, \dots, K\}$ whose cardinality $|\hat{\mathcal{C}}(\mathbf{x})|$ triggers human review on ambiguous inputs. Whenever coverage must hold *within* protected or operational subgroups $G = g$ rather than merely on average, **Mondrian Conformal Prediction** computes group-specific quantiles $\hat{q}_{1-\alpha, g}$ over each stratum $\mathcal{D}_{\mathrm{cal}, g}$.

### Worked Numerical Example 7.1 — CQR Finite-Sample Calibration

Suppose lower and upper quantile GBDTs $(\hat{f}_{0.05}, \hat{f}_{0.95})$ predicting surgical recovery duration (in days) suffer mild under-coverage on a held-out calibration split of $n_{\mathrm{cal}} = 9$ patients at target coverage $1 - \alpha = 0.90$ ($\alpha = 0.10 \ge \frac{1}{10}$). Evaluating $s_i = \max(\hat{f}_{0.05}(\mathbf{x}_i) - y_i,\; y_i - \hat{f}_{0.95}(\mathbf{x}_i))$ and sorting yields the nine calibration scores $\{-1.4, -0.9, -0.5, -0.2, +0.1, +0.4, +0.8, +1.1, +1.6\}$. Five scores exceed zero, revealing that the raw $[\hat{f}_{0.05}, \hat{f}_{0.95}]$ intervals covered only $4/9 \approx 44.4\%$ of calibration patients. Computing the finite-sample conformal rank $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil = \lceil 10 \times 0.90 \rceil = 9$ selects $\hat{q}_{0.90} = s_{(9)} = +1.6\text{ days}$ (whereas naive unadjusted $90\text{th}$-percentile interpolation on $9$ points would yield $+1.2\text{ days}$ and under-cover!). For a new patient $\mathbf{x}_{10}$ with raw quantile predictions $[12.0, 18.5]$, CQR widens the interval symmetrically by $\hat{q}_{0.90}$ to $[12.0 - 1.6,\; 18.5 + 1.6] = \mathbf{[10.4,\; 20.1]\text{ days}}$, restoring exact $\ge 90\%$ finite-sample marginal coverage. Figure 7.1 visualizes post-hoc probability calibration reliability alongside input-adaptive heteroscedastic `CQR` intervals.

![Figure 7.1 — Probability Calibration and Finite-Sample Conformal Prediction](../figures/fig07_calibration_conformal.svg)

## 7.3 Temporal Validation, Survival Analysis, Forecasting, and Bayesian HPO

Offline evaluation collapses whenever cross-validation topology violates the data-generating correlation structure. Running $200$ hyperparameter trials against a single 5-fold split and reporting the winning trial's CV score leaks model-selection variance (**winner's curse**); small-$n$ pipelines ($n < 5{,}000$) require **Nested $K_{\mathrm{out}} \times K_{\mathrm{in}}$ Cross-Validation**, confining hyperparameter search strictly inside the inner loop. Inside that inner loop, $O(m^d)$ grid search gives way to **Tree-structured Parzen Estimators (`TPE`)**—which split completed trials at loss quantile $\gamma$ ($y < y^*$) into kernel densities $\ell(\mathbf{x}) = p(\mathbf{x} \mid y < y^*)$ and $g(\mathbf{x}) = p(\mathbf{x} \mid y \ge y^*)$ and maximize Expected Improvement by maximizing the density ratio $\ell(\mathbf{x}) / g(\mathbf{x})$ in $O(n_{\mathrm{trials}})$ across conditional hyperparameter trees—coupled with **Asynchronous Successive Halving (`ASHA`)** to prune bottom-$(1 - 1/\eta)$ trials at early boosting rounds or epochs.

```mermaid
flowchart TD
    A["Choose Validation Split Topology"] --> B{"Temporal Ordering or Forecasting?"}
    B -->|"Yes"| C{"Multi-Step Overlapping Label Horizon?"}
    C -->|"Yes (e.g., 14-Day Return or Churn)"| D["Purged & Embargoed Walk-Forward CV"]
    C -->|"No (Single-Step Point Target)"| E["Expanding or Rolling-Origin Walk-Forward CV"]
    B -->|"No (Cross-Sectional)"| F{"Repeated Entities (User, Patient, Store)?"}
    F -->|"Yes"| G["StratifiedGroupKFold (+ Nested Inner HPO if Small n)"]
    F -->|"No (True i.i.d. Rows)"| H["StratifiedKFold (+ Nested Inner HPO if Small n)"]
```

On temporal streams where an event at timestamp $t_i$ predicts an outcome maturing over $[t_i, t_i + h]$ (such as 14-day chargebacks or 10-day asset returns), a simple chronological cut at $t_{\mathrm{val,min}}$ still leaks future target realizations from training rows $t_i \in (t_{\mathrm{val,min}} - h,\; t_{\mathrm{val,min}})$ whose label windows overlap the validation period. **Purging** deletes all pre-validation training rows whose label maturity `label_end_ts` exceeds $t_{\mathrm{val,min}} - \Delta_{\mathrm{purge}}$, while **Embargoing** excludes a *post-validation* autocorrelation buffer $(t_{\mathrm{val,max}},\; t_{\mathrm{val,max}} + \delta_{\mathrm{embargo}}]$ whenever combinatorial backtests draw training folds after the validation window (`Listing 7.1`).

When time-to-event outcomes (customer churn, loan default, equipment failure, clinical mortality) are **right-censored**—meaning recently onboarded units remain event-free at observation cutoff $C_i$—converting targets into binary "failed within 90 days" labels either discards recent cohorts or mislabels censored survivors as permanent negatives. **Survival Analysis** retains every record as $(T_i, \delta_i, \mathbf{x}_i)$ with observed follow-up $T_i = \min(T_i^*, C_i)$ and event indicator $\delta_i = \mathbb{I}[T_i^* \le C_i] \in \{0, 1\}$. Modeling instantaneous hazard $\lambda(t \mid \mathbf{x}) = -\frac{d}{dt}\ln S(t \mid \mathbf{x})$ via **Cox Proportional Hazards** $\lambda(t \mid \mathbf{x}) = \lambda_0(t)\exp(\mathbf{w}^\top \mathbf{x})$ (or GBDT margin $f(\mathbf{x})$ in `survival:cox`) cancels the unspecified baseline hazard $\lambda_0(T_i)$ across each risk set $\mathcal{R}(T_i) = \{j : T_j \ge T_i\}$, yielding the semi-parametric **Cox Partial Negative Log-Likelihood**:

$$
\mathcal{L}_{\mathrm{Cox}}(\mathbf{w}) = -\sum_{i:\,\delta_i = 1} \left[ \mathbf{w}^\top \mathbf{x}_i - \ln \sum_{j:\,T_j \ge T_i} \exp(\mathbf{w}^\top \mathbf{x}_j) \right]
$$

Pairing $\hat{\mathbf{w}}$ with Breslow's baseline cumulative hazard estimator $\hat{\Lambda}_0(t)$ recovers complete survival curves $\hat{S}(t \mid \mathbf{x}) = \exp\big(-\hat{\Lambda}_0(t)e^{\mathbf{w}^\top \mathbf{x}}\big)$, scored under censoring via Inverse-Probability-of-Censoring-Weighted (`IPCW`) Concordance Index ($C$-index) and Integrated Brier Score.

For multi-horizon time-series forecasting of $y_{t+h}$ ($h \ge 1$) from origin $t$, stabilize multiplicative variance (`log1p`/Box-Cox), enforce weak stationarity via first/seasonal differencing ($\nabla y_t = y_t - y_{t-1}$, $\nabla_s y_t = y_t - y_{t-s}$) or **STL** decomposition (audited jointly by ADF and KPSS tests), and **shift every rolling or lag feature by at least $h$ steps** (`series.shift(h).rolling(w).mean()`) to eliminate lookahead. Because MAPE divides by zero on intermittent demand and biases point forecasts downward, evaluate point accuracy via scale-free **Mean Absolute Scaled Error (`MASE`)** ($\mathrm{MASE} < 1.0$ beats seasonal-naive $y_{t-s}$) and probabilistic $q$-quantiles via **Pinball Loss**:

$$
\mathrm{MASE} = \frac{\frac{1}{H}\sum_{t=n+1}^{n+H} |y_t - \hat{y}_t|}{\frac{1}{n - s}\sum_{t=s+1}^{n} |y_t - y_{t-s}|}, \qquad \ell_q\big(y, \hat{y}^{(q)}\big) = \max\!\Big(q\big(y - \hat{y}^{(q)}\big),\; (q - 1)\big(y - \hat{y}^{(q)}\big)\Big)
$$

In 2026 architectures, pretrained **Time-Series Foundation Models (`Chronos-2`, `TimesFM`, `Moirai`)** generate zero-shot probabilistic trajectories via patched/tokenized attention without per-series fitting: deploy TSFMs directly on **cold-start or short-history series** governed by endogenous autocorrelation, and deploy **lag-engineered GBDTs** (optionally ingesting zero-shot TSFM quantiles as tabular features) whenever targets respond sharply to **exogenous business levers** (promotions, price elasticity, stockouts) or sub-millisecond million-SKU CPU budgets.

## 7.4 Algorithmic Fairness and the Chouldechova-Kleinberg Impossibility Theorem

Across protected demographic groups $A \in \{a, b\}$, binary outcome $Y \in \{0, 1\}$, risk score $S \in [0, 1]$, and decision $\hat{Y} \in \{0, 1\}$, three canonical parity axioms compete: **Demographic Parity** ($\hat{Y} \perp\!\!\!\perp A$, equal selection rates $P(\hat{Y} = 1 \mid A = g)$), **Equalized Odds** ($\hat{Y} \perp\!\!\!\perp A \mid Y$, equal $\mathrm{TPR}_a = \mathrm{TPR}_b$ *and* equal $\mathrm{FPR}_a = \mathrm{FPR}_b$, with *Equal Opportunity* matching $\mathrm{TPR}$ alone), and **Predictive Parity** (the $\hat{Y} = 1$ clause of sufficiency $Y \perp\!\!\!\perp A \mid \hat{Y}$, equal precision $\mathrm{PPV}_a = \mathrm{PPV}_b$). Exact confusion-matrix algebra links group $g$'s False Positive Rate directly to its true base rate $p_g = P(Y = 1 \mid A = g)$, Predictive Value, and True Positive Rate:

$$
\mathrm{FPR}_g = \frac{p_g}{1 - p_g}\,\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g}\,\mathrm{TPR}_g
$$

**Chouldechova (2017) & Kleinberg-Mullainathan-Raghavan (2017) Impossibility Theorem:** *Whenever two groups exhibit unequal real-world base rates ($0 < p_a \ne p_b < 1$) and the classifier is non-degenerate ($0 < \mathrm{PPV}_g < 1$ and $\mathrm{TPR}_g > 0$), no classifier can simultaneously satisfy Predictive Parity ($\mathrm{PPV}_a = \mathrm{PPV}_b$) and Equalized Odds ($\mathrm{TPR}_a = \mathrm{TPR}_b$ and $\mathrm{FPR}_a = \mathrm{FPR}_b$).* Holding $\mathrm{PPV}_g \in (0, 1)$ and $\mathrm{TPR}_g > 0$ equal across groups while $\frac{p_a}{1 - p_a} \ne \frac{p_b}{1 - p_b}$ algebraically forces $\mathrm{FPR}_a \ne \mathrm{FPR}_b$! Simply dropping column $A$ ("fairness through unawareness") never evades this identity because correlated proxy columns reconstruct $A$; domain, legal, and clinical stakeholders must explicitly select which parity criterion governs downstream harm.

### Listing 7.1 — Quantile ECE, Tie-Aware Weighted PAVA, Conformal CQR, and Purged Walk-Forward CV

```python
from collections.abc import Iterator
import math
import numpy as np


def quantile_ece_and_brier(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    """Compute equal-mass (quantile) Expected Calibration Error and Brier score."""
    brier = float(np.mean((y_true - y_prob) ** 2))
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -1e-9, 1.0 + 1e-9
    bins = np.digitize(y_prob, edges[1:-1], right=True)

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bins == b
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece), brier


def correct_downsample_prior_shift(p_sampled: np.ndarray, pi_train: float, pi_real: float) -> np.ndarray:
    """Exact Bayes log-odds recalibration after negative downsampling or class reweighting."""
    p_clip = np.clip(p_sampled, 1e-12, 1.0 - 1e-12)
    logit_train = np.log(p_clip / (1.0 - p_clip))
    shift = np.log(pi_real / (1.0 - pi_real)) - np.log(pi_train / (1.0 - pi_train))
    return 1.0 / (1.0 + np.exp(-(logit_train + shift)))


def fit_pava_isotonic(
    scores: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Pool-Adjacent-Violators Algorithm (PAVA) pre-aggregating tied unique scores."""
    weights = np.ones_like(scores, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    uniq_scores, inv = np.unique(scores, return_inverse=True)
    sum_wy = np.bincount(inv, weights=weights * y_true).astype(np.float64)
    sum_w = np.bincount(inv, weights=weights).astype(np.float64)

    blocks: list[list[float]] = []
    for xi, wy_i, w_i in zip(uniq_scores, sum_wy, sum_w):
        if w_i <= 0.0:
            continue
        blocks.append([float(wy_i), float(w_i), float(xi), float(xi)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
            blocks[-1][3] = last[3]
    xs, ys = [], []
    for sum_y, weight_b, x_min, x_max in blocks:
        val = sum_y / weight_b
        xs.extend([x_min, x_max])
        ys.extend([val, val])
    return np.array(xs, dtype=np.float64), np.clip(np.array(ys, dtype=np.float64), 0.0, 1.0)


def cqr_conformal_intervals(
    y_cal: np.ndarray, q_lo_cal: np.ndarray, q_hi_cal: np.ndarray, q_lo_test: np.ndarray, q_hi_test: np.ndarray, alpha: float = 0.10
) -> tuple[np.ndarray, np.ndarray, float]:
    """Conformalized Quantile Regression (CQR) guaranteeing >= (1 - alpha) finite-sample marginal coverage."""
    n_cal = len(y_cal)
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    if k > n_cal:
        return np.full_like(q_lo_test, -np.inf), np.full_like(q_hi_test, np.inf), float("inf")
    scores = np.maximum(q_lo_cal - y_cal, y_cal - q_hi_cal)
    rank = max(k - 1, 0)
    q_hat = float(np.partition(scores, rank)[rank])
    return q_lo_test - q_hat, q_hi_test + q_hat, q_hat


def purged_walk_forward_splits(
    event_ts: np.ndarray,
    label_end_ts: np.ndarray,
    n_splits: int = 5,
    min_train_frac: float = 0.4,
    pre_val_purge_gap: float = 0.0,
    embargo_delta: float = 0.0,
    include_post_val_train: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Walk-forward / purged CV separating pre-validation horizon purge from post-validation embargo."""
    order = np.argsort(event_ts)
    n = len(order)
    init_n = int(n * min_train_frac)
    step = (n - init_n) // n_splits
    if step < 1:
        raise ValueError("Not enough rows for requested walk-forward splits.")

    for k in range(n_splits):
        v_start = init_n + k * step
        v_end = n if k == n_splits - 1 else v_start + step
        val_idx = order[v_start:v_end]
        t_val_min = float(event_ts[val_idx[0]])
        t_val_max = float(np.max(label_end_ts[val_idx]))

        pre_cand = order[:v_start]
        pre_clean = pre_cand[label_end_ts[pre_cand] <= (t_val_min - pre_val_purge_gap)]
        if not include_post_val_train:
            yield pre_clean, val_idx
        else:
            post_cand = order[v_end:]
            post_clean = post_cand[event_ts[post_cand] > (t_val_max + embargo_delta)]
            yield np.concatenate([pre_clean, post_clean]), val_idx


def subgroup_fairness_audit(
    y_true: np.ndarray, y_prob: np.ndarray, group_a: np.ndarray, cost_fp: float, cost_fn: float
) -> dict[str, float]:
    """Evaluate Bayes cost-optimal threshold decisions and max-min parity gaps across G >= 1 groups."""
    tau_star = cost_fp / (cost_fp + cost_fn)
    y_hat = (y_prob >= tau_star).astype(int)
    metrics: dict[str, list[float]] = {"sel": [], "tpr": [], "fpr": [], "ppv": []}

    for g in np.unique(group_a):
        m = group_a == g
        yt, yh = y_true[m], y_hat[m]
        pos, neg = yt == 1, yt == 0
        pred_pos = yh == 1
        metrics["sel"].append(float(np.mean(yh)))
        metrics["tpr"].append(float(np.mean(yh[pos])) if np.any(pos) else 0.0)
        metrics["fpr"].append(float(np.mean(yh[neg])) if np.any(neg) else 0.0)
        metrics["ppv"].append(float(np.mean(yt[pred_pos])) if np.any(pred_pos) else 0.0)

    def max_min_gap(vals: list[float]) -> float:
        return float(max(vals) - min(vals)) if len(vals) >= 2 else 0.0

    return {
        "tau_star": float(tau_star),
        "demographic_parity_gap": max_min_gap(metrics["sel"]),
        "equal_opportunity_tpr_gap": max_min_gap(metrics["tpr"]),
        "fpr_gap": max_min_gap(metrics["fpr"]),
        "predictive_parity_ppv_gap": max_min_gap(metrics["ppv"]),
    }


if __name__ == "__main__":
    ts = np.arange(120, dtype=float)
    mat_ts = ts + 5.0
    for tr_idx, va_idx in purged_walk_forward_splits(
        ts, mat_ts, n_splits=4, pre_val_purge_gap=1.0, embargo_delta=2.0, include_post_val_train=True
    ):
        pre_tr = tr_idx[ts[tr_idx] < np.min(ts[va_idx])]
        post_tr = tr_idx[ts[tr_idx] > np.max(ts[va_idx])]
        assert np.max(mat_ts[pre_tr]) <= np.min(ts[va_idx]) - 1.0
        if len(post_tr) > 0:
            assert np.min(ts[post_tr]) > np.max(mat_ts[va_idx]) + 2.0

    p_corr = correct_downsample_prior_shift(np.array([0.50]), pi_train=0.10, pi_real=0.01)
    audit_3g = subgroup_fairness_audit(
        np.array([1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0]),
        np.array([0.8, 0.2, 0.7, 0.1, 0.6, 0.4, 0.1, 0.05, 0.9, 0.85, 0.3, 0.1]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
        cost_fp=1.0,
        cost_fn=3.0,
    )
    assert 0.08 < float(p_corr[0]) < 0.092 and audit_3g["tau_star"] == 0.25

    x_iso_a, y_iso_a = fit_pava_isotonic(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0.0, 0.0, 1.0, 1.0]))
    x_iso_b, y_iso_b = fit_pava_isotonic(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert np.allclose(x_iso_a, x_iso_b) and np.allclose(y_iso_a, y_iso_b)

    rng = np.random.default_rng(5)
    y_c = rng.normal(0.0, 1.0, 500)
    lo, hi, _ = cqr_conformal_intervals(y_c[:250], np.full(250, -0.5), np.full(250, 0.5), np.full(250, -0.5), np.full(250, 0.5), alpha=0.10)
    assert float(np.mean((y_c[250:] >= lo) & (y_c[250:] <= hi))) >= 0.86
    lo_inf, hi_inf, q_inf = cqr_conformal_intervals(y_c[:9], np.zeros(9), np.ones(9), np.zeros(4), np.ones(4), alpha=0.05)
    assert np.all(np.isneginf(lo_inf)) and np.all(np.isposinf(hi_inf)) and math.isinf(q_inf)
```

> **Production Postmortem — Tied Tree Scores and Naive K-Fold Lookahead in Forecasting:** A national grocery chain deployed a 14-day warehouse stockout predictor and replenishment forecaster after 5-fold cross-validation reported `0.93 ROC-AUC` and `MASE = 0.68`. In live replenishment, warehouse stockouts rose $24\%$ while calibrated reorder probabilities shifted by up to $\pm 0.14$ between identical nightly retraining runs on unchanged data. Both anomalies had distinct upstream triggers: during feature generation, overlapping 14-day forward demand targets had been evaluated under shuffled `KFold` while rolling averages ran `sales.rolling(7).mean()` instead of `sales.shift(14).rolling(7).mean()`, leaking two weeks of future demand directly across split boundaries. Downstream in post-hoc calibration, a custom sample-level PAVA loop iterated over discrete 32-leaf GBDT outputs without pre-aggregating tied unique scores; because distributed Spark joins returned tied rows in non-deterministic worker order each night, `np.argsort` permuted `y = 0` and `y = 1` within identical score ties and shifted the merged PAVA step boundaries. Enforcing `shift(14)` lags, migrating validation to `purged_walk_forward_splits` (`pre_val_purge_gap = 1.0`), replacing row-level PAVA with tie-aggregated block PAVA, and wrapping Pinball-loss GBDT quantiles in `CQR` eliminated run-to-run variance and delivered $90.3\%$ live empirical coverage on a $90\%$ target.

## Key Engineering Takeaways

1. **Calibrate Before Thresholding:** Correct any `scale_pos_weight` or negative-downsampling prior shift analytically in log-odds space, fit Platt/Temperature/tie-aggregated PAVA Isotonic calibrators on a strictly disjoint calibration fold, monitor quantile (equal-mass) ECE, and route decisions at $\tau^* = C_{\mathrm{FP}} / (C_{\mathrm{FP}} + C_{\mathrm{FN}})$.
2. **Guarantee Finite-Sample Uncertainty via Conformal Prediction:** Wrap point regressors in Split Conformal, Pinball quantile models in input-adaptive `CQR`, and multiclass classifiers in `APS` using the exact order-statistic quantile $\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ for $\alpha \ge \frac{1}{n_{\mathrm{cal}} + 1}$ (and Mondrian group quantiles when subgroup coverage is required).
3. **Respect Time, Censoring, and Fairness Algebra:** Use `TPE` + `ASHA` inside nested/purged-and-embargoed walk-forward CV, model right-censored lifetimes via Cox partial likelihood rather than truncated binary cutoffs, pair zero-shot `Chronos-2`/`TimesFM` priors with exogenous lag-GBDTs evaluated on `MASE` and Pinball loss, and align stakeholders explicitly around the Chouldechova-Kleinberg fairness impossibility when base rates differ across groups.

Across Part II (Chapters 4–7), every estimator relied on human-specified coordinates, fixed Mercer kernels, or axis-aligned tabular splits. On raw pixels, audio waveforms, 3D molecular geometries, and natural language tokens, fixed feature representations collapse under the curse of dimensionality because task-relevant semantics reside in deep hierarchical compositions of local symmetries. Part III leaves fixed feature engineering behind to build end-to-end differentiable representation learning from the ground up—beginning with reverse-mode automatic differentiation, adaptive matrix preconditioners, and hardware-aware numerical stability.

## Exercises

**Exercise 7.1 (Prior-Shift Log-Odds Recalibration and Clinical Bayes Cost Routing):** An inpatient sepsis classifier is trained on a case-control dataset where non-septic encounters were downsampled so training prevalence equals $\pi_{\mathrm{train}} = 0.20$, whereas live hospital prevalence is $\pi_{\mathrm{real}} = 0.01$. Clinical leadership assigns false-positive alert cost $C_{\mathrm{FP}} = \$150$ and missed-sepsis false-negative cost $C_{\mathrm{FN}} = \$2{,}850$. (a) Compute the exact Bayes cost-optimal probability threshold $\tau^*$. (b) Suppose an incoming patient receives an accurately calibrated *training-distribution* score $\hat{p}_{\mathrm{train}}(\mathbf{x}) = 0.50$. Derive and compute the patient's true live posterior probability $\hat{p}_{\mathrm{real}}(\mathbf{x})$ via Bayes log-odds correction, compare expected clinical costs of alerting versus withholding, and show how serving the uncorrected score reverses the optimal clinical action.

**Exercise 7.2 (Finite-Sample Conformal Coverage Bounds and CQR vs. Split Conformal Widths):** An exchangeable calibration holdout of $n_{\mathrm{cal}} = 19$ observations is used to construct $1 - \alpha = 0.90$ ($\alpha = 0.10$) prediction intervals. (a) Compute the exact conformal order-statistic index $k = \lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil$ and prove from discrete rank uniformity of $(s_1, \dots, s_{19}, s_{20})$ why continuous nonconformity scores satisfy $0.90 \le \mathbb{P}(Y_{20} \in \hat{\mathcal{C}}(\mathbf{X}_{20})) \le 0.95$. (b) On a heteroscedastic regression target, a point GBDT yields $18\text{th}$-ranked absolute residual $\hat{q}_{\mathrm{split}} = 6.2$, whereas conditional quantile GBDTs $(\hat{f}_{0.05}, \hat{f}_{0.95})$ yield $18\text{th}$-ranked signed exceedance $\hat{q}_{\mathrm{cqr}} = -0.3$. Compute and compare the resulting Split Conformal and CQR intervals and widths at a low-volatility query ($\hat{f}(\mathbf{x}_L) = 50.0$, $[\hat{f}_{0.05}, \hat{f}_{0.95}] = [48.2, 51.8]$) and a high-volatility query ($\hat{f}(\mathbf{x}_H) = 50.0$, $[\hat{f}_{0.05}, \hat{f}_{0.95}] = [39.0, 61.0]$).

**Exercise 7.3 (Chouldechova-Kleinberg Fairness Impossibility Proof and Purged-Embargoed CV):** Two protected demographic groups $a$ and $b$ exhibit real-world default base rates $p_a = 0.10$ and $p_b = 0.25$. A credit classifier satisfies Predictive Parity at $\mathrm{PPV}_a = \mathrm{PPV}_b = 0.60$ and Equal Opportunity at $\mathrm{TPR}_a = \mathrm{TPR}_b = 0.72$. (a) Using the confusion-matrix identity $\mathrm{FPR}_g = \frac{p_g}{1 - p_g}\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g}\mathrm{TPR}_g$, compute $\mathrm{FPR}_a$, $\mathrm{FPR}_b$, and the exact False Positive Rate gap $\mathrm{FPR}_b - \mathrm{FPR}_a$, proving algebraically why Equalized Odds cannot hold simultaneously. (b) Each loan's default label matures over a $h = 30$-day horizon (`label_end_ts` $= t_i + 30$) and input velocity features carry $7$-day serial autocorrelation. State the exact purge and embargo inequalities governing which pre-validation and post-validation training timestamps $t_i$ are admissible relative to a validation fold spanning event timestamps $[t_{\mathrm{val,min}}, t_{\mathrm{val,end}}]$ under Combinatorial Purged Cross-Validation.
