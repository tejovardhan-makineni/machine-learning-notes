# Chapter 2.4: Evaluation, Calibration, Algorithmic Fairness & Time Series

A machine learning model is only as trustworthy as its offline validation topology, probability calibration, subgroup fairness audit, and temporal backtesting discipline. Countless production incidents stem from shipping an uncalibrated classifier chosen by ROC-AUC on a $0.1\%$ rare-event stream, or evaluating autocorrelated time series with a shuffled K-fold split.

---

## 1. Classification Evaluation Under Class Imbalance & Cost Thresholds

For binary ground truth $Y \in \{0, 1\}$ with base rate (prevalence) $\pi = P(Y = 1)$ and thresholded prediction $\hat{Y}_\tau = \mathbb{I}[\hat{s}(\mathbf{x}) \ge \tau]$ yielding confusion counts $(\mathrm{TP}, \mathrm{FP}, \mathrm{TN}, \mathrm{FN})$:
- **True Positive Rate (Recall / Sensitivity):** $\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}} = P(\hat{Y} = 1 \mid Y = 1)$.
- **False Positive Rate ($1 - \text{Specificity}$):** $\mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP} + \mathrm{TN}} = P(\hat{Y} = 1 \mid Y = 0)$.
- **Precision (Positive Predictive Value):** $\mathrm{PPV} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}} = P(Y = 1 \mid \hat{Y} = 1) = \frac{\pi \cdot \mathrm{TPR}}{\pi \cdot \mathrm{TPR} + (1 - \pi)\cdot \mathrm{FPR}}$.

### Metric Selection Under Severe Imbalance

| Evaluation Metric | Mathematical Meaning | Base-Rate $\pi$ Sensitivity | When to Prioritize vs. Avoid |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | $P\big(\hat{s}(\mathbf{x}^+) > \hat{s}(\mathbf{x}^-)\big)$ | **Invariant** to $\pi$ | Good for balanced ranking; **deceptively optimistic** when $\pi \ll 0.05$. |
| **PR-AUC (Avg Precision)** | $\int_0^1 \mathrm{PPV}(\mathrm{TPR})\,d\mathrm{TPR}$ (floor $= \pi$) | **Directly sensitive** to $\pi$ | **Primary ranking metric** for rare positives (fraud, clicks, oncology). |
| **$F_\beta$ Score** | $(1 + \beta^2)\frac{\mathrm{PPV}\cdot\mathrm{TPR}}{\beta^2\,\mathrm{PPV} + \mathrm{TPR}}$ | Sensitive; requires fixed $\tau$ | Hard binary routing ($\beta=2$ recall-heavy triage; $\beta=0.5$ precision-heavy block); ignores $\mathrm{TN}$. |
| **Matthews Correlation (MCC)** | $\frac{\mathrm{TP}\cdot\mathrm{TN} - \mathrm{FP}\cdot\mathrm{FN}}{\sqrt{(\mathrm{TP}+\mathrm{FP})(\mathrm{TP}+\mathrm{FN})(\mathrm{TN}+\mathrm{FP})(\mathrm{TN}+\mathrm{FN})}}$ | Balanced across all 4 quadrants ($[-1, +1]$) | **Most informative single-threshold confusion score** under class imbalance; $0$ = random guess. |
| **Recall @ Fixed FPR / Top-$K$** | $\mathrm{TPR}$ at $\mathrm{FPR} \le \alpha$ or top-$K$ queue | Operational queue bound | Capacity-constrained human review queues (e.g., top $500$ alerts/day). |

*Concrete Base-Rate Trap:* At $\pi = 0.001$ ($0.1\%$ fraud), a detector with $\mathrm{TPR} = 0.90$ and $\mathrm{FPR} = 0.02$ achieves $\text{ROC-AUC} > 0.96$, yet Bayes' formula above gives Precision $\mathrm{PPV} = \frac{0.0009}{0.0009 + 0.999 \times 0.02} = \mathbf{4.3\%}$—flooding analysts with $22$ false alarms for every real catch!

### Bayes Cost-Optimal Decision Threshold ($\tau^*$)
Never hardcode $\tau = 0.50$! Let $C_{\mathrm{FP}} > 0$ and $C_{\mathrm{FN}} > 0$ denote net incremental losses of false positives and false negatives relative to correct decisions ($C_{\mathrm{TN}} = C_{\mathrm{TP}} = 0$). Given a **calibrated** probability $p(\mathbf{x}) = P(Y = 1 \mid \mathbf{x})$, expected conditional loss is $(1 - p(\mathbf{x}))C_{\mathrm{FP}}$ for predicting $1$ versus $p(\mathbf{x})C_{\mathrm{FN}}$ for predicting $0$. Predicting $\hat{y} = 1$ minimizes expected cost whenever $(1 - p)C_{\mathrm{FP}} \le p\,C_{\mathrm{FN}}$, yielding the exact **Bayes-optimal threshold**:

$$
\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}
$$

When costs vary per transaction $i$ (e.g., chargeback amount $V_i$ vs. fixed review fee $c_{\mathrm{rev}}$), threshold dynamically per request: $\tau_i^* = \frac{c_{\mathrm{rev}}}{c_{\mathrm{rev}} + V_i}$.

---

## 2. Proper Scoring Rules & Probability Calibration

Ranking metrics (ROC-AUC, PR-AUC) remain unchanged under any strictly increasing warp of scores, meaning a $0.95$-AUC ranker can output probabilities off by $10\times$. Expected-utility policies require **Strictly Proper Scoring Rules**—losses uniquely minimized in expectation if and only if forecasted $\hat{p} = P(Y = 1 \mid \mathbf{x})$:
1. **Log-Loss (Cross-Entropy):** $-\frac{1}{n}\sum_{i=1}^n \big(y_i \log \hat{p}_i + (1 - y_i)\log(1 - \hat{p}_i)\big)$, heavily penalizing overconfident errors.
2. **Brier Score:** $\frac{1}{n}\sum_{i=1}^n (y_i - \hat{p}_i)^2$, which decomposes cleanly (Murphy, 1973) into $\text{Reliability (Calibration Error)} - \text{Resolution (Sharpness)} + \text{Uncertainty } \pi(1-\pi)$.

### Reliability Diagrams, ECE, Platt Scaling & Isotonic Regression
Grouping predictions into $B$ probability bins $\{I_b\}_{b=1}^B$ with empirical positive rate $\mathrm{acc}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} y_i$ and mean predicted probability $\mathrm{conf}(I_b) = \frac{1}{|I_b|}\sum_{i \in I_b} \hat{p}_i$, **Expected Calibration Error (ECE)** quantifies departure from the $y = x$ reliability diagonal:

$$
\mathrm{ECE} = \sum_{b=1}^B \frac{|I_b|}{n} \big|\mathrm{acc}(I_b) - \mathrm{conf}(I_b)\big|
$$

| Post-Hoc Calibrator | Parametric Form | Calibration Sample Regime | Strengths & Pitfalls |
| :--- | :--- | :--- | :--- |
| **Platt Scaling** | Sigmoid $\sigma(A z_i + B)$ on raw margins/logits | Small ($n_{\mathrm{cal}} \in [200, 1500]$) | 2 parameters—resists overfitting; fixes S-shaped SVM/boosted margin distortion. |
| **Temperature Scaling** | $\mathrm{softmax}(\mathbf{z}_i / T)$ ($T > 0$ scalar) | Multiclass / Deep nets ($n_{\mathrm{cal}} \ge 200$) | Preserves top-1 argmax accuracy 100% while rescaling logit entropy. |
| **Isotonic Regression** | Non-parametric monotonic PAV step function | Large ($n_{\mathrm{cal}} \ge 2{,}000+$) | Corrects arbitrary monotonic shapes; **overfits step cliffs when $n_{\mathrm{cal}} < 1000$**. |

Always fit calibrators on a **disjoint calibration holdout** (or out-of-fold CV predictions)—fitting isotonic regression on training predictions memorizes training labels and destroys test calibration!

---

## 3. Cross-Validation Topologies & Time-Series Forecasting

```mermaid
flowchart TD
    A["Choose Validation Split Topology"] --> B{"Temporal Ordering or Forecasting?"}
    B -->|"Yes"| C{"Multi-Step Overlapping Label Horizon?"}
    C -->|"Yes (e.g., 14-Day Return / Conversion)"| D["Purged & Embargoed Walk-Forward CV"]
    C -->|"No (Single-Step Point Target)"| E["Expanding or Rolling-Origin Walk-Forward CV"]
    B -->|"No (Cross-Sectional)"| F{"Repeated Entities (User / Patient / Store)?"}
    F -->|"Yes"| G["StratifiedGroupKFold (+ Outer Nested Loop if Small n)"]
    F -->|"No (True i.i.d. Rows)"| H["StratifiedKFold (+ Outer Nested Loop if Small n & Heavy HPO)"]
```

- **Nested Cross-Validation:** Running 200 Optuna hyperparameter trials against a single 5-fold CV split and reporting the winning trial's CV mean leaks model-selection variance (**winner's curse**, inflating small-$n$ AUC by $+2\text{–}5\%$). **Nested CV** uses an *inner* loop exclusively for hyperparameter/feature selection and scores the chosen pipeline once per *outer* fold.
- **Purged & Embargoed Walk-Forward CV:** When observation $t$ predicts an outcome spanning $[t, t + h]$ (e.g., 10-day asset return or 30-day churn), a naive chronological split at time $T$ leaks target realization whenever $t_{\mathrm{train}} \in (T - h, T)$ overlaps $[T, T + h]$! **Purging** removes every training row whose label maturity timestamp exceeds $t_{\mathrm{val,start}}$, and **Embargoing** drops an autocorrelation buffer $\delta$ after validation windows in combinatorial backtests.

| Validation Topology | Split Invariant Enforced | Target Regime | Failure If Violated |
| :--- | :--- | :--- | :--- |
| **`StratifiedKFold`** | Preserves class ratio $\pi$ across $K$ folds | True i.i.d. cross-sectional rows | High fold-to-fold variance on rare classes ($\pi < 1\%$). |
| **`StratifiedGroupKFold`** | Disjoint entity IDs + balanced class ratio | Multi-visit patients, user sessions | Severe entity-memorization overfitting ($+5\text{–}15\%$ fake AUC). |
| **Nested $K_{\mathrm{out}} \times K_{\mathrm{in}}$ CV** | Inner HPO isolated from outer risk score | Small-$n$ datasets ($n < 5{,}000$) + heavy HPO | Optimistic HPO selection bias ("winner's curse"). |
| **Purged Walk-Forward CV** | `label_end_ts[train] <= event_ts[val] - delta` | Overlapping-horizon time series / finance | Multi-period forward target lookahead across split boundary. |

### Classical & Tabular ML Time-Series Forecasting
1. **Stationarity, Differencing & Decomposition:** Weak stationarity requires time-invariant mean $\mathbb{E}[y_t] = \mu$ and lag-only autocovariance $\mathrm{Cov}(y_t, y_{t-k}) = \gamma(k)$ (tested jointly via ADF unit-root + KPSS stationarity tests). Stabilize multiplicative variance via `log1p`/Box-Cox, remove stochastic trends via differencing $\nabla y_t = y_t - y_{t-1}$ and seasonal cycles via $\nabla_s y_t = y_t - y_{t-s}$ or **STL (Seasonal-Trend Loess)** decomposition, and read ACF/PACF structure for ARIMA/ETS baselines.
2. **Zero-Lookahead Lag & Rolling Window Engineering:** When forecasting $y_{t+h}$ ($h \ge 1$) from decision origin $t$ with GBDTs, every lag and rolling aggregate **must shift by at least $h$ steps** (`series.shift(h).rolling(w).mean()`), combined with cyclical Fourier harmonics ($\sin(2\pi t / P), \cos(2\pi t / P)$) and known-future calendar indicators. *Direct* horizon-specific models (or joint multi-output wrappers) prevent recursive 1-step rollout drift.
3. **MASE, sMAPE & Pinball Quantile Loss (Why MAPE Fails):** Standard MAPE ($\frac{100\%}{H}\sum \frac{|y_t - \hat{y}_t|}{|y_t|}$) divides by zero on intermittent SKUs and biases forecasts *downward* (under-forecasting by $50\%$ incurs $50\%$ MAPE; over-forecasting by $200\%$ incurs $200\%$ MAPE). While **sMAPE** bounds values to $[0\%, 200\%]$, it remains asymmetric near zero; standardize point evaluations on scale-free **MASE (Mean Absolute Scaled Error)** and interval forecasts ($\hat{y}_t^{(q)}$ for $q \in \{0.1, 0.5, 0.9\}$) on **Pinball (Quantile) Loss**:

$$
\mathrm{sMAPE} = \frac{200\%}{H}\sum_{t=n+1}^{n+H} \frac{|y_t - \hat{y}_t|}{|y_t| + |\hat{y}_t|}, \qquad \mathrm{MASE} = \frac{\frac{1}{H}\sum_{t=n+1}^{n+H} |y_t - \hat{y}_t|}{\frac{1}{n - s}\sum_{t=s+1}^{n} |y_t - y_{t-s}|}
$$

$$
\ell_q\big(y, \hat{y}^{(q)}\big) = \max\!\Big(q\big(y - \hat{y}^{(q)}\big),\; (q - 1)\big(y - \hat{y}^{(q)}\big)\Big)
$$

Any $\mathrm{MASE} < 1.0$ immediately confirms superiority over the seasonal-naive baseline ($y_{t-s}$) across arbitrary SKU magnitudes.

---

## 4. Algorithmic Fairness & The Chouldechova-Kleinberg Impossibility Theorem

For protected group attribute $A \in \{a, b\}$, true label $Y \in \{0, 1\}$, continuous risk score $S \in [0, 1]$, and binary action $\hat{Y} \in \{0, 1\}$:
1. **Demographic (Statistical) Parity ($\hat{Y} \perp\!\!\!\perp A$):** $P(\hat{Y} = 1 \mid A = a) = P(\hat{Y} = 1 \mid A = b)$ (equal positive selection rates).
2. **Equalized Odds ($\hat{Y} \perp\!\!\!\perp A \mid Y$):** Both $\mathrm{TPR}_a = \mathrm{TPR}_b$ **and** $\mathrm{FPR}_a = \mathrm{FPR}_b$ (*Equal Opportunity* enforces $\mathrm{TPR}_a = \mathrm{TPR}_b$ only).
3. **Predictive Parity / Group Calibration ($Y \perp\!\!\!\perp A \mid \hat{Y}$ or $\mid S$):** $\mathrm{PPV}_a = \mathrm{PPV}_b$ (or $P(Y = 1 \mid S = s, A = g) = s$ across groups).

### The Chouldechova (2017) & Kleinberg-Mullainathan-Raghavan (2017) Impossibility Theorem
Exact confusion-matrix algebra relates group $g$'s False Positive Rate directly to its true base rate $p_g = P(Y = 1 \mid A = g)$, Predictive Value ($\mathrm{PPV}_g$), and True Positive Rate ($\mathrm{TPR}_g$):

$$
\mathrm{FPR}_g = \frac{p_g}{1 - p_g}\,\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g}\,\mathrm{TPR}_g
$$

**Theorem:** Whenever two groups have **unequal real-world base rates** ($p_a \ne p_b$) and the predictor is neither infallible ($\mathrm{FPR}=0, \mathrm{TPR}=1$) nor trivial, **it is mathematically impossible to satisfy Predictive Parity ($\mathrm{PPV}_a = \mathrm{PPV}_b$) and Equalized Odds ($\mathrm{TPR}_a = \mathrm{TPR}_b$ and $\mathrm{FPR}_a = \mathrm{FPR}_b$) simultaneously**: holding $\mathrm{PPV}$ and $\mathrm{TPR}$ equal across groups while $\frac{p_a}{1 - p_a} \ne \frac{p_b}{1 - p_b}$ algebraically forces $\mathrm{FPR}_a \ne \mathrm{FPR}_b$! Likewise, Demographic Parity conflicts with both whenever $p_a \ne p_b$. Removing column $A$ ("fairness through unawareness") never bypasses this identity because correlated features reconstruct $A$. Domain, legal, and ethics stakeholders must explicitly choose which parity constraint aligns with real-world harm.

---

## 5. Reference Implementation: Quantile ECE, Prior-Shift Correction & Purged Walk-Forward CV

```python
from collections.abc import Iterator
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


def fit_pava_isotonic(scores: np.ndarray, y_true: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """O(n log n) Pool-Adjacent-Violators Algorithm (PAVA) returning monotone calibration knots."""
    order = np.argsort(scores, kind="mergesort")
    blocks: list[list[float]] = []
    for xi, yi in zip(scores[order], y_true[order]):
        blocks.append([float(yi), 1.0, float(xi), float(xi)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) >= (blocks[-1][0] / blocks[-1][1]):
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
            blocks[-1][3] = last[3]
    xs, ys = [], []
    for sum_y, count, x_min, x_max in blocks:
        xs.extend([x_min, x_max])
        ys.extend([sum_y / count, sum_y / count])
    return np.array(xs, dtype=np.float64), np.clip(np.array(ys, dtype=np.float64), 0.0, 1.0)


def purged_walk_forward_splits(
    event_ts: np.ndarray,
    label_end_ts: np.ndarray,
    n_splits: int = 5,
    min_train_frac: float = 0.4,
    embargo_delta: float = 0.0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window walk-forward CV purging training rows whose label horizon overlaps validation."""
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

        cand_train = order[:v_start]
        clean = label_end_ts[cand_train] <= (t_val_min - embargo_delta)
        yield cand_train[clean], val_idx


def subgroup_fairness_audit(
    y_true: np.ndarray, y_prob: np.ndarray, group_a: np.ndarray, cost_fp: float, cost_fn: float
) -> dict[str, float]:
    """Evaluate Bayes cost-optimal threshold decisions and report subgroup parity disparities."""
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

    return {
        "tau_star": float(tau_star),
        "demographic_parity_gap": abs(metrics["sel"][0] - metrics["sel"][1]),
        "equal_opportunity_tpr_gap": abs(metrics["tpr"][0] - metrics["tpr"][1]),
        "fpr_gap": abs(metrics["fpr"][0] - metrics["fpr"][1]),
        "predictive_parity_ppv_gap": abs(metrics["ppv"][0] - metrics["ppv"][1]),
    }


if __name__ == "__main__":
    ts = np.arange(100, dtype=float)
    mat_ts = ts + 5.0  # 5-step label maturation window
    for tr_idx, va_idx in purged_walk_forward_splits(ts, mat_ts, n_splits=4, embargo_delta=1.0):
        assert np.max(mat_ts[tr_idx]) <= np.min(ts[va_idx]) - 1.0
    p_corr = correct_downsample_prior_shift(np.array([0.50]), pi_train=0.10, pi_real=0.01)
    audit = subgroup_fairness_audit(
        np.array([1, 0, 1, 0, 1, 0, 0, 0]),
        np.array([0.8, 0.2, 0.7, 0.1, 0.6, 0.4, 0.1, 0.05]),
        np.array([0, 0, 0, 0, 1, 1, 1, 1]),
        cost_fp=1.0,
        cost_fn=3.0,
    )
    assert 0.08 < float(p_corr[0]) < 0.092 and audit["tau_star"] == 0.25
    _, y_iso = fit_pava_isotonic(np.array([0.1, 0.3, 0.6, 0.9]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert np.all(np.diff(y_iso) >= -1e-12)
```

---

## 6. Production Evaluation & Calibration Failure Modes

- **Serving Uncorrected Probabilities After Negative Downsampling (`scale_pos_weight`):** Downsampling negatives $10\times$ (or setting `scale_pos_weight = 10` in XGBoost/LightGBM) shifts training log-odds by $+\ln(10) \approx +2.30$, inflating predicted probabilities up to $10\times$ above live base rates and wrecking $\tau^* = C_{\mathrm{FP}}/(C_{\mathrm{FP}}+C_{\mathrm{FN}})$ routing! Always apply `correct_downsample_prior_shift` (or Platt scaling on an *unsampled* natural-prior calibration fold) before serving.
- **Optimizing Decision Thresholds on the Final Test Split:** Sweeping $\tau$ on the final test set to report "best $F_1$" leaks test noise directly into $\hat{\tau}$. Lock $\hat{\tau}$ on out-of-fold validation predictions and evaluate the final test holdout **once**.
- **Equal-Width ECE Blindness on Rare-Event Tasks:** When $99\%$ of predictions lie in $[0.0, 0.03]$, standard 10-bin equal-width ECE lumps virtually all traffic into bin 1—hiding $3\times$ over-prediction between $p = 0.005$ and $p = 0.02$. Always track **quantile (equal-mass) ECE** and per-segment Predicted-to-Observed ($\mathrm{P/O} = \sum \hat{p}_i / \sum y_i \approx 1.00$) ratios in production monitoring.

---

**Navigation:** Previous: [Chapter 2.3: Kernels, Neighbors, Probabilistic & Unsupervised Learning](./03-kernels-neighbors-probabilistic-and-unsupervised.md) | Part Index: [Part II: Classical Machine Learning](../02-classical-ml/README.md) | Next: [Part III: Deep Learning](../03-deep-learning/README.md)
