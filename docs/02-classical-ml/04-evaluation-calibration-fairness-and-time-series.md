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
1. **Log-Loss (Cross-Entropy):** $-\frac{1}{n}\sum_{i=1}^n \big(y_i \ln \hat{p}_i + (1 - y_i)\ln(1 - \hat{p}_i)\big)$, heavily penalizing overconfident errors.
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

### Distribution-Free Uncertainty Quantification: Conformal Prediction

Post-hoc probability calibration holds only asymptotically and makes no finite-sample interval guarantee on continuous targets. Given *any* fitted black-box predictor $\hat{f}$ and an **exchangeable** calibration split $\mathcal{D}_{\mathrm{cal}} = \{(\mathbf{X}_i, Y_i)\}_{i=1}^{n_{\mathrm{cal}}}$ ($n = n_{\mathrm{cal}}$), **Conformal Prediction** computes scalar nonconformity scores $s_i = s(\mathbf{X}_i, Y_i)$ and—for $\alpha \ge \frac{1}{n_{\mathrm{cal}} + 1}$—extracts the finite-sample order-statistic threshold $\hat{q}_{1-\alpha} = \mathrm{Quantile}\!\left(\frac{\lceil (n_{\mathrm{cal}} + 1)(1 - \alpha) \rceil}{n_{\mathrm{cal}}};\; \{s_1, \dots, s_{n_{\mathrm{cal}}}\}\right)$ (setting $\hat{q}_{1-\alpha} = +\infty$ and $\hat{\mathcal{C}}(\mathbf{x}) = \mathcal{Y}$ whenever $\alpha < \frac{1}{n_{\mathrm{cal}} + 1}$, since $\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil > n_{\mathrm{cal}}$). Defining the prediction set $\hat{\mathcal{C}}(\mathbf{x}) = \{y \in \mathcal{Y} : s(\mathbf{x}, y) \le \hat{q}_{1-\alpha}\}$ guarantees exact **distribution-free finite-sample marginal coverage** without Gaussian or homoscedastic assumptions:

$$
\mathbb{P}\!\big(Y_{n+1} \in \hat{\mathcal{C}}(\mathbf{X}_{n+1})\big) \ge 1 - \alpha \qquad \left(\text{and } \le 1 - \alpha + \frac{1}{n + 1} \text{ for continuous scores}\right)
$$

1. **Split Conformal Regression:** Uses absolute residual $s_i = |y_i - \hat{f}(\mathbf{x}_i)|$, producing constant-width intervals $[\hat{f}(\mathbf{x}) - \hat{q}_{1-\alpha},\; \hat{f}(\mathbf{x}) + \hat{q}_{1-\alpha}]$.
2. **Conformalized Quantile Regression (CQR, Romano et al., 2019):** Fits lower and upper pinball-loss quantile models $(\hat{f}_{\alpha/2}, \hat{f}_{1-\alpha/2})$, scores signed boundary exceedance $s_i = \max\!\big(\hat{f}_{\alpha/2}(\mathbf{x}_i) - y_i,\; y_i - \hat{f}_{1-\alpha/2}(\mathbf{x}_i)\big)$, and outputs **heteroscedastic input-adaptive intervals** $[\hat{f}_{\alpha/2}(\mathbf{x}) - \hat{q}_{1-\alpha},\; \hat{f}_{1-\alpha/2}(\mathbf{x}) + \hat{q}_{1-\alpha}]$—correcting quantile under- or over-coverage automatically.
3. **Adaptive Prediction Sets (APS) for Classification:** Ranks softmax probabilities $\hat{p}_{(1)}(\mathbf{x}) \ge \dots \ge \hat{p}_{(K)}(\mathbf{x})$, defines $s(\mathbf{x}, y)$ as the cumulative probability mass required to include true label $y$ (with uniform boundary tie-breaking), and returns variable-cardinality label sets $\hat{\mathcal{C}}(\mathbf{x}) \subseteq \{1, \dots, K\}$ whose size $| \hat{\mathcal{C}}(\mathbf{x}) |$ directly signals epistemic/aleatoric ambiguity for human-in-the-loop escalation. *(Note: standard conformal coverage is marginal over $\mathbf{X}_{n+1}$; enforce subgroup-conditional coverage via **Mondrian conformal** group quantiles $\hat{q}_{1-\alpha, g}$.)*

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

- **Nested Cross-Validation & Bayesian Hyperparameter Optimization (`TPE` + `ASHA`):** Running 200 HPO trials against a single 5-fold CV split and reporting the winning trial's CV mean leaks model-selection variance (**winner's curse**, inflating small-$n$ AUC by $+2\text{–}5\%$). **Nested CV** isolates HPO strictly inside an *inner* CV loop and scores the selected pipeline once per *outer* fold. Inside that inner loop, replace $O(m^d)$ grid search with **Tree-structured Parzen Estimators (`TPE`, Optuna default)**—which partition completed trials at loss quantile $\gamma$ ($y < y^*$) into kernel densities $\ell(\mathbf{x}) = p(\mathbf{x} \mid y < y^*)$ and $g(\mathbf{x}) = p(\mathbf{x} \mid y \ge y^*)$ and maximize Expected Improvement by maximizing the **density ratio $\ell(\mathbf{x}) / g(\mathbf{x})$** in $O(n_{\mathrm{trials}})$ time across mixed continuous/categorical/conditional spaces—paired with **Asynchronous Successive Halving (`ASHA`)** multi-fidelity pruning to terminate bottom-$(1 - 1/\eta)$ trials at early boosting rounds or epochs.
- **Purged & Embargoed Walk-Forward CV:** When observation $t$ predicts an outcome spanning $[t, t + h]$ (e.g., 10-day asset return or 30-day churn), a naive chronological split at time $T$ leaks target realization whenever $t_{\mathrm{train}} \in (T - h, T)$ overlaps $[T, T + h]$! **Purging** removes pre-validation training rows whose label maturity timestamp `label_end_ts` exceeds $t_{\mathrm{val,start}} - \Delta_{\mathrm{purge}}$, whereas **Embargoing** drops a *post-validation* autocorrelation buffer $(t_{\mathrm{val,end}},\; t_{\mathrm{val,end}} + \delta_{\mathrm{embargo}}]$ whenever post-validation rows are eligible for training (e.g., Combinatorial Purged K-Fold backtests).

| Validation Topology | Split Invariant Enforced | Target Regime | Failure If Violated |
| :--- | :--- | :--- | :--- |
| **`StratifiedKFold`** | Preserves class ratio $\pi$ across $K$ folds | True i.i.d. cross-sectional rows | High fold-to-fold variance on rare classes ($\pi < 1\%$). |
| **`StratifiedGroupKFold`** | Disjoint entity IDs + balanced class ratio | Multi-visit patients, user sessions | Severe entity-memorization overfitting ($+5\text{–}15\%$ fake AUC). |
| **Nested $K_{\mathrm{out}} \times K_{\mathrm{in}}$ CV** | Inner `TPE`/`ASHA` HPO isolated from outer risk | Small-$n$ datasets ($n < 5{,}000$) + heavy HPO | Optimistic HPO selection bias ("winner's curse"). |
| **Purged & Embargoed CV** | `label_end_ts <= t_val_min - gap` (+ post-val embargo $\delta$) | Overlapping-horizon time series / finance | Multi-period forward target lookahead across split boundary. |

### Right-Censored Survival Analysis (Cox Partial Likelihood & GBDT Survival)
Converting time-to-event targets (subscriber churn, loan default, hardware failure, clinical mortality) into binary "event within 90 days" labels forces an ugly dilemma: dropping recently onboarded users wastes recent cohorts, while labeling censored users $y = 0$ biases hazard estimates downward. **Survival Analysis** retains every unit as $(T_i, \delta_i, \mathbf{x}_i)$, where $T_i = \min(T_i^*, C_i)$ is observed follow-up time and $\delta_i = \mathbb{I}[T_i^* \le C_i] \in \{0, 1\}$ marks uncensored events vs. right-censoring. Modeling instantaneous hazard $\lambda(t \mid \mathbf{x}) = -\frac{d}{dt}\ln S(t \mid \mathbf{x})$ via **Cox's Proportional Hazards** factors an unspecified baseline hazard $\lambda_0(t)$ from log-risk $\mathbf{w}^\top \mathbf{x}$ (or non-linear GBDT margin $f(\mathbf{x})$ in `XGBoost` `survival:cox`):

$$
\lambda(t \mid \mathbf{x}) = \lambda_0(t)\exp(\mathbf{w}^\top \mathbf{x}), \qquad \mathcal{L}_{\mathrm{Cox}}(\mathbf{w}) = -\sum_{i:\,\delta_i = 1} \left[ \mathbf{w}^\top \mathbf{x}_i - \ln \sum_{j:\,T_j \ge T_i} \exp(\mathbf{w}^\top \mathbf{x}_j) \right]
$$

Because $\lambda_0(T_i)$ cancels inside each at-risk set $\mathcal{R}(T_i) = \{j : T_j \ge T_i\}$, minimizing $\mathcal{L}_{\mathrm{Cox}}$ estimates $\mathbf{w}$ semi-parametrically, paired with Breslow's baseline cumulative hazard $\hat{\Lambda}_0(t)$ to recover full survival curves $\hat{S}(t \mid \mathbf{x}) = \exp\big(-\hat{\Lambda}_0(t)e^{\mathbf{w}^\top\mathbf{x}}\big)$ evaluated via IPCW **Concordance Index ($C$-index)** and **Integrated Brier Score**.

### Classical Forecasting, Lag-Engineered GBDTs & Time-Series Foundation Models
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
4. **Time-Series Foundation Models (`Chronos-2`, `TimesFM`, `Moirai`) vs. Lag-Engineered GBDTs:** Pretrained **Time-Series Foundation Models (TSFMs)**—such as **`Chronos-2`** (tokenized/patched probabilistic forecasting with covariate injection), **`TimesFM`** (patched causal decoder), and **`Moirai`** (any-variate masked encoder)—produce **zero-shot probabilistic quantile forecasts** without per-series training. **Decision rule:** deploy TSFMs as zero-shot forecasters on **cold-start / short-history series** and multi-domain telemetry where endogenous autocorrelation dominates; deploy **lag-engineered GBDTs** (optionally ingesting TSFM zero-shot quantiles as input features!) whenever targets respond strongly to **exogenous business levers** (promotions, price changes, stockouts, cross-SKU cannibalization) or require sub-millisecond CPU batch scoring across millions of series.

---

## 4. Algorithmic Fairness & The Chouldechova-Kleinberg Impossibility Theorem

For protected group attribute $A \in \{a, b\}$, true label $Y \in \{0, 1\}$, continuous risk score $S \in [0, 1]$, and binary action $\hat{Y} \in \{0, 1\}$:
1. **Demographic (Statistical) Parity ($\hat{Y} \perp\!\!\!\perp A$):** $P(\hat{Y} = 1 \mid A = a) = P(\hat{Y} = 1 \mid A = b)$ (equal positive selection rates).
2. **Equalized Odds ($\hat{Y} \perp\!\!\!\perp A \mid Y$):** Both $\mathrm{TPR}_a = \mathrm{TPR}_b$ **and** $\mathrm{FPR}_a = \mathrm{FPR}_b$ (*Equal Opportunity* enforces $\mathrm{TPR}_a = \mathrm{TPR}_b$ only).
3. **Predictive Parity / Sufficiency ($Y \perp\!\!\!\perp A \mid \hat{Y}$ or $\mid S$):** Equal precision $\mathrm{PPV}_a = \mathrm{PPV}_b$ (the $\hat{Y} = 1$ clause of sufficiency $Y \perp\!\!\!\perp A \mid \hat{Y}$, or score calibration $P(Y = 1 \mid S = s, A = g) = s$ across groups).

### The Chouldechova (2017) & Kleinberg-Mullainathan-Raghavan (2017) Impossibility Theorem
Exact confusion-matrix algebra relates group $g$'s False Positive Rate directly to its true base rate $p_g = P(Y = 1 \mid A = g)$, Predictive Value ($\mathrm{PPV}_g$), and True Positive Rate ($\mathrm{TPR}_g$):

$$
\mathrm{FPR}_g = \frac{p_g}{1 - p_g}\,\frac{1 - \mathrm{PPV}_g}{\mathrm{PPV}_g}\,\mathrm{TPR}_g
$$

**Theorem:** Whenever two groups have **unequal real-world base rates** ($0 < p_a \ne p_b < 1$) and the classifier satisfies **$0 < \mathrm{PPV}_g < 1$ and $\mathrm{TPR}_g > 0$** (i.e., strictly positive $\mathrm{FPR}_g > 0$ and $\mathrm{TPR}_g > 0$, neither infallible nor trivial all-negative), **it is mathematically impossible to satisfy Predictive Parity ($\mathrm{PPV}_a = \mathrm{PPV}_b$) and Equalized Odds ($\mathrm{TPR}_a = \mathrm{TPR}_b$ and $\mathrm{FPR}_a = \mathrm{FPR}_b$) simultaneously**: holding $\mathrm{PPV} \in (0, 1)$ and $\mathrm{TPR} > 0$ equal across groups while $\frac{p_a}{1 - p_a} \ne \frac{p_b}{1 - p_b}$ algebraically forces $\mathrm{FPR}_a \ne \mathrm{FPR}_b$! Likewise, Demographic Parity conflicts with both whenever $p_a \ne p_b$. Removing column $A$ ("fairness through unawareness") never bypasses this identity because correlated features reconstruct $A$. Domain, legal, and ethics stakeholders must explicitly choose which parity constraint aligns with real-world harm.

---

## 5. Reference Implementation: Quantile ECE, Conformal CQR, PAVA & Purged Walk-Forward CV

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
    """Walk-forward / purged K-fold CV separating pre-validation purge gap from post-validation embargo.

    - pre_val_purge_gap: extra safety buffer before t_val_min on top of horizon purging (label_end_ts <= t_val_min - gap).
    - embargo_delta: post-validation autocorrelation buffer (t_val_max, t_val_max + embargo_delta] excluded after val.
    """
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
    """Evaluate Bayes cost-optimal threshold decisions and max-min parity gaps across arbitrary G >= 1 groups."""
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
    audit_1g = subgroup_fairness_audit(np.array([1, 0]), np.array([0.8, 0.1]), np.array([0, 0]), 1.0, 3.0)
    assert 0.08 < float(p_corr[0]) < 0.092 and audit_3g["tau_star"] == 0.25 and audit_1g["fpr_gap"] == 0.0

    # Verify tied-score order invariance in weighted PAVA + CQR finite-sample coverage
    x_iso_a, y_iso_a = fit_pava_isotonic(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0.0, 0.0, 1.0, 1.0]))
    x_iso_b, y_iso_b = fit_pava_isotonic(np.array([0.1, 0.5, 0.5, 0.9]), np.array([0.0, 1.0, 0.0, 1.0]))
    assert np.allclose(x_iso_a, x_iso_b) and np.allclose(y_iso_a, y_iso_b) and np.all(np.diff(y_iso_a) >= -1e-12)

    rng = np.random.default_rng(5)
    y_c = rng.normal(0.0, 1.0, 500)
    lo, hi, _ = cqr_conformal_intervals(y_c[:250], np.full(250, -0.5), np.full(250, 0.5), np.full(250, -0.5), np.full(250, 0.5), alpha=0.10)
    assert float(np.mean((y_c[250:] >= lo) & (y_c[250:] <= hi))) >= 0.86
    lo_inf, hi_inf, q_inf = cqr_conformal_intervals(y_c[:9], np.zeros(9), np.ones(9), np.zeros(4), np.ones(4), alpha=0.05)
    assert np.all(np.isneginf(lo_inf)) and np.all(np.isposinf(hi_inf)) and math.isinf(q_inf)
```

---

## 6. Production Evaluation & Calibration Failure Modes

- **Serving Uncorrected Probabilities After Negative Downsampling (`scale_pos_weight`):** Downsampling negatives $10\times$ (or setting `scale_pos_weight = 10` in XGBoost/LightGBM) shifts training log-odds by $+\ln(10) \approx +2.30$, inflating predicted probabilities up to $10\times$ above live base rates and wrecking $\tau^* = C_{\mathrm{FP}}/(C_{\mathrm{FP}}+C_{\mathrm{FN}})$ routing! Always apply `correct_downsample_prior_shift` (or Platt scaling on an *unsampled* natural-prior calibration fold) before serving.
- **Optimizing Decision Thresholds on the Final Test Split:** Sweeping $\tau$ on the final test set to report "best $F_1$" leaks test noise directly into $\hat{\tau}$. Lock $\hat{\tau}$ on out-of-fold validation predictions and evaluate the final test holdout **once**.
- **Equal-Width ECE Blindness on Rare-Event Tasks:** When $99\%$ of predictions lie in $[0.0, 0.03]$, standard 10-bin equal-width ECE lumps virtually all traffic into bin 1—hiding $3\times$ over-prediction between $p = 0.005$ and $p = 0.02$. Always track **quantile (equal-mass) ECE** and per-segment Predicted-to-Observed ($\mathrm{P/O} = \sum \hat{p}_i / \sum y_i \approx 1.00$) ratios in production monitoring.

---

**Navigation:** Previous: [Chapter 2.3: Kernels, Neighbors, Probabilistic & Unsupervised Learning](./03-kernels-neighbors-probabilistic-and-unsupervised.md) | Part Index: [Part II: Classical Machine Learning](../02-classical-ml/README.md) | Next: [Part III: Deep Learning](../03-deep-learning/README.md)
