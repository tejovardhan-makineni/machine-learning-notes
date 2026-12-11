# Chapter 1.3: Data-Centric ML, Exploratory Analysis & Problem Framing

Across industrial and scientific machine learning deployments, iterating on dataset quality, split topology, missingness semantics, and objective framing routinely yields an order of magnitude greater lift than swapping model architectures on a flawed dataset. Before writing a single training loop, a practitioner must establish an explicit contract linking the real-world decision problem to a leakage-free empirical dataset.

---

## 1. Translating Product & Scientific Goals into ML Objectives

Stakeholders rarely request "a classifier minimizing binary cross-entropy." They request reduced net fraud loss, higher 90-day subscriber retention, earlier sepsis intervention without ICU alarm fatigue, or lower p95 retrieval latency. Bridging this gap requires a four-layer translation hierarchy:

| Framing Layer | Owner & Artifact | Concrete Fraud-Detection Example | Concrete Clinical Triage Example |
| :--- | :--- | :--- | :--- |
| **1. North-Star Goal** | Product / Domain Lead | Maximize net gross merchandise value minus chargebacks and manual review costs. | Maximize 30-day sepsis survival while capping false ICU pages at $\le 2$ per shift. |
| **2. Decision Policy** | ML Systems Architect | Auto-approve if $\hat{p} < \tau_1$, route to human queue if $\tau_1 \le \hat{p} < \tau_2$, auto-block if $\hat{p} \ge \tau_2$, with $\tau_i(v)$ scaled by transaction dollar amount $v$. | Trigger clinical alert only when calibrated risk $\hat{p}_t \ge \tau_{\text{cap}}$ and sustains for two consecutive vitals windows. |
| **3. Offline Evaluation Metric** | ML Engineer | Expected Net Dollar Utility $\sum_i u(y_i, \pi(\mathbf{x}_i, v_i))$ + Recall at fixed $0.5\%$ FPR + Expected Calibration Error (ECE). | Sensitivity (Recall) at fixed $98\%$ Specificity + PR-AUC across hospital sites (`GroupKFold`). |
| **4. Differentiable Proxy Loss** | Training Pipeline | Sample-weighted Binary Cross-Entropy $w_i \ell_{\mathrm{BCE}}(y_i, \hat{p}_i)$ followed by post-hoc isotonic calibration. | Focal or class-weighted cross-entropy + isotonic/Platt probability calibration on held-out fold. |

### Core Classification Metrics & Split Topologies

Problem framing and leakage audits immediately rely on three evaluation primitives developed in full in [Chapter 2.4](../02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md):

1. **`PR-AUC` vs. `ROC-AUC` Under Rare Base Rates ($\pi = P(Y = 1) \ll 1$):** Let $\mathrm{TPR} = P(\hat{Y} = 1 \mid Y = 1)$ (Recall), $\mathrm{FPR} = P(\hat{Y} = 1 \mid Y = 0)$, and $\mathrm{PPV} = P(Y = 1 \mid \hat{Y} = 1) = \frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR} + (1 - \pi)\mathrm{FPR}}$ (Precision). `ROC-AUC` plots $\mathrm{TPR}$ vs. $\mathrm{FPR}$ and is **invariant to prevalence $\pi$**—making a $2\%$ FPR look stellar ($>0.96$ ROC-AUC) even when at $\pi = 0.1\%$ fraud those false alarms swamp true catches $20:1$ ($\mathrm{PPV} < 5\%$). **`PR-AUC`** (Average Precision, random baseline $= \pi$) integrates $\mathrm{PPV}$ over $\mathrm{TPR}$ and is the mandatory ranking metric for rare-event detection.
2. **Bayes Cost-Optimal Threshold ($\tau^*$):** Given incremental false-positive and false-negative losses $C_{\mathrm{FP}}, C_{\mathrm{FN}} > 0$ and a **calibrated** probability $\hat{p}(\mathbf{x}) \approx P(Y = 1 \mid \mathbf{x})$, expected cost is minimized by acting ($\hat{Y} = 1$) whenever $(1 - \hat{p}(\mathbf{x}))C_{\mathrm{FP}} \le \hat{p}(\mathbf{x})C_{\mathrm{FN}}$, yielding:

$$
\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}
$$

3. **Canonical Validation Split Topologies:**
   - **`StratifiedKFold`**: Preserves class prevalence $\pi$ across $K$ folds; valid *only* for exchangeable i.i.d. observations.
   - **`GroupKFold` / `StratifiedGroupKFold`**: Constrains every root entity (`patient_id`, `user_id`, `merchant_id`) to appear in *at most one* fold, blocking entity memorization.
   - **`Purged Walk-Forward`**: Enforces chronological ordering ($t_{\mathrm{train}} < t_{\mathrm{val}}$) while purging training rows whose forward label window $[t_i, t_i + H]$ overlaps validation start $t_{\mathrm{val,start}}$ (see [Chapter 2.4](../02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md) for calibration, conformal prediction, and horizon-purged forecasting).

### North-Star vs. Proxy Loss Failure Modes

1. **Metric-Loss Misalignment (Goodhart's Law)**: Optimizing click-through rate (CTR) cross-entropy boosts clickbait headlines that increase immediate clicks while tanking 30-day session retention. Fix by training multi-task heads predicting both immediate engagement and downstream satisfaction/dwell time, combining calibrated probabilities in the serving scorer.
2. **Action-Conditioned Censorship (Selective Labels)**: In credit underwriting or fraud blocking, you only observe repayment or chargeback labels $Y$ for transactions your *historical policy approved* ($a_i = 1$). Training naively on approved applications induces severe survivorship bias (**reject inference** problem). Mitigate via randomized exploration budgets ($\epsilon$-greedy traffic allocation, e.g., $1\%\text{--}2\%$ capped-value approvals) and clipped inverse propensity weighting evaluated strictly over observed outcomes $\{i : a_i = 1\}$:

$$
\mathcal{L}_{\mathrm{IPW}} = \frac{1}{n}\sum_{i:\,a_i = 1} \frac{\ell(y_i, \hat{y}_i)}{\max\!\big(\hat{\pi}_0(A = 1 \mid \mathbf{x}_i),\; \epsilon\big)}
$$

   Summing exclusively over $a_i = 1$ prevents `0 * NaN = NaN` from unobserved $y_i$, while propensity floor $\epsilon \in [0.01, 0.05]$ caps inverse-weight variance blowup.
3. **Calibration vs. Ranking Blindness**: ROC-AUC depends solely on rank order. Whenever predictions feed an expected-value formula $\mathbb{E}[\text{Loss}] = \hat{p}(\mathbf{x}) \cdot \text{DollarAmount}(\mathbf{x})$ or cascade into downstream agents, miscalibrated probabilities make analytically optimal thresholds $\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}$ actively destructive.

### Hierarchical Baselines Discipline

Never begin a project with a complex deep network or 50-model ensemble. Enforce a strict four-tier baseline ladder where each tier must beat its predecessor on identical out-of-time/out-of-group validation splits:

1. **Tier 0 — Deterministic Heuristic / Zero-Rule**: Predict historical entity mean, last-observed value ($y_{t-1}$ for time series), or a 3-rule domain SQL threshold. *Purpose*: verifies end-to-end data ingestion, label alignment, and metric calculation at near-zero engineering cost.
2. **Tier 1 — Interpretable Regularized Linear Model**: Standardized features + missingness indicators fed to `Ridge` or $L_2$ `LogisticRegression`. *Purpose*: establishes linear signal floor, exposes coefficient sign inversions, and immediately flags target leakage (if Tier-1 ROC-AUC hits $0.995$ on noisy behavioral data, your pipeline is leaking).
3. **Tier 2 — Workhorse Non-Linear Baseline**: Tuned GBDT (`LightGBM` / `CatBoost`) for tabular problems, or frozen pretrained backbone embeddings + linear probe for text/vision. *Purpose*: captures feature interactions without bespoke architectural risk; in $>80\%$ of tabular deployments, Tier 2 becomes the production ship candidate.
4. **Tier 3 — Bespoke Deep / Multi-Stage / Agentic Architecture**: Justified *only* when $\Delta\text{NorthStar}$ exceeds the operational tax of GPU serving latency, tail-case fragility, and retraining complexity.

---

## 2. Complete Taxonomy of Data Leakage

**Data leakage** occurs whenever information unavailable at true inference time $t_{\mathrm{pred}}$ enters either feature construction or parameter estimation, violating causal conditional independence between training artifacts and held-out evaluation targets.

```mermaid
flowchart TD
    RAW["Raw Operational Event Logs & Tables"] -->|"Audit 1: Causal Timestamp Filter (t_feat <= t_pred)"| SNAP["Point-in-Time Feature Snapshot"]
    SNAP -->|"Audit 2: Split by Time & Entity Group ID"| SPLIT["Disjoint Train / Val / Test Partitions"]
    SPLIT -->|"Audit 3: Fit Scalers, Imputers, Encoders on Train Fold ONLY"| PIPE["Fold-Scoped Preprocessing Pipeline"]
    PIPE -->|"Audit 4: Drop Post-Outcome Target Proxies"| MODEL["Leakage-Free Model Training & Evaluation"]
```

| Leakage Category | Causal Mechanism | Classic Real-World Bug | Architectural Firewall |
| :--- | :--- | :--- | :--- |
| **1. Temporal (Look-Ahead) Leakage** | Future rows or post-event state updates bleed into historical predictions. | Using `sklearn.model_selection.train_test_split` randomly on time-series logs; joining against a mutable `users` table whose `subscription_tier` was overwritten *after* churn. | Use immutable append-only event tables (**point-in-time joins** `AS OF` prediction timestamp) and chronological walk-forward splits with a purge gap equal to label horizon $H$. |
| **2. Group / Entity Leakage** | Correlated observations from the same underlying entity span both train and validation folds. | Splitting medical chest X-rays randomly by image ID so Patient #402 appears in both train and test; splitting augmented paraphrases of the same prompt across folds. | Partition strictly by root entity key (`GroupKFold` on `patient_id`, `user_id`, `merchant_id`, or document cluster hash). |
| **3. Preprocessing-Before-Split Leakage** | Unsupervised or supervised dataset statistics are computed globally prior to cross-validation splitting. | Calling `scaler.fit_transform(X)`, `imputer.fit_transform(X)`, global TF-IDF, PCA, target encoding, or SMOTE oversampling on full `X` before `cross_val_score`. | Encapsulate **every** stateful estimator inside a fold-scoped pipeline (`sklearn.pipeline.Pipeline`); fit strictly on `X_train_fold` and call `.transform(X_val_fold)` read-only. |
| **4. Target Proxy (Anachronistic) Leakage** | A feature is causally downstream of, or deterministically encodes, the target event $Y$. | Including `discharge_disposition`, `late_fee_assessed`, or sequential database auto-increment IDs assigned separately to positive vs. negative batch scrapes. | Audit top-5 gain/SHAP features manually with domain owners; verify physical generation latency of every column exists *prior* to the serving API trigger. |

---

## 3. Missingness Mechanisms and Imputation Trade-Offs

Let $\mathbf{Z} \in \mathbb{R}^{n \times d}$ denote the complete underlying data matrix partitioned into observed entries $\mathbf{Z}_{\mathrm{obs}}$ and missing entries $\mathbf{Z}_{\mathrm{mis}}$, and let $\mathbf{M} \in \{0, 1\}^{n \times d}$ be the missingness indicator matrix ($M_{ij} = 1$ if $Z_{ij}$ is missing). Donald Rubin's taxonomy classifies the conditional distribution $P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}})$:

$$
\begin{aligned}
\textbf{MCAR:}\quad & P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) = P(\mathbf{M}) \\
\textbf{MAR:}\quad & P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) = P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}) \\
\textbf{MNAR:}\quad & P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) \text{ depends explicitly on unobserved } \mathbf{Z}_{\mathrm{mis}}
\end{aligned}
$$

- **MCAR (Missing Completely at Random)**: Example—a telemetry packet drops due to random network jitter unrelated to payload values. Complete-case analysis remains unbiased (though loses statistical power), and simple univariate median imputation introduces minimal bias.
- **MAR (Missing at Random)**: Example—younger applicants skip an optional `years_at_employer` field more frequently than older applicants, where `age` is observed in $\mathbf{Z}_{\mathrm{obs}}$, but conditional on `age` the missingness does not depend on true tenure. Complete-case deletion biases coefficients! Multivariate conditional imputation (MICE / iterative regression on $\mathbf{Z}_{\mathrm{obs}}$) or inverse-probability weighting recovers unbiased estimates.
- **MNAR (Missing Not at Random)**: Example—borrowers with severe undisclosed debt omit self-reported liabilities *because* liabilities are high, or an ICU lab test (`serum_lactate`) is ordered *only* when the attending physician suspects acute shock. **Under MNAR, the missingness indicator $M_{ij}$ itself carries massive predictive signal.**

| Imputation Strategy | Linear / Neural Impact | Tree / GBDT Impact | When to Use vs. Avoid |
| :--- | :--- | :--- | :--- |
| **Drop Rows (Complete Case)** | Unbiased *only* under MCAR; crashes at inference if production inputs contain nulls! | Unnecessary loss of training rows. | **Never** use for inference pipelines; acceptable only for dropping corrupted target labels $y_i = \text{NaN}$. |
| **Median + Binary Mask (`x_isna`)** | Preserves MNAR signal via weight on `x_isna` while preventing `NaN` propagation; slightly shrinks marginal variance. | Redundant split overhead if GBDT handles `NaN` natively, though explicit masks aid cross-feature interactions. | **Default production baseline** for linear models, SVMs, and neural networks on tabular inputs. |
| **Multivariate / Iterative (MICE, KNN)** | Preserves inter-feature covariance under MAR; $O(n^2 d)$ KNN or iterative latency is expensive online. | Rarely improves GBDT accuracy and risks masking informative MNAR absence unless paired with `x_isna` columns! | Offline scientific inference under MAR; pair with missingness indicators if MNAR is plausible. |
| **Native Learned Split Routing** | Not applicable to continuous inner-product layers. | Optimal: `XGBoost`/`LightGBM` learn a default child direction (left vs. right) per split directly minimizing loss. | **Default for GBDT models**—pass raw `np.nan` untouched without ad-hoc `-999` sentinel values unless needed. |

---

## 4. Outlier Diagnostics, Distribution Shifts & Adversarial Validation

### Robust Scale and Outlier Diagnostics

Sample mean $\bar{x}$ and sample standard deviation $s$ have breakdown point $0\%$—a single corrupted sensor spike $x_i = 10^9$ shifts both arbitrarily. Always inspect **robust statistics** alongside parametric moments during EDA:

1. **Median Absolute Deviation (MAD)**: $\mathrm{MAD}(\mathbf{x}) = \mathrm{median}(|\mathbf{x} - \mathrm{median}(\mathbf{x})|)$. For Gaussian data, the consistent scale estimator is $\hat{\sigma}_{\mathrm{MAD}} = 1.4826 \cdot \mathrm{MAD}(\mathbf{x})$, achieving a $50\%$ breakdown point.
2. **Heavy-Tailed Skewness**: Monetary amounts, token counts, and dwell times typically follow log-normal or Pareto power laws. Apply $\mathrm{sign}(x)\ln(1 + |x|)$ or fold-fitted **Yeo-Johnson** transforms before linear/neural layers and distance-based learners ($K$-NN, $K$-Means, RBF SVMs).
3. **Multivariate Outliers**: Coordinates that look benign marginally (e.g., height $1.55\text{ m}$ and weight $115\text{ kg}$ individually within $3\sigma$) stand out via robust Mahalanobis distance $(\mathbf{x} - \hat{\boldsymbol{\mu}}_{\mathrm{rob}})^\top \hat{\boldsymbol{\Sigma}}_{\mathrm{rob}}^{-1}(\mathbf{x} - \hat{\boldsymbol{\mu}}_{\mathrm{rob}}) > \chi^2_{d, 0.999}$.

### Dataset Shift Diagnostics: PSI and Adversarial Validation

Between training distribution $P_{\mathrm{train}}(\mathbf{X}, Y)$ and live production traffic $P_{\mathrm{prod}}(\mathbf{X}, Y)$, distinguish three drift regimes:

- **Covariate Shift**: $P_{\mathrm{train}}(\mathbf{X}) \neq P_{\mathrm{prod}}(\mathbf{X})$ while $P(Y \mid \mathbf{X})$ holds constant (e.g., expanding to a new demographic cohort).
- **Prior (Label) Shift**: $P_{\mathrm{train}}(Y) \neq P_{\mathrm{prod}}(Y)$ while $P(\mathbf{X} \mid Y)$ holds constant (e.g., flu season spikes base disease prevalence, invalidating default classification thresholds).
- **Concept Drift**: $P_{\mathrm{train}}(Y \mid \mathbf{X}) \neq P_{\mathrm{prod}}(Y \mid \mathbf{X})$ (e.g., fraudsters adapt attack patterns or macroeconomic shock alters credit default behavior for identical credit scores).

To monitor univariate covariate shift continuously without ground-truth labels, discretize reference $P$ and live window $Q$ using fixed **reference-quantile bins** $\{B_1, \dots, B_K\}$ (plus an explicit missingness bin for `NaN` rates) and compute the **Population Stability Index (PSI)** (symmetrized KL / Jeffreys divergence):

$$
\mathrm{PSI}(P, Q) = \sum_{b=1}^K (p_b - q_b) \ln\left(\frac{p_b}{q_b}\right)
$$

Industry operational thresholds: $\mathrm{PSI} < 0.10$ indicates stable traffic; $0.10 \le \mathrm{PSI} < 0.25$ triggers warning investigation; $\mathrm{PSI} \ge 0.25$ signals severe distribution shift requiring recalibration or retraining. For **multivariate** covariate shift, run **Adversarial Validation**: concatenate $\mathbf{X}_{\mathrm{train}}$ (label $0$) and $\mathbf{X}_{\mathrm{prod}}$ (label $1$), train a fast GBDT classifier with 5-fold CV, and inspect ROC-AUC. An AUC near $0.50$ confirms distributional parity; an AUC $> 0.70$ proves multivariate drift, and the top feature importances immediately isolate the culprit upstream columns.

---

## 5. Python Reference: Automated Schema Contract, Leakage & PSI Auditor

```python
from dataclasses import dataclass
import warnings
import numpy as np


@dataclass(frozen=True)
class ColumnRule:
    name: str
    max_null_rate: float = 0.20
    min_val: float = -np.inf
    max_val: float = np.inf


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    """Compute quantile-binned PSI with binary/zero-inflated support, NaN bin, and Laplace smoothing."""
    if ref.size == 0 or cur.size == 0:
        return 0.0
    ref_nan, cur_nan = int(np.isnan(ref).sum()), int(np.isnan(cur).sum())
    ref_clean = ref[~np.isnan(ref)]
    cur_clean = cur[~np.isnan(cur)]
    if ref_clean.size == 0 and cur_clean.size == 0:
        return 0.0

    if ref_clean.size == 0:
        edges = np.array([-np.inf, np.inf])
    else:
        edges = np.unique(np.quantile(ref_clean, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(edges) == 1:
            v0 = float(edges[0])
            edges = np.array([-np.inf, v0 - 1e-9, v0 + 1e-9, np.inf])
        elif len(edges) == 2:
            v0, v1 = float(edges[0]), float(edges[1])
            edges = np.array([-np.inf, 0.5 * (v0 + v1), np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf

    p_obs, _ = np.histogram(ref_clean, bins=edges)
    q_obs, _ = np.histogram(cur_clean, bins=edges)
    p_counts = np.append(p_obs, ref_nan).astype(np.float64)
    q_counts = np.append(q_obs, cur_nan).astype(np.float64)

    k_bins = len(p_counts)
    p_prob = (p_counts + eps) / (float(ref.size) + k_bins * eps)
    q_prob = (q_counts + eps) / (float(cur.size) + k_bins * eps)
    return float(np.sum((p_prob - q_prob) * np.log(p_prob / q_prob)))


def audit_split_and_contract(
    X_train: np.ndarray,
    X_val: np.ndarray,
    train_groups: np.ndarray,
    val_groups: np.ndarray,
    train_ts: np.ndarray,
    val_ts: np.ndarray,
    rules: list[ColumnRule],
    psi_threshold: float = 0.25,
) -> list[str]:
    """Validate schema invariants, entity/temporal split integrity, and covariate drift."""
    violations: list[str] = []

    # 1. Group/entity disjointness audit
    shared_entities = np.intersect1d(train_groups, val_groups)
    if len(shared_entities) > 0:
        violations.append(f"GROUP_LEAKAGE: {len(shared_entities)} entity IDs overlap across train/val.")

    # 2. Temporal causal ordering audit
    if np.max(train_ts) >= np.min(val_ts):
        violations.append("TEMPORAL_LEAKAGE: max(train_ts) >= min(val_ts); enforce chronological purge.")

    # 3. Per-column schema bounds and PSI covariate shift check
    for idx, rule in enumerate(rules):
        col_tr, col_va = X_train[:, idx], X_val[:, idx]
        for split_name, arr in (("train", col_tr), ("val", col_va)):
            null_rate = float(np.isnan(arr).mean())
            if null_rate > rule.max_null_rate:
                violations.append(f"NULL_RATE[{rule.name}:{split_name}]: {null_rate:.3f} > {rule.max_null_rate:.3f}")
            valid = arr[~np.isnan(arr)]
            if len(valid) > 0 and (np.min(valid) < rule.min_val or np.max(valid) > rule.max_val):
                violations.append(f"RANGE_VIOLATION[{rule.name}:{split_name}]: outside [{rule.min_val}, {rule.max_val}]")

        psi = compute_psi(col_tr, col_va)
        if psi >= psi_threshold:
            violations.append(f"DRIFT_ALERT[{rule.name}]: PSI={psi:.3f} >= {psi_threshold:.3f}")

    return violations


class FoldSafePreprocessor:
    """Leakage-free tabular transformer fitting medians, MNAR masks, and z-scores strictly on train."""

    def __init__(self) -> None:
        self.medians_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "FoldSafePreprocessor":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(X_train, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med)
        imputed = np.where(np.isnan(X_train), self.medians_, X_train)
        self.means_ = np.mean(imputed, axis=0)
        stds = np.std(imputed, axis=0)
        self.scales_ = np.where(stds > 1e-12, stds, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.means_ is None or self.scales_ is None:
            raise RuntimeError("Call fit(X_train) inside the training fold prior to transform().")
        isna_mask = np.isnan(X).astype(np.float64)
        imputed = np.where(np.isnan(X), self.medians_, X)
        standardized = (imputed - self.means_) / self.scales_
        return np.hstack([standardized, isna_mask])


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    X_tr = np.column_stack([rng.normal(50.0, 10.0, 1000), rng.binomial(1, 0.10, 1000).astype(float)])
    X_va = np.column_stack([rng.normal(62.0, 10.0, 400), rng.binomial(1, 0.45, 400).astype(float)])
    schema = [ColumnRule("age", max_null_rate=0.05, min_val=0.0, max_val=120.0), ColumnRule("flag", min_val=0.0)]
    issues = audit_split_and_contract(
        X_tr, X_va, np.arange(1000), np.arange(1000, 1400), np.arange(1000), np.arange(1001, 1401), schema
    )
    assert compute_psi(np.full(50, np.nan), np.full(50, np.nan)) == 0.0
    prep = FoldSafePreprocessor().fit(np.column_stack([X_tr, np.full(1000, np.nan)]))
    assert prep.transform(np.column_stack([X_va, np.ones(400)])).shape == (400, 6)
    print("Audit findings:", issues)
```

---

## 6. Production Failure Modes & Pre-Launch Checklist

- **Right-Censored Label Maturation Bias:** Training a 30-day churn or 60-day loan-default model on events generated last week treats *not-yet-matured* positives as clean negatives ($y = 0$), artificially depressing predicted risk on recent traffic. Enforce a strict label-maturity cutoff (`event_ts <= cutoff_ts - label_horizon`) or adopt right-censored survival models.
- **Batch-vs.-Streaming Feature Skew ("Training-Serving Skew"):** Recomputing historical training features with nightly warehouse SQL (`DATE_TRUNC` in UTC, backward-filled joins) while computing real-time features in streaming Flink/Redis (sliding event windows, local timezones, empty-cache defaults) silently corrupts online predictions. Eliminate skew by logging exact feature vectors at live scoring time (**log-and-wait**) so future training tables read actual served payloads.
- **Numeric Sentinel Pollution (`-1`, `-999`, `999999`):** Upstream operational databases routinely encode missing fields as `-999` or `1970-01-01`. Linear models, SVMs, KNN, and neural nets interpret `-999` as a massive literal coordinate magnitude, tilting hyperplanes wildly. Canonicalize all domain sentinels to `NaN` + explicit binary indicator at the schema contract boundary.
- **Silent Category Vocabulary Drift:** When an upstream microservice renames `"iOS"` to `"ios_mobile"` or introduces a new region code, naive one-hot/embedding lookups map 30% of live traffic to the all-zero or `<UNK>` vector without throwing HTTP errors. Monitor per-column `<UNK>` rate and cardinality shifts alongside numeric PSI.
- **Pre-Launch Data-Centric Sign-Off Gate:**
  1. North-Star KPI, operational guardrails, and cost-weighted proxy loss signed off in writing.
  2. Point-in-time feature causality (`t_feature <= t_decision`) and disjoint entity/temporal splits verified programmatically.
  3. All stateful transformers (`Imputer`, `Scaler`, `TargetEncoder`, `PCA`) encapsulated inside fold-scoped pipelines.
  4. Tier-0, Tier-1, and Tier-2 baselines benchmarked on identical splits before approving Tier-3 complexity.

---

**Navigation:** Previous: [Chapter 1.2: Probability, Information Theory & Statistics](./02-probability-information-theory-and-statistics.md) | Part Index: [Part I: Mathematical & Data Foundations](../01-foundations/README.md) | Next: [Part II: Classical Machine Learning](../02-classical-ml/README.md)
