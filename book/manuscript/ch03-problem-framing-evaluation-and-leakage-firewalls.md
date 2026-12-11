# Chapter 3: Framing Machine Learning Problems and Defeating Data Leakage

Three days before a flagship checkout-fraud classifier was scheduled to take over live payment blocking, its offline validation report looked unassailable: a `0.994 ROC-AUC` across four million historical card authorizations, outperforming the incumbent rules engine by fourteen points. On day one of shadow deployment—scoring live transactions in real time without blocking traffic—the model collapsed. Recall at the target alert volume dropped below $18\%$, and over $95\%$ of flagged transactions belonged to legitimate repeat customers. A postmortem uncovered two compounding framing and pipeline errors. First, the historical training warehouse joined a mutable `transactions` table containing `dispute_queue_assigned_at`, an operational timestamp populated asynchronously $400\text{ milliseconds}$ *after* an issuing bank raised a fraud inquiry; offline, that anachronistic proxy gave away the target nearly deterministically, whereas online at authorization millisecond zero the column was always null. Second, even after engineers stripped the leaked column and retrained a clean model achieving `0.970 ROC-AUC` ($90\%$ true positive rate at a $2\%$ false positive rate), true fraud prevalence on the platform was only $\pi = 0.1\%$: at that base rate, a $2\%$ false positive rate generated twenty legitimate customer lockouts for every genuine fraudster caught, driving precision down to $4.3\%$.

Across industrial and scientific deployments, disciplined objective framing, realistic baseline ladders, missingness modeling, and airtight causal split firewalls routinely deliver an order of magnitude greater production lift than swapping neural backbones on a compromised dataset. Before writing a single optimization loop, an engineering team must establish a verifiable mathematical contract linking the domain decision policy to a leakage-free empirical dataset.

## 3.1 Translating Product KPIs into Calibrated Policies and Proxy Losses

Domain stakeholders never request "a binary classifier minimizing cross-entropy." Product, clinical, and infrastructure leads care about asymmetric operational outcomes: maximizing net gross merchandise value net of chargeback penalties and manual review labor, detecting early septic shock without inducing ICU alarm fatigue, or routing retrieval queries under a strict `p95` latency ceiling. Translating an executive goal into gradient updates requires aligning four distinct layers:

| Framing Layer | Owner and Deliverable | Payment Fraud-Detection Contract | Clinical ICU Sepsis-Triage Contract |
| :--- | :--- | :--- | :--- |
| **1. North-Star KPI** | Product / Clinical Lead | Maximize net settled GMV minus principal chargebacks, network fees, and review cost. | Maximize 30-day sepsis survival subject to $\le 2$ false clinician pages per 12-hour shift. |
| **2. Decision Policy** | ML Systems Architect | Auto-approve if $\hat{p} < \tau_1(v)$, queue review if $\tau_1(v) \le \hat{p} < \tau_2(v)$, block if $\hat{p} \ge \tau_2(v)$ for amount $v$. | Page rapid-response team only when calibrated $\hat{p}_t \ge \tau_{\mathrm{cap}}$ across two consecutive vitals windows. |
| **3. Offline Eval Metric** | ML / Evaluation Engineer | Expected Net Dollar Utility $\sum_i u(y_i, \pi(\mathbf{x}_i, v_i))$ + `PR-AUC` + Recall at $0.2\%$ FPR + ECE. | Sensitivity at fixed $98.5\%$ Specificity + `PR-AUC` evaluated out-of-hospital (`GroupKFold`). |
| **4. Proxy Training Loss** | Training Pipeline | Sample-weighted Binary Cross-Entropy + post-hoc isotonic calibration on held-out time slice. | Class-weighted log-loss + Platt or isotonic probability calibration on held-out site fold. |

Two structural misalignment hazards threaten this hierarchy. The first is *Goodhart's Law* (metric-loss divergence): optimizing pure click-through-rate (`CTR`) cross-entropy rewards sensationalist clickbait that spikes immediate clicks while eroding 30-day subscriber retention; production rankers resolve this by training multi-task heads predicting both immediate engagement and downstream dwell satisfaction, blending calibrated expectations in the serving policy.

The second hazard is *action-conditioned censorship (selective labels)*. In credit underwriting, automated moderation, and payment blocking, ground-truth repayment or chargeback outcomes $y_i$ are observed *only* for requests the historical policy approved ($a_i = 1$). Training naively on approved traffic induces severe survivorship bias (the *reject inference* trap), blinding the model to high-risk regions previously blocked. Recovering unbiased population risk requires pairing a bounded randomized exploration budget (such as approving $1\%\text{--}2\%$ of capped-value borderline traffic under an $\epsilon$-greedy policy) with *clipped Inverse Propensity Weighting (`IPW`)* evaluated strictly over observed outcomes $\{i : a_i = 1\}$:

$$
\mathcal{L}_{\mathrm{IPW}}(\boldsymbol{\theta}) = \frac{1}{n}\sum_{i:\,a_i = 1} \frac{\ell\big(y_i, \hat{y}_{\boldsymbol{\theta}}(\mathbf{x}_i)\big)}{\max\!\big(\hat{\pi}_0(A = 1 \mid \mathbf{x}_i),\; \epsilon\big)}
$$

Restricting the summation index explicitly to $\{i : a_i = 1\}$ rather than multiplying $a_i \cdot \ell(y_i, \hat{y}_i)$ across all $n$ rows is an essential numerical safeguard: when rejected rows store $y_i = \text{NaN}$, IEEE-754 arithmetic evaluates `0.0 * NaN = NaN`, poisoning the entire batch gradient. Meanwhile, the propensity floor $\epsilon \in [0.01, 0.05]$ caps single-sample weight variance at $1/\epsilon$ at the cost of a small, controlled boundary bias.

## 3.2 Rare-Event Metrics, Bayes Cost Thresholds, and the Four-Tier Baseline Ladder

Choosing the wrong ranking metric disguises severe operational failure whenever the positive class prevalence $\pi = P(Y = 1) \ll 1$ is rare. Let True Positive Rate (Recall) be $\mathrm{TPR} = P(\hat{Y} = 1 \mid Y = 1)$ and False Positive Rate be $\mathrm{FPR} = P(\hat{Y} = 1 \mid Y = 0)$. By Bayes' rule, Positive Predictive Value (Precision) depends explicitly on base rate $\pi$:

$$
\mathrm{PPV} = P(Y = 1 \mid \hat{Y} = 1) = \frac{\pi\,\mathrm{TPR}}{\pi\,\mathrm{TPR} + (1 - \pi)\mathrm{FPR}}
$$

Because `ROC-AUC` integrates $\mathrm{TPR}$ against $\mathrm{FPR}$, both axes condition on true class $Y$, rendering `ROC-AUC` *completely invariant to class prevalence $\pi$*. A classifier with $\mathrm{TPR} = 0.90$ and $\mathrm{FPR} = 0.02$ boasts an impressive `ROC-AUC` above $0.96$, yet at fraud prevalence $\pi = 0.001$ its precision collapses to $0.0009 / (0.0009 + 0.999 \times 0.02) = 0.0009 / 0.02088 \approx 4.31\%$. *Precision-Recall AUC (`PR-AUC` / Average Precision)*, whose random-guessing baseline equals $\pi$ rather than $0.50$, integrates $\mathrm{PPV}$ against $\mathrm{TPR}$ and is mandatory whenever $\pi < 0.05$.

Converting continuous model scores into binary actions ($\hat{Y} \in \{0, 1\}$) requires replacing arbitrary $0.50$ software defaults with decision theory. Given incremental false-positive loss $C_{\mathrm{FP}} > 0$ (relative to a true negative) and incremental false-negative loss $C_{\mathrm{FN}} > 0$ (relative to a true positive), acting ($\hat{Y} = 1$) on an observation with *calibrated* posterior probability $\hat{p}(\mathbf{x}) \approx P(Y = 1 \mid \mathbf{x})$ incurs expected loss $(1 - \hat{p}(\mathbf{x}))C_{\mathrm{FP}}$, whereas abstaining ($\hat{Y} = 0$) incurs $\hat{p}(\mathbf{x})C_{\mathrm{FN}}$. Acting minimizes expected cost whenever $(1 - \hat{p}(\mathbf{x}))C_{\mathrm{FP}} \le \hat{p}(\mathbf{x})C_{\mathrm{FN}}$, yielding the *Bayes cost-optimal threshold*:

$$
\tau^* = \frac{C_{\mathrm{FP}}}{C_{\mathrm{FP}} + C_{\mathrm{FN}}}
$$

Probability calibration (Chapter 7) is therefore non-negotiable: `ROC-AUC` and `PR-AUC` depend purely on rank order, so monotonic score distortions leave both metrics untouched while rendering $\tau^*$ economically destructive.

### Worked Numerical Example 3.1 — Transaction-Scaled Bayes Threshold vs. Default $0.50$ Cutoff

Consider an instant-payout gateway processing $100{,}000$ transfers where fraud prevalence is $\pi = 0.002$ ($200$ true frauds and $99{,}800$ legitimate transfers). Manual hold friction on a legitimate transfer costs $C_{\mathrm{FP}} = \$12$, whereas approving a fraudulent transfer of amount $v = \$228$ costs $C_{\mathrm{FN}} = \$228$ in unrecoverable principal. Applying the Bayes threshold formula gives

$$
\tau^*(\$228) = \frac{12}{12 + 228} = \frac{12}{240} = 0.050
$$

Suppose a well-calibrated GBDT operating at the naive default cutoff $\tau = 0.50$ catches only $35\%$ of frauds ($\mathrm{TPR}_{0.50} = 0.35$, missing $130$ frauds) with $\mathrm{FPR}_{0.50} = 0.0005$ ($50$ false holds), incurring total loss $130(\$228) + 50(\$12) = \$29{,}640 + \$600 = \$30{,}240$. Lowering the operating threshold to the Bayes-optimal $\tau^* = 0.050$ lifts recall to $\mathrm{TPR}_{0.05} = 0.85$ (missing only $30$ frauds) while raising $\mathrm{FPR}_{0.05}$ to $0.0080$ ($798$ false holds), slashing total operational loss to $30(\$228) + 798(\$12) = \$6{,}840 + \$9{,}576 = \$16{,}416$—a net saving of $\$13{,}824$ per $100{,}000$ transfers ($45.7\%$ cost reduction) without changing a single model weight!

To prevent premature architectural complexity, every modeling effort should climb a strict *four-tier baseline hierarchy* evaluated on identical validation splits:
1. **Tier 0 (Deterministic Heuristic / Zero-Rule):** Entity historical mean, $y_{t-1}$ persistence, or a three-clause domain SQL rule to verify end-to-end label alignment and utility accounting at near-zero cost.
2. **Tier 1 (Regularized Linear Model):** Standardized features plus binary missingness indicators fed into `Ridge` or $L_2$ `LogisticRegression` (Chapter 4). Establishes an interpretable linear floor and acts as a canary for data leakage: if Tier 1 hits `0.99 ROC-AUC` on noisy behavioral logs, the table is leaking.
3. **Tier 2 (Workhorse Non-Linear Baseline):** Tuned histogram GBDT (`LightGBM`/`CatBoost`, Chapter 5) or `TabPFN-v2` on tabular schemas, or frozen pretrained embeddings plus a linear probe on text and vision. In over $80\%$ of structured-data systems, Tier 2 becomes the production ship candidate.
4. **Tier 3 (Bespoke Deep, Multi-Stage, or Agentic System):** Justified *only* when measured North-Star lift over Tier 2 clears the ongoing operational tax of GPU serving latency, tail-case fragility, and retraining pipelines.

## 3.3 Split Topologies and the Four-Part Taxonomy of Data Leakage

*Data leakage* occurs whenever information physically unavailable at live decision timestamp $t_{\mathrm{pred}}$ enters feature construction, split assignment, or parameter estimation, creating mutual information $I(\mathbf{X}_{\mathrm{train}}; \mathbf{y}_{\mathrm{val}}) > 0$ across evaluation boundaries. Validation split topology must mirror the causal deployment dependency graph: `StratifiedKFold` is valid *only* for exchangeable i.i.d. observations; `GroupKFold` (or `StratifiedGroupKFold`) forces every root entity (`patient_id`, `user_id`, `merchant_id`, or prompt cluster) into at most one fold so memorization cannot masquerade as generalization; and *Purged Walk-Forward Validation* enforces chronological ordering ($t_{\mathrm{train}} < t_{\mathrm{val}}$) while excising a purge buffer of width $H$ equal to the target label maturation horizon so training outcome windows $[t_i, t_i + H]$ never overlap $t_{\mathrm{val,start}}$.

```mermaid
flowchart TD
    RAW["Raw Operational Event Streams & Tables"] -->|"Gate 1: Point-in-Time Filter (t_feat <= t_pred)"| PIT["Immutable ASOF Feature Snapshot"]
    PIT -->|"Gate 2: Partition by Chronology (+ Horizon Purge H) & Root Entity ID"| SPLIT["Disjoint Train / Val / Test Folds"]
    SPLIT -->|"Gate 3: Fit Imputers, Scalers & Encoders on Train Fold ONLY"| PIPE["Fold-Scoped Preprocessing Pipeline"]
    PIPE -->|"Gate 4: Audit Top-Gain Columns Against Domain Arrival Latency"| CLEAN["Leakage-Free Model Training & Utility Readout"]
```

| Leakage Class | Underlying Causal Violation | Classic Production Anti-Pattern | Mandatory Architectural Firewall |
| :--- | :--- | :--- | :--- |
| **1. Temporal (Look-Ahead)** | Future state updates or matured labels bleed backward into historical rows. | Random `train_test_split` on event logs; `JOIN` against mutable `users` table overwritten *after* churn. | Append-only event logs queried via point-in-time `ASOF JOIN` ($t_{\mathrm{feat}} \le t_{\mathrm{pred}}$) + horizon-purged chronological splits (Chapter 22). |
| **2. Group / Entity** | Repeated measurements of one physical entity span train and validation folds. | Splitting chest X-rays by `image_id` instead of `patient_id`; splitting paraphrased benchmark prompts across folds. | Partition strictly by root entity identifier (`GroupKFold`) or MinHash near-duplicate cluster ID (Chapter 13). |
| **3. Preprocessing-Before-Split** | Global moments, quantiles, vocabulary, or synthetic rows use validation data. | Running `scaler.fit_transform(X)`, global imputation, TF-IDF, PCA, target encoding, or `SMOTE` prior to splitting. | Wrap every stateful transform inside a fold-scoped pipeline (`fit` strictly on `X_train`, read-only `transform` on `X_val`). |
| **4. Target Proxy (Anachronistic)** | Feature is causally downstream of—or co-generated by—the target outcome $Y$. | Including `late_fee_billed`, `discharge_code`, or sequential database IDs assigned during separate positive/negative batch exports. | Domain latency audit of top-10 SHAP/gain features verifying physical field availability prior to online scoring request. |

## 3.4 Missingness Mechanisms (`MCAR`/`MAR`/`MNAR`), Robust Scale, and `PSI` Drift

Real telemetry contains nulls that are rarely accidental. Partitioning the complete latent data matrix $\mathbf{Z} = (\mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) \in \mathbb{R}^{n \times d}$ alongside binary missingness mask $\mathbf{M} \in \{0, 1\}^{n \times d}$ ($M_{ij} = 1$ iff $Z_{ij}$ is missing), Donald Rubin's hierarchy classifies the conditional distribution $P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}})$ into three regimes:

$$
\text{MCAR: } P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) = P(\mathbf{M}), \qquad \text{MAR: } P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}}) = P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}})
$$

while under **MNAR (*Missing Not at Random*)**, $P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}})$ depends irreducibly on the unobserved values $\mathbf{Z}_{\mathrm{mis}}$ themselves. Packet drops from random wireless interference satisfy `MCAR`; optional income or tenure blanks correlated solely with observed applicant age satisfy `MAR` (where row deletion biases slopes, requiring conditional regression/MICE or weighting); and borrowers omitting self-reported debt *because* liabilities are crushing, or clinicians ordering arterial lactate *only* when acute shock is suspected, exemplify `MNAR`. Under `MNAR`, the binary indicator $M_{ij}$ is often the highest-information feature in the schema! Consequently, linear and neural pipelines must never drop incomplete rows at inference or leave raw operational sentinels (`-999`, `999999`) unparsed; instead, canonicalize sentinels to `NaN` and pair fold-fitted median imputation with explicit binary mask columns `x_isna` (whereas histogram GBDTs route raw `NaN` natively to whichever child minimizes split loss; Chapter 5).

Exploratory diagnostics must similarly guard against heavy-tailed corruption and deployment drift. Because sample mean and standard deviation have a $0\%$ breakdown point—a single $10^9$ sensor glitch corrupts both arbitrarily—pair them with the *Median Absolute Deviation* $\mathrm{MAD}(\mathbf{x}) = \mathrm{median}(|\mathbf{x} - \mathrm{median}(\mathbf{x})|)$ scaled by the Gaussian consistency constant $\hat{\sigma}_{\mathrm{MAD}} = 1.4826\,\mathrm{MAD}(\mathbf{x})$ ($50\%$ breakdown point), apply signed logarithmic $\mathrm{sign}(x)\ln(1 + |x|)$ or fold-fitted Yeo-Johnson transforms to Pareto-skewed monetary/token counts, and check robust Mahalanobis distances for multivariate anomalies. Once deployed, distinguish *covariate shift* ($P(\mathbf{X})$ drifts, $P(Y \mid \mathbf{X})$ stable), *prior/label shift* ($P(Y)$ drifts, shifting optimal cutoffs), and *concept drift* ($P(Y \mid \mathbf{X})$ changes). To monitor univariate covariate shift prior to label arrival, partition reference distribution $P$ into fixed quantile bins $\{B_1, \dots, B_K\}$ plus a dedicated `NaN` bin—handling binary or zero-inflated columns cleanly when interior quantiles collide—and compute the *Population Stability Index (`PSI`)* (Jeffreys symmetrized KL divergence):

$$
\mathrm{PSI}(P, Q) = \sum_{b=1}^{K+1} (p_b - q_b)\ln\!\left(\frac{p_b}{q_b}\right) \ge 0
$$

Operational thresholds treat $\mathrm{PSI} < 0.10$ as stable, $0.10 \le \mathrm{PSI} < 0.25$ as moderate shift warranting investigation, and $\mathrm{PSI} \ge 0.25$ as severe drift triggering recalibration or retraining; multivariate shifts are audited via *adversarial validation* (training a 5-fold GBDT to distinguish $\mathbf{X}_{\mathrm{train}}$ labeled $0$ from $\mathbf{X}_{\mathrm{prod}}$ labeled $1$, where `ROC-AUC > 0.70` isolates drifting feature interactions). Listing 3.1 implements a binary-safe `PSI` monitor, split-leakage contract auditor, and fold-safe preprocessor.

### Listing 3.1 — Binary/NaN-Safe PSI Monitor, Split-Leakage Auditor, and Fold-Safe Preprocessor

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
    """Compute reference-quantile PSI safely across continuous, binary, zero-inflated, and NaN arrays."""
    if ref.size == 0 or cur.size == 0:
        return 0.0
    ref_nan, cur_nan = int(np.isnan(ref).sum()), int(np.isnan(cur).sum())
    ref_clean, cur_clean = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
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
            edges = np.array([-np.inf, 0.5 * float(edges[0] + edges[1]), np.inf])
        else:
            edges[0], edges[-1] = -np.inf, np.inf

    p_obs, _ = np.histogram(ref_clean, bins=edges)
    q_obs, _ = np.histogram(cur_clean, bins=edges)
    p_counts = np.append(p_obs, ref_nan).astype(np.float64)
    q_counts = np.append(q_obs, cur_nan).astype(np.float64)

    k = len(p_counts)
    p_prob = (p_counts + eps) / (float(ref.size) + k * eps)
    q_prob = (q_counts + eps) / (float(cur.size) + k * eps)
    return float(np.sum((p_prob - q_prob) * np.log(p_prob / q_prob)))


def audit_split_and_contract(
    X_tr: np.ndarray,
    X_va: np.ndarray,
    tr_groups: np.ndarray,
    va_groups: np.ndarray,
    tr_ts: np.ndarray,
    va_ts: np.ndarray,
    rules: list[ColumnRule],
    horizon: float = 0.0,
    psi_limit: float = 0.25,
) -> list[str]:
    """Programmatically verify group disjointness, horizon-purged chronology, bounds, and PSI."""
    issues: list[str] = []
    overlap = np.intersect1d(tr_groups, va_groups)
    if len(overlap) > 0:
        issues.append(f"GROUP_LEAKAGE: {len(overlap)} shared entity IDs across train and val.")
    if float(np.max(tr_ts)) + horizon >= float(np.min(va_ts)):
        issues.append("TEMPORAL_LEAKAGE: max(train_ts) + horizon >= min(val_ts).")

    for idx, rule in enumerate(rules):
        for tag, col in (("train", X_tr[:, idx]), ("val", X_va[:, idx])):
            null_frac = float(np.isnan(col).mean())
            if null_frac > rule.max_null_rate:
                issues.append(f"NULL_RATE[{rule.name}:{tag}]: {null_frac:.3f} > {rule.max_null_rate:.3f}")
            valid = col[~np.isnan(col)]
            if valid.size > 0 and (np.min(valid) < rule.min_val or np.max(valid) > rule.max_val):
                issues.append(f"BOUNDS[{rule.name}:{tag}]: outside [{rule.min_val}, {rule.max_val}].")
        psi = compute_psi(X_tr[:, idx], X_va[:, idx])
        if psi >= psi_limit:
            issues.append(f"PSI_DRIFT[{rule.name}]: {psi:.3f} >= {psi_limit:.3f}")
    return issues


class FoldSafePreprocessor:
    """Fit medians, MNAR missingness masks, and z-score parameters strictly on training fold."""

    def __init__(self) -> None:
        self.medians_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "FoldSafePreprocessor":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(X_train, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med)
        imp = np.where(np.isnan(X_train), self.medians_, X_train)
        self.means_ = np.mean(imp, axis=0)
        stds = np.std(imp, axis=0)
        self.scales_ = np.where(stds > 1e-12, stds, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.medians_ is None or self.means_ is None or self.scales_ is None:
            raise RuntimeError("Must call fit(X_train) prior to transform().")
        mask = np.isnan(X).astype(np.float64)
        imp = np.where(np.isnan(X), self.medians_, X)
        return np.hstack([(imp - self.means_) / self.scales_, mask])


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    X_train = np.column_stack([rng.normal(45.0, 10.0, 1000), rng.binomial(1, 0.10, 1000).astype(float)])
    X_val = np.column_stack([rng.normal(58.0, 10.0, 400), rng.binomial(1, 0.45, 400).astype(float)])
    rules = [ColumnRule("age", max_null_rate=0.05, min_val=0.0, max_val=120.0), ColumnRule("flag", min_val=0.0)]
    found = audit_split_and_contract(
        X_train, X_val, np.arange(1000), np.arange(1000, 1400), np.arange(1000), np.arange(1010, 1410), rules, 5.0
    )
    assert len(found) == 2 and compute_psi(np.full(30, np.nan), np.full(30, np.nan)) == 0.0
    prep = FoldSafePreprocessor().fit(np.column_stack([X_train, np.full(1000, np.nan)]))
    assert prep.transform(np.column_stack([X_val, np.ones(400)])).shape == (400, 6)
    print("Verified contract flags:", found)
```

> **Production Postmortem — Post-Event Status Columns Disguised as Features:** A B2B SaaS renewal team built a 60-day churn predictor joining nightly `accounts` snapshots against support-ticket summaries. The Tier-1 logistic baseline jumped from `0.71` to `0.988 PR-AUC` after adding `billing_contact_role_code`. Feature attribution showed `role_code == "cancellation_specialist"` carried an odds ratio above $400\times$: whenever an enterprise customer emailed legal termination notice (day $-45$ before contract end), CRM routing reassigned their account record in place to a retention specialist, overwriting historical `accounts` state without recording a slowly-changing-dimension timestamp! Offline nightly snapshots read the overwritten post-notice role as if it had existed 60 days earlier; online at day $-60$, no notice had arrived yet and recall collapsed to baseline. Adding two permanent controls—immutable append-only CDC event tables joined strictly via `ASOF` timestamps ($t_{\mathrm{event}} \le t_{\mathrm{pred}}$) and an automated **log-and-wait** feature store recording exact serving-time feature vectors—eliminated anachronistic overwrites across all downstream models.

## Key Engineering Takeaways

1. **Align proxy losses to decision economics and correct selective-label censorship:** Separate ranking loss from calibrated Bayes decision cutoffs $\tau^* = C_{\mathrm{FP}} / (C_{\mathrm{FP}} + C_{\mathrm{FN}})$, and weight approved-only historical outcomes via clipped `IPW` strictly over $\{i : a_i = 1\}$ paired with bounded $\epsilon$-greedy exploration.
2. **Mandate `PR-AUC` over `ROC-AUC` under rare base rates:** Because `ROC-AUC` is prevalence-invariant, small false positive rates mask catastrophic precision collapse whenever $\pi \ll 0.05$.
3. **Enforce all four data-leakage firewalls programmatically:** Combine point-in-time `ASOF` snapshots, horizon-purged chronological and `GroupKFold` entity partitions, fold-scoped preprocessing (`FoldSafePreprocessor`), and physical arrival-latency audits on top-gain features.
4. **Preserve `MNAR` missingness indicators and monitor `PSI` continuously:** Canonicalize domain sentinels (`-999`) to `NaN` plus binary `x_isna` masks for linear/neural estimators, and track quantile + `NaN` bin `PSI` alongside multivariate adversarial validation.

With the mathematical, causal, and data-centric foundations of Part I complete, Part II enters our first major modeling family—classical machine learning and modern tabular systems—beginning in Chapter 4 with regularized linear models, sparsity geometry, and first- and second-order convex optimization.

## Exercises

**Exercise 3.1 (Rare-Event Precision Collapse and Amount-Dependent Bayes Cutoffs):** An international wire-fraud classifier operates on traffic with base fraud rate $\pi = 0.002$ ($0.2\%$). At its legacy threshold, $\mathrm{TPR} = 0.85$ and $\mathrm{FPR} = 0.015$. (a) Calculate exact Precision ($\mathrm{PPV}$) and the number of false customer lockouts generated per genuine fraud caught. (b) Suppose holding a legitimate wire costs $C_{\mathrm{FP}} = \$18$ in support and churn loss, whereas missing a fraudulent wire of dollar value $v$ costs $C_{\mathrm{FN}}(v) = v + \$32$. Derive the calibrated Bayes optimal cutoff $\tau^*(v)$ and evaluate $\tau^*(v)$ at $v = \$50$ versus $v = \$1{,}768$.

**Exercise 3.2 (Selective-Label Clipped `IPW` Numerics and Global Preprocessing Leakage):** (a) An underwriting policy $\pi_0(A = 1 \mid \mathbf{x}) \in [0.002, 0.98]$ approves loans $a_i \in \{0, 1\}$, observing repayment labels $y_i \in \{0, 1\}$ strictly when $a_i = 1$ (encoding rejected $y_i$ as `NaN`). Write the clipped selective-label `IPW` objective with floor $\epsilon = 0.02$, state the maximum single-row weight, explain the bias-variance role of $\epsilon$, and show why evaluating $\frac{1}{n}\sum_{i=1}^n a_i \ell(y_i, \hat{y}_i) / \max(\pi_{0,i}, \epsilon)$ corrupts gradients in IEEE-754 arithmetic. (b) Trace algebraically how running global `z`-score standardization and median imputation across all rows prior to 5-fold chronological validation leaks future covariate drift into early training folds.

**Exercise 3.3 (Rubin's Missingness Classification and Explicit `PSI` Audit):** (a) Classify each missingness mechanism as `MCAR`, `MAR`, or `MNAR` by analyzing $P(\mathbf{M} \mid \mathbf{Z}_{\mathrm{obs}}, \mathbf{Z}_{\mathrm{mis}})$, and specify the optimal handling for $L_2$ logistic regression versus LightGBM: (i) bedside clinicians draw arterial lactate only when unrecorded visual signs suggest acute shock; (ii) an optional lifestyle questionnaire is skipped more often by older patients (`age` is fully observed, and skipping is independent of lifestyle given `age`); (iii) $1\%$ of telemetry packets drop due to random router buffer overflows. (b) Given four bins (three reference terciles plus an explicit `NaN` bin) with reference shares $\mathbf{p} = [0.30, 0.30, 0.30, 0.10]$ and live shares $\mathbf{q} = [0.20, 0.25, 0.30, 0.25]$, compute $\mathrm{PSI}(P, Q)$ in nats to four decimal places and interpret the operational alert tier.
