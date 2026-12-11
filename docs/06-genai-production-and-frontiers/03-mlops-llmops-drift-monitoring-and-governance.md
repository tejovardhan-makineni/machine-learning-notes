# Chapter 6.3: MLOps, LLMOps, Drift Monitoring & Governance

Offline validation metrics represent an optimistic upper bound measured on stationary historical snapshots.
Once exposed to live production traffic, predictive and generative systems face **online/offline training-serving skew**, **covariate and concept drift**, **silent upstream schema breakages**, and **strict regulatory audit obligations**.
Production MLOps and LLMOps surround stochastic models with deterministic feature pipelines, progressive traffic gates, quantitative drift detectors, and distributed OpenTelemetry span observability.

---

## 1. Production ML Lifecycle: Feature Stores & Reproducible Lineage

The most prevalent silent defect in deployed tabular and ranking ML is **training-serving skew**:
computing historical training sets via batch SQL queries that subtly diverge from live microservice feature extraction—or inadvertently join post-event future state (**temporal target leakage**).

### Dual-Plane Feature Stores & Point-in-Time (`AS OF`) Joins

A production **Feature Store** (Feast, Tecton) defines feature transformations *once* and materializes them across two synchronized storage planes:

- **Offline Historical Store** (Apache Iceberg / Parquet on object storage):
  Maintains immutable append-only timestamped feature logs for historical dataset assembly, backtesting, and audit replay.
- **Online Low-Latency Store** (Redis / DynamoDB / ScyllaDB):
  Serves latest entity feature vectors within `< 5 ms p99` during real-time inference, populated from the exact same streaming pipeline (Kafka + Flink).

When building offline training data for labeled entity events $\{(e_i, t_i, y_i)\}$,
every feature view $F$ is joined via a strict **Point-in-Time (`AS OF`) Join**, selecting the most recent feature value recorded prior to the event within time-to-live window $\mathrm{TTL}_F$:

$$
t_i - \mathrm{TTL}_F \;\le\; t_{\mathrm{feature}} \;\le\; t_i
$$

### Model Registry & Immutable Artifact Lineage

Every model candidate registered in the **Model Registry** binds a signed immutable manifest:
`(git_commit_sha, container_image_digest, feature_view_version, dataset_snapshot_id, weights_sha256, offline_eval_scorecard)`.
Automated promotion gates block advancement across `Staging -> Shadow -> Canary -> Production` whenever latency, calibration, safety, or subgroup fairness regressions occur.

---

## 2. Safe Deployment & Online Traffic Allocation Patterns

| Deployment Pattern | Traffic Routing Mechanics | Live User Blast Radius | Primary Signal Validated | Optimal Production Scenario |
| :--- | :--- | :--- | :--- | :--- |
| **Shadow (Dark Launch)** | Async mirror of live requests to $f_{\mathrm{new}}$; serve only $f_{\mathrm{prod}}$ | **Zero** ($0\%$ user impact) | `p99` latency, OOM/error rates, prediction distribution parity | Validating new serving engines, quantized weights, or feature pipelines |
| **Canary Rollout** | Progressive shift: $1\% \to 5\% \to 25\% \to 100\%$ with auto-abort | Strictly bounded ($1\text{–}5\%$) | Business KPIs, guardrail blocks, user retry/escalation spikes | Standard model weight, prompt, and agent upgrades |
| **Blue-Green Cutover** | Dual warm stacks (`Blue` live, `Green` standby); atomic router flip | Instant rollback (`< 5 s`) | Full-load cluster stability without cold-cache penalties | Major embedding-model upgrades requiring full vector-index swaps |
| **Team-Draft Interleaving** | Blends ranked items from $f_A$ and $f_B$ inside one unified user slate | Shared session exposure | Direct click preference at **$10\text{–}50\times$ higher statistical power** | Search engines, RAG rerankers, recommender ranking models |
| **Multi-Armed Bandits** | Online Thompson Sampling / UCB shifts traffic dynamically to winners | Sub-linear cumulative regret | Immediate short-horizon reward (CTR, conversion, fast feedback) | Short-lived campaigns or adaptive prompt/model routing |

---

## 3. Drift Detection Mathematics & Statistical Monitoring

Factoring the joint data distribution as $P(X, Y) = P(Y \mid X) P(X) = P(X \mid Y) P(Y)$ separates production degradation into three distinct regimes:

1. **Covariate Shift ($\Delta P(X)$, with $P(Y \mid X)$ invariant)**:
   Input feature or prompt topic distributions shift (e.g., expanding into a new enterprise vertical).
   **Detectable immediately without ground-truth labels**; mitigated via importance-weighted retraining or targeted active data collection.
2. **Prior / Label Shift ($\Delta P(Y)$, with $P(X \mid Y)$ invariant)**:
   Base event prevalence shifts (e.g., holiday fraud surge).
   Skews probability calibration; fixed rapidly via Platt/prior intercept adjustment without full model re-architecture.
3. **Concept Drift ($\Delta P(Y \mid X)$ changes)**:
   The underlying input-to-outcome mapping changes (e.g., adversarial fraudster adaptation, regulatory updates, deprecated library APIs).
   Input marginals $P(X)$ may appear completely normal—requires **delayed ground-truth label joins** or **fast behavioral proxy metrics** to detect.

### Core Statistical Drift Estimators

- **Population Stability Index (PSI)**:
  Symmetric quantile-binned Kullback-Leibler (Jeffreys) divergence comparing reference bin proportions $p_i$ against live window proportions $q_i$ across $M$ deduplicated quantile buckets (stabilized by Laplace floor $\epsilon = 10^{-6}$, collapsing tied zero-inflated quantiles cleanly so degenerate empty bins never trigger false alarms):

$$
\mathrm{PSI}(p, q) = \sum_{i=1}^{M} (p_i - q_i) \ln\!\left(\frac{p_i}{q_i}\right)
$$

  *Action Thresholds*:
  - **$\mathrm{PSI} < 0.10$**: Stable distribution (no intervention).
  - **$0.10 \le \mathrm{PSI} \le 0.25$**: Moderate shift (audit upstream feature pipelines and cohort slices).
  - **$\mathrm{PSI} > 0.25$**: Severe drift (page on-call, engage fallback policy, or trigger retraining/recalibration).

- **Two-Sample Kolmogorov-Smirnov (KS) Test**:
  Non-parametric supremum CDF gap $D_{\mathrm{KS}} = \sup_x |F_{\mathrm{ref}}(x) - F_{\mathrm{cur}}(x)|$ for continuous scalar features and confidence scores without arbitrary bin sensitivity.
  Apply **Benjamini-Hochberg False Discovery Rate (FDR)** control across $d$ monitored features to prevent false-alarm fatigue.
- **Maximum Mean Discrepancy (MMD) on High-Dimensional Embeddings**:
  Essential for **unstructured text prompts, RAG queries, and images** where scalar binning fails.
  Using an RBF kernel $k(\mathbf{u}, \mathbf{v}) = \exp(-\|\mathbf{u} - \mathbf{v}\|_2^2 / 2\sigma^2)$ calibrated via the **median heuristic** $\sigma = \mathrm{median}(\|\mathbf{z}_i - \mathbf{z}_j\|_2)$ over reference vectors $\{\mathbf{x}_i\}_{i=1}^m$ and live vectors $\{\mathbf{y}_j\}_{j=1}^n$, paired with a fast Gram-matrix permutation test for exact finite-sample $p$-values:

$$
\widehat{\mathrm{MMD}}^2_u(\mathcal{P}, \mathcal{Q}) = \frac{1}{m(m-1)}\sum_{i \neq i'} k(\mathbf{x}_i, \mathbf{x}_{i'}) + \frac{1}{n(n-1)}\sum_{j \neq j'} k(\mathbf{y}_j, \mathbf{y}_{j'}) - \frac{2}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} k(\mathbf{x}_i, \mathbf{y}_j)
$$

---

## 4. LLMOps Observability, OpenTelemetry Tracing & CI Gates

```mermaid
flowchart TD
    Req["Live Traffic"] --> Proxy["Canary Router & PII Redaction Proxy"]
    Proxy --> Runtime["RAG / Agent Runtime (OpenTelemetry Spans)"]
    Runtime -->|"TTFT, TPOT, Prefix Cache Hit, Tool & Retrieval Spans"| Collector["OTel Trace Store & Unit-Economics Engine"]
    Collector --> Drift["Streaming Drift Detector (PSI / KS / Embedding MMD)"]
    Collector -->|"Stratified 3% Sample"| Judge["Async Calibrated LLM Judge + SME Review Queue"]
    Judge -->|"Curated Hard Failures"| Golden["Versioned Golden Regression Suite"]
    Golden -->|"CI Gate (pass^k & Groundedness)"| Proxy
    Drift -->|"PSI > 0.25 or SLO Breach"| Rollback["Automated Canary Rollback & Pager Alert"]
```

- **Distributed OpenTelemetry (OTel) Span Tracing**:
  Multi-step RAG and agent failures are invisible in flat HTTP status logs.
  Emit hierarchical `trace_id` trees containing typed child spans for `query_rewrite`, `hybrid_retrieval` (chunk IDs, ACL principals, RRF scores), `cross_encoder_rerank`,
  `llm_generation` (`TTFT`, `TPOT`, `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, `model_digest`), and `tool_execution`.
- **Golden LLMOps Production SLOs**:
  Track `p50`/`p95`/`p99` `TTFT` and `TPOT`, **prefix KV-cache hit rate** (sharp drops immediately diagnose dynamic system-prompt cache thrashing),
  structured-schema retry rate, zero-hit retrieval rate, and **USD per *verified successful* task**.
- **Automated CI Regression Gates & Semantic Feedback Flywheel**:
  Store prompts, chunking configs, and tool schemas in version control gated on deterministic unit contracts plus golden-set `pass^k` evaluations.
  Continuously harvest implicit behavioral signals (code-diff acceptance vs. immediate revert, regenerate clicks, human support escalations) into the golden regression dataset.

---

## 5. Responsible AI Governance & Incident Response Checklist

1. **Model Cards & Datasheets for Datasets**:
   Publish standardized governance records detailing data provenance, licensing, PII filtering, intended vs. prohibited uses,
   and **disaggregated subgroup metrics** (verifying calibration and error-rate parity across demographic, linguistic, and tenant slices).
2. **Continuous Red-Teaming, Streaming PII Redaction & Immutable Audit Logs**:
   Scrub PII/PHI and credentials via streaming NER + regex redactors *before* traces enter observability storage or fine-tuning corpora;
   persist tamper-evident compliance trails `(timestamp, actor_id, prompt_sha256, retrieved_doc_ids, tool_mutations)`.
3. **Production ML/LLM Incident Response Checklist**:
   - **[1] Detect**: Automated paging fires on `p99` latency breach, `PSI > 0.25`, guardrail block surge, or canary KPI drop.
   - **[2] Contain (`< 5 min`)**: Flip feature-flag kill switch to roll back to last-known-good artifact digest, or step down from autonomous agent mode to deterministic template / human handoff.
   - **[3] Triage**: Slice OTel spans to separate *Upstream Data/Connector Breakage* (null column, expired token) from *Model/Prompt Regression* or *Adversarial Abuse*.
   - **[4] Immunize**: Convert minimal reproducing examples from the incident into permanent CI regression tests prior to re-release.

---

## 6. Reference Implementation: PSI, Two-Sample KS & Kernel MMD Detector

```python
from __future__ import annotations

from bisect import bisect_right
import math
import random
from statistics import median
from typing import Sequence


def population_stability_index(
    reference: Sequence[float],
    current: Sequence[float],
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Tie-safe quantile-binned Population Stability Index across M deduplicated bins."""
    if len(reference) < bins or len(current) == 0:
        raise ValueError("Reference must contain at least `bins` items and current must be non-empty.")
    ref_sorted = sorted(reference)
    n_ref, n_cur = len(ref_sorted), len(current)
    unique_vals = sorted(set(ref_sorted))

    if len(unique_vals) == 1:
        v0 = unique_vals[0]
        cur_match = sum(1 for x in current if x == v0)
        if cur_match == n_cur:
            return 0.0
        p0, p1 = 1.0 - eps, eps
        q0 = max(cur_match / n_cur, eps)
        q1 = max((n_cur - cur_match) / n_cur, eps)
        return (p0 - q0) * math.log(p0 / q0) + (p1 - q1) * math.log(p1 / q1)

    if len(unique_vals) == 2:
        # Explicit 2-value midpoint split prevents binary/skewed {0, 1} cutpoints from collapsing
        cutpoints = [0.5 * (unique_vals[0] + unique_vals[1])]
    else:
        raw_cutpoints = [ref_sorted[int(n_ref * m / bins)] for m in range(1, bins)]
        # Deduplicate tied quantiles and drop cutpoints equal to min(reference) so bin 0 (< c_0) is non-empty
        cutpoints = sorted({c for c in raw_cutpoints if c > unique_vals[0]})
        if not cutpoints:
            cutpoints = [0.5 * (unique_vals[0] + unique_vals[1])]

    n_eff_bins = len(cutpoints) + 1

    def _histogram(samples: Sequence[float]) -> list[int]:
        hist = [0] * n_eff_bins
        for x in samples:
            hist[bisect_right(cutpoints, x)] += 1
        return hist

    ref_hist = _histogram(ref_sorted)
    cur_hist = _histogram(current)
    psi_total = 0.0
    for r_cnt, c_cnt in zip(ref_hist, cur_hist):
        p = max(r_cnt / n_ref, eps)
        q = max(c_cnt / n_cur, eps)
        psi_total += (p - q) * math.log(p / q)
    return psi_total


def ks_two_sample(reference: Sequence[float], current: Sequence[float]) -> tuple[float, float]:
    """Computes exact two-sample Kolmogorov-Smirnov D statistic and asymptotic p-value."""
    a, b = sorted(reference), sorted(current)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        raise ValueError("Both distributions must be non-empty.")

    ia = ib = 0
    d_stat = 0.0
    while ia < na and ib < nb:
        pivot = a[ia] if a[ia] <= b[ib] else b[ib]
        while ia < na and a[ia] == pivot:
            ia += 1
        while ib < nb and b[ib] == pivot:
            ib += 1
        d_stat = max(d_stat, abs(ia / na - ib / nb))

    n_eff = math.sqrt((na * nb) / (na + nb))
    lam = (n_eff + 0.12 + 0.11 / n_eff) * d_stat
    if lam < 0.15:
        return d_stat, 1.0
    p_value = min(
        1.0,
        max(0.0, 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2)) for k in range(1, 30))),
    )
    return d_stat, p_value


def embedding_rbf_mmd2(
    ref_vecs: Sequence[Sequence[float]],
    cur_vecs: Sequence[Sequence[float]],
    sigma: float | None = None,
    n_perm: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Unbiased RBF-kernel MMD^2 with median-heuristic bandwidth and Gram-matrix permutation p-value."""
    m, n = len(ref_vecs), len(cur_vecs)
    if m < 2 or n < 2:
        raise ValueError("At least 2 vectors per window required for unbiased MMD^2.")

    pooled = list(ref_vecs) + list(cur_vecs)
    total = m + n
    sq_dists = [[0.0] * total for _ in range(total)]
    pairwise_l2: list[float] = []
    for i in range(total):
        zi = pooled[i]
        for j in range(i + 1, total):
            d2 = sum((a - b) ** 2 for a, b in zip(zi, pooled[j]))
            sq_dists[i][j] = sq_dists[j][i] = d2
            if d2 > 0.0:
                pairwise_l2.append(math.sqrt(d2))

    if sigma is None:
        med = median(pairwise_l2) if pairwise_l2 else 1.0
        sigma = med if med > 1e-12 else 1.0
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)

    # Zero-diagonal off-diagonal RBF Gram matrix allows O(N^2) permutation reuse via total_sum invariance
    gram = [[0.0] * total for _ in range(total)]
    total_off_diag = 0.0
    for i in range(total):
        for j in range(i + 1, total):
            k_val = math.exp(-inv_2sig2 * sq_dists[i][j])
            gram[i][j] = gram[j][i] = k_val
            total_off_diag += 2.0 * k_val

    def _mmd2_from_partition(indices: list[int]) -> float:
        ref_idx, cur_idx = indices[:m], indices[m:]
        s_xx = sum(gram[i][j] for i in ref_idx for j in ref_idx)
        s_yy = sum(gram[i][j] for i in cur_idx for j in cur_idx)
        s_xy = 0.5 * (total_off_diag - s_xx - s_yy)
        return s_xx / (m * (m - 1)) + s_yy / (n * (n - 1)) - 2.0 * s_xy / (m * n)

    base_order = list(range(total))
    mmd2_obs = _mmd2_from_partition(base_order)

    rng = random.Random(seed)
    perm_order = base_order[:]
    exceed_count = 1  # Phipson-Smyth +1 continuity correction
    for _ in range(n_perm):
        rng.shuffle(perm_order)
        if _mmd2_from_partition(perm_order) >= mmd2_obs:
            exceed_count += 1

    return mmd2_obs, exceed_count / (n_perm + 1)
```

---

**Previous:** [Chapter 6.2: Multimodal Foundation Models — VLMs, Speech, VLA & World Models](./02-multimodal-foundation-models-voice-vla-and-world-models.md) | **Part Index:** [Part VI Overview](./README.md) | **Next:** [Part VII: Quick Reference & Companion Lab Map](../07-reference/README.md)
