# Chapter 22: Production MLOps, LLMOps Observability, Drift Detection, and End-to-End System Design

Most machine learning failures happen *after* model training concludes.
Offline validation scorecards measure stationary historical snapshots under clean laboratory assumptions; once exposed to live traffic, predictive and generative systems confront **point-in-time training-serving skew**, **silent covariate and embedding drift**, **upstream schema mutations**, **adversarial prompt injection**, and **conflicting latency, unit-cost, and safety SLOs**.
A well-regularized GBDT or RLVR-aligned Transformer is at most twenty percent of a deployed intelligent system—the remaining eighty percent consists of deterministic data contracts, progressive traffic gates, calibrated statistical monitors, distributed span observability, and fail-closed containment boundaries.

As the capstone chapter of this book, Chapter 22 develops the mathematical and operational foundations of **MLOps and LLMOps**—dual-plane Feature Stores with cold-start-safe `ASOF LEFT JOIN` invariants, progressive Canary and Interleaving rollouts, tie-safe `PSI`, `KS`, and Gram-permutation `MMD` drift detectors, OpenTelemetry trajectory tracing, and Responsible AI incident response—before uniting every concept from Chapters 1 through 21 inside **four complete end-to-end production system design blueprints**.

## 22.1 Dual-Plane Feature Stores, Cold-Start-Safe `ASOF` Joins, and Progressive Rollouts

The single most destructive silent defect in tabular, ranking, and fraud ML is **training-serving skew**: assembling historical training tables with batch SQL queries whose semantics diverge subtly from live microservice feature extraction, or joining post-event future state into historical examples (**temporal target leakage**, Chapter 3).

### Dual-Plane Storage and Cold-Start-Safe `ASOF LEFT JOIN` Invariants

A production **Feature Store** (Feast, Tecton) authors streaming and batch transformations *once* (e.g., stateful Kafka $\to$ Flink sliding windows) and materializes them identically across two storage planes:

- **Offline Historical Plane** (Apache Iceberg or Parquet on object storage): Retains immutable, append-only timestamped feature logs for point-in-time dataset assembly, backtesting, and regulatory replay.
- **Online Serving Plane** (Redis Cluster, ScyllaDB, or DynamoDB): Serves the latest feature vector per entity key within `< 5 ms p99` during synchronous inference.

When constructing an offline training matrix for spine events $\{(e_i, t_i, y_i)\}$, every feature view $F$ must obey the strict **Point-in-Time (`AS OF`) inequality** $t_i - \mathrm{TTL}_F \le t_{\mathrm{feature}} \le t_i$.
Crucially, time-to-live (`TTL`) expiration must be evaluated **inside `SELECT CASE WHEN`** on an `ASOF LEFT JOIN`—never inside an outer `WHERE` predicate, which silently drops $100\%$ of cold-start entities (`f.feature_ts IS NULL`), as expressed below in **Snowflake SQL** syntax (whereas DuckDB places the temporal inequality directly inside `ON e.device_id = f.device_id AND e.event_ts >= f.feature_ts` rather than `MATCH_CONDITION`):

```sql
SELECT
  e.txn_id,
  e.amount_usd,
  e.is_chargeback_90d,
  CASE
    WHEN f.feature_ts >= e.event_ts - INTERVAL '24 HOURS' THEN COALESCE(f.cards_per_device_1h, 0)
    ELSE 0
  END AS cards_per_device_1h,
  CASE
    WHEN f.feature_ts >= e.event_ts - INTERVAL '24 HOURS' THEN COALESCE(f.failed_cvv_5m, 0)
    ELSE 0
  END AS failed_cvv_5m,
  CASE
    WHEN f.feature_ts IS NULL OR f.feature_ts < e.event_ts - INTERVAL '24 HOURS' THEN 1
    ELSE 0
  END AS is_cold_start_device_24h
FROM spine_transactions AS e
ASOF LEFT JOIN device_velocity_features AS f
  MATCH_CONDITION (e.event_ts >= f.feature_ts)
  ON e.device_id = f.device_id;
```

Every trained candidate promoted into the **Model Registry** binds an immutable signed manifest `(git_commit_sha, container_image_digest, feature_view_version, dataset_snapshot_id, weights_sha256, offline_eval_scorecard)` advancing across progressive online traffic gates:

| Rollout Pattern | Traffic Routing Mechanics | Live Blast Radius | Primary Signal Validated | Optimal Production Scenario |
| :--- | :--- | :--- | :--- | :--- |
| **Shadow (Dark Launch)** | Async mirror of live traffic to $f_{\mathrm{new}}$; return only $f_{\mathrm{prod}}$ | **Zero** ($0\%$ user impact) | `p99` latency, OOM rates, score parity | New serving runtimes, quantized weights, or feature migrations |
| **Canary Rollout** | Progressive ramp $1\% \to 5\% \to 25\% \to 100\%$ with auto-abort | Bounded ($1\text{–}5\%$) | Conversion KPIs, guardrail blocks, retries | Standard weight, system-prompt, and agent upgrades |
| **Blue-Green Cutover** | Dual warm stacks (`Blue` live, `Green` standby); atomic router flip | Instant rollback (`< 5 s`) | Full-cluster load without cold-cache stalls | Embedding-model upgrades requiring complete ANN index swaps |
| **Team-Draft Interleaving** | Interleaves ranked items from $f_A$ and $f_B$ inside one slate | Shared session slate | Click preference at **$10\text{–}50\times$ power** | Search rankers, RAG Cross-Encoders, recommender feeds |
| **Multi-Armed Bandits** | Online Thompson Sampling / UCB shifts traffic toward winners | Sub-linear regret | Immediate short-horizon reward (CTR) | Short-lived campaigns or adaptive model-tier routing |

## 22.2 Drift Detection Mathematics, OpenTelemetry LLMOps, and Governance

Factoring the joint data distribution as $P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$ distinguishes three operational failure regimes:

1. **Covariate Shift ($\Delta P(X)$ with $P(Y \mid X)$ invariant):** Input feature or prompt topic distributions shift (e.g., onboarding a new geographic market). **Detectable immediately without ground-truth labels**; addressed via importance-weighted retraining or targeted active data curation.
2. **Prior / Label Shift ($\Delta P(Y)$ with $P(X \mid Y)$ invariant):** Base event rates surge (e.g., Black Friday checkout volume or seasonal fraud). Skews probability calibration while leaving rank order intact; cured within minutes via **Platt / log-odds intercept adjustment** (Chapter 7) without refitting trees or neural weights.
3. **Concept Drift ($\Delta P(Y \mid X)$ shifts):** The true conditional mapping changes (adversarial fraud adaptation, statutory tax changes, deprecated SDKs). Input marginals $P(X)$ can appear completely stationary; detection requires **delayed ground-truth label joins** or fast **implicit behavioral proxies** (user code-diff reverts, search reformulations, human support escalations).

### Statistical Drift Estimators: Tie-Safe `PSI`, `KS` + BH-FDR, and Permutation `MMD`

- **Population Stability Index (`PSI`):** Symmetric quantile-binned Jeffreys KL divergence comparing reference bin proportions $p_i$ against live window proportions $q_i$ across $M$ deduplicated reference quantile buckets (stabilized by Laplace floor $\epsilon = 10^{-6}$, collapsing tied zero-inflated quantiles so degenerate empty bins never trigger false alarms):

$$
\mathrm{PSI}(p, q) = \sum_{i=1}^{M} (p_i - q_i) \ln\!\left(\frac{p_i}{q_i}\right)
$$

  Operational thresholds follow **`PSI < 0.10`** (stable), **`0.10 <= PSI <= 0.25`** (moderate shift—audit upstream feature pipelines and cohort slices), and **`PSI > 0.25`** (severe drift—page on-call, engage deterministic fallback or canary rollback, and trigger retraining).
- **Two-Sample Kolmogorov-Smirnov (`KS`) Test with BH-FDR:** Evaluates the parameter-free empirical CDF supremum gap $D_{\mathrm{KS}} = \sup_x |F_{\mathrm{ref}}(x) - F_{\mathrm{cur}}(x)|$ on continuous scalar features and calibrated confidence scores, paired with **Benjamini-Hochberg False Discovery Rate (`FDR`)** control (Chapter 2) across all $d$ monitored features so random multiple-testing fluctuations do not induce alert fatigue.
- **Unbiased RBF-Kernel Maximum Mean Discrepancy (`MMD`) on Embeddings:** Essential for unstructured LLM prompts, RAG queries, and multimodal inputs where scalar binning fails. Over reference embeddings $\{\mathbf{x}_i\}_{i=1}^m$ and live window embeddings $\{\mathbf{y}_j\}_{j=1}^n$ using RBF kernel $k(\mathbf{u}, \mathbf{v}) = \exp(-\|\mathbf{u} - \mathbf{v}\|_2^2 / 2\sigma^2)$ with **median-heuristic bandwidth** $\sigma = \mathrm{median}(\|\mathbf{z}_i - \mathbf{z}_j\|_2)$, the unbiased U-statistic is evaluated alongside a fast Gram-matrix permutation $p$-value:

$$
\widehat{\mathrm{MMD}}^2_u(\mathcal{P}, \mathcal{Q}) = \frac{1}{m(m-1)}\sum_{i \neq i'} k(\mathbf{x}_i, \mathbf{x}_{i'}) + \frac{1}{n(n-1)}\sum_{j \neq j'} k(\mathbf{y}_j, \mathbf{y}_{j'}) - \frac{2}{mn}\sum_{i=1}^{m}\sum_{j=1}^{n} k(\mathbf{x}_i, \mathbf{y}_j)
$$

### Listing 22.1 — Tie-Safe Population Stability Index, Two-Sample `KS`, and Gram-Permutation RBF `MMD^2`

```python
# Listing 22.1: Tie-safe Population Stability Index, two-sample KS, and Gram-permutation RBF MMD^2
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
        q0, q1 = max(cur_match / n_cur, eps), max((n_cur - cur_match) / n_cur, eps)
        return (p0 - q0) * math.log(p0 / q0) + (p1 - q1) * math.log(p1 / q1)

    if len(unique_vals) == 2:
        cutpoints = [0.5 * (unique_vals[0] + unique_vals[1])]
    else:
        raw_cutpoints = [ref_sorted[int(n_ref * m / bins)] for m in range(1, bins)]
        cutpoints = sorted({c for c in raw_cutpoints if c > unique_vals[0]})
        if not cutpoints:
            cutpoints = [0.5 * (unique_vals[0] + unique_vals[1])]

    n_eff_bins = len(cutpoints) + 1
    ref_hist, cur_hist = [0] * n_eff_bins, [0] * n_eff_bins
    for x in ref_sorted:
        ref_hist[bisect_right(cutpoints, x)] += 1
    for x in current:
        cur_hist[bisect_right(cutpoints, x)] += 1

    psi_total = 0.0
    for r_cnt, c_cnt in zip(ref_hist, cur_hist):
        p, q = max(r_cnt / n_ref, eps), max(c_cnt / n_cur, eps)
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
    p_val = min(1.0, max(0.0, 2.0 * sum(((-1) ** (k - 1)) * math.exp(-2.0 * (k**2) * (lam**2)) for k in range(1, 30))))
    return d_stat, p_val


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


if __name__ == "__main__":
    psi_val = population_stability_index([0.0] * 92 + [1.0] * 8, [0.0] * 72 + [1.0] * 28)
    assert round(psi_val, 4) == 0.2996
    d_ks, p_ks = ks_two_sample([0.1, 0.2, 0.3, 0.4], [0.6, 0.7, 0.8, 0.9])
    assert d_ks == 1.0 and p_ks < 0.05
    mmd2, p_mmd = embedding_rbf_mmd2([[0.0, 0.0]] * 8, [[3.0, 3.0]] * 8, sigma=1.0, n_perm=50)
    assert mmd2 > 0.5 and p_mmd < 0.05
```

### OpenTelemetry LLMOps Tracing, Model Cards, and `< 5 min` Incident Response

Multi-turn RAG and agent failures never surface in HTTP `200 OK` logs.
Production LLMOps runtimes emit hierarchical **OpenTelemetry (`OTel`)** `trace_id` span trees capturing `query_rewrite`, `hybrid_retrieval` (chunk IDs, ACL principals, `RRF` scores), `cross_encoder_rerank`, `llm_generation` (`TTFT`, `TPOT`, `prompt_tokens`, `cached_prefix_tokens`, `completion_tokens`, `model_digest`), and `tool_execution`.
Dashboards alert immediately on **prefix KV-cache hit-rate drops** (diagnosing dynamic timestamp injections thrashing `RadixAttention`, Chapter 16), structured-schema retry spikes, zero-hit retrieval rates, and **USD per *verified successful* task**, while a stratified $3\%$ trace sample feeds calibrated async LLM Judges (Chapter 19) that harvest hard failures into nightly `pass^k` CI regression suites.

Responsible AI governance mandates streaming NER + regex **PII/PHI and secret redaction** *prior* to trace persistence, tamper-evident audit logs `(timestamp, actor_id, prompt_sha256, retrieved_doc_ids, tool_mutations)`, and standardized **Model Cards & Datasheets** reporting disaggregated calibration and error-rate slices across demographic and tenant subgroups (Chapter 7).
When drift (`PSI > 0.25`, `MMD` $p < 0.001$) or safety alerts fire, on-call response follows a strict four-stage protocol: **[1] Detect** (automated SLO/drift paging) $\to$ **[2] Contain in `< 5 min`** (atomic feature-flag rollback to last-known-good digest or step-down from autonomous agent to deterministic template / human handoff) $\to$ **[3] Triage** (slicing OTel spans to separate upstream connector breakage from model regression or adversarial abuse) $\to$ **[4] Immunize** (promoting minimal failure reproducers into permanent CI gates).

## 22.3 Four End-to-End Production System Design Case Studies

| Production Blueprint | Latency & Throughput SLO | Model & Retrieval Cascade | Non-Negotiable Correctness / Safety Invariant |
| :--- | :--- | :--- | :--- |
| **1. Payment Fraud Detection** | `p99 < 45 ms` at `15,000 QPS` | Isotonic C++ GBDT + Async Seq/GNN | Cold-start-safe `ASOF` joins; `< 0.5%` legitimate `GMV` false declines |
| **2. `50M`-Item Recommender** | `p99 < 80 ms` at `50,000 QPS` | Two-Tower HNSW $\to$ DCNv2 $\to$ MMR | $\ln Q(i)$ popularity & position debiasing; `< 60 s` session freshness |
| **3. Enterprise Hybrid RAG** | `TTFT p95 < 900 ms`; `>= 97%` faithfulness | BM25 + HNSW $\to$ RRF $\to$ Cross-Encoder | **`0.00%` cross-tenant ACL bleed** + two-tier streaming NLI verification |
| **4. Sandboxed Agent Platform** | `pass^5 >= 85%`; `<= \$0.50` / task | Prefix-Cached Lead + Lazy MCP + MicroVMs | Severing the **Lethal Trifecta** via Dual-LLM taint gates & HITL approvals |

### Case Study 1: Sub-50ms Real-Time Payment Fraud Detection

```mermaid
flowchart LR
    Txn["Checkout Event (15k QPS)"] --> Svc["Auth Service (< 45ms p99)"]
    Kafka["Kafka Stream"] --> Flink["Flink Sliding-Window Counters"]
    Flink --> Redis["Online Redis (< 4ms)"]
    Flink --> Iceberg["Offline Iceberg (ASOF LEFT JOIN)"]
    Redis --> Svc --> GBDT["Isotonic C++ GBDT (< 6ms)"]
    GBDT -->|"Clear / High Risk"| Act["Approve / Step-Up 3DS / Decline"]
    GBDT -->|"Grey-Zone (Async)"| GNN["Sequence Transformer + GNN Ring Freeze"]
```

- **Latency Budget (`p99 < 45 ms` at `15,000 QPS`):** `5 ms` TLS gateway + `4 ms` Redis pipeline read + `6 ms` `treelite`-compiled C++ LightGBM/XGBoost across $250+$ velocity/device features (Chapter 5) + `5 ms` Isotonic calibration (`ECE < 0.01`, Chapter 7) and policy rules + `25 ms` network headroom.
- **Expected-Loss Decisioning & Reject Inference:** Thresholds compare calibrated expected chargeback loss $\hat{p}_{\mathrm{cal}} \cdot \text{Amount}$ against customer friction cost (`< 0.5%` legitimate `GMV` false declines), routing grey-zone events to an asynchronous Event-Sequence Transformer + Heterogeneous GNN (Chapter 11) that freezes mule rings within seconds. Delayed $30\text{–}90\text{ day}$ chargebacks and hard-decline label censoring are mitigated by blending immediate stolen-card/3DS failure proxies with a capped **`0.5%` low-ticket randomized exploration holdout** reweighted via Inverse Propensity Scoring (`IPS`, Chapter 3). Redis brownouts trigger circuit-breaker fallback to a `< 3 ms` payload-only GBDT, while holiday base-rate surges apply daily Platt intercept shifts.

### Case Study 2: Two-Stage `50M`-Item Recommender and Ranking System

```mermaid
flowchart LR
    Req["User + Live Clicks"] --> S1["Stage 1 (< 15ms): Two-Tower HNSW + Co-Click I2I + 5% Bandit (50M -> 1,000)"]
    S1 --> S2["Stage 2 (< 35ms): Multi-Task DCNv2 + Position-Bias Tower (1,000 -> 50)"]
    S2 --> S3["Stage 3 (< 5ms): MMR / DPP Diversity & Creator Caps (50 -> 20)"]
    S3 --> Feed["Served Slate + Propensity Log"]
```

- **Latency Budget (`p99 < 80 ms` at `50,000 QPS`, `< 60 s` Freshness):** `15 ms` parallel Stage-1 candidate generation (`50M -> 1,000`) + `12 ms` online feature hydration + `35 ms` GPU multi-task heavy ranker (`1,000 -> 50`) + `5 ms` diversity re-ranking (`50 -> 20`) + `13 ms` transport margin.
- **Debiased Retrieval & Multi-Task Utility:** Stage-1 Two-Tower bi-encoders subtract log batch-sampling probability ($\mathrm{logit}_{u,i} = \langle \mathbf{u}, \mathbf{v}_i \rangle / \tau - \ln Q(i)$) during `InfoNCE` training so popular head items are not over-penalized, merging `HNSW` hits with real-time item-to-item co-clicks and a $5\%$ multimodal cold-start bandit quota. Stage-2 `DCNv2` predicts calibrated $\hat{p}_{\mathrm{click}}, \mathbb{E}[\mathrm{dwell}], \hat{p}_{\mathrm{share}}, \hat{p}_{\mathrm{dislike}}$ alongside a shallow **Position-Bias Tower** (pinned to `position = 1` at inference), ranking items by $\mathrm{Utility}(u,i) = w_{\mathrm{click}}\hat{p}_{\mathrm{click}} + w_{\mathrm{dwell}}\ln(1 + \mathbb{E}[\mathrm{dwell}]) + w_{\mathrm{share}}\hat{p}_{\mathrm{share}} - w_{\mathrm{neg}}\hat{p}_{\mathrm{dislike}}$ before Stage-3 Maximal Marginal Relevance (`MMR`) diversification and online **Team-Draft Interleaving** evaluation.

### Case Study 3: `< 900 ms TTFT` Zero-Bleed Enterprise Citation-Grounded Hybrid RAG

```mermaid
flowchart LR
    Ask["Query + Signed JWT"] --> ACL["SID Expansion + Mandatory Pre-Filter (15ms)"]
    ACL --> Hyb["Contextual BM25 + Dense HNSW -> RRF Top-60 (65ms)"]
    Hyb --> CE["FP16 Cross-Encoder + Fast Abstain Gate (45ms)"]
    CE -->|"max_score < tau"| Abs["Safe Abstention (< 150ms)"]
    CE -->|"Top-8 Chunks"| LLM["Streaming LLM (TTFT p95 < 900ms)"] --> NLI["Async Sentence-Streaming NLI Verifier (< 25ms)"]
```

- **Security & Latency Budget (`0.00%` ACL Bleed, `TTFT p95 < 900 ms`, `>= 97%` Faithfulness):** Layout-aware ingestion preserves Markdown tables intact and prepends hierarchy headers (`[Doc | Effective Date | Section]`) before indexing chunks with security-principal `SID`s. At query time: `15 ms` JWT `SID` expansion $\to$ `65 ms` **mandatory pre-retrieval ACL-filtered** `BM25` + `HNSW` traversal fused via indicator-guarded Reciprocal Rank Fusion $\mathrm{RRF}(d) = \frac{\mathbb{I}[d \in \mathcal{R}_{\mathrm{BM25}}]}{60 + \mathrm{rank}_{\mathrm{BM25}}(d)} + \frac{\mathbb{I}[d \in \mathcal{R}_{\mathrm{Dense}}]}{60 + \mathrm{rank}_{\mathrm{Dense}}(d)}$ (Chapter 15) $\to$ `45 ms` `FP16` Cross-Encoder scoring `Top-60 -> Top-8` $\to$ `700 ms` LLM prefill + `75 ms` margin.
- **Two-Tier Non-Blocking Verification:** Buffering an entire response behind post-hoc NLI would add $3\text{–}6\text{ s}$ to `TTFT`. Instead, Tier 1 triggers **immediate `< 150 ms` abstention** whenever $\max_d s_{\mathrm{CE}}(q, d) < \tau_{\mathrm{abstain}}$ (skipping LLM compute entirely), while Tier 2 streams tokens immediately after prefill and runs an asynchronous `< 25 ms` NLI entailment check at each emitted `[chunk_id]` sentence boundary, retracting unentailed claims mid-stream.

### Case Study 4: Fail-Closed Sandboxed Multi-Agent Platform

```mermaid
flowchart LR
    Brief["Task Brief / CI Trigger"] --> Lead["Prefix-Cached Orchestrator (> 90% Radix KV Reuse)"]
    Lead <-->|"Lazy Schema Hydration"| MCP["Namespaced MCP Gateway + Cost/Taint Firewall"]
    Lead -->|"Scoped Briefs"| Sub["Ephemeral Subagents (Git Worktree Firecracker MicroVMs)"]
    Sub <-->|"R <= 3 Verified Retries"| Gate["Deterministic LSP + Pytest + Out-of-Band HITL UI"]
```

- **Reliability & Cost Budget (`pass^5 >= 85%`, `<= \$0.50` / Task):** Freezing system instructions and a compact `MCP` capability directory at message index `0` sustains `> 90%` `RadixAttention` KV reuse (Chapters 16–18), hydrating full JSON Schemas lazily. Parallel subagents run in copy-on-write `git worktree` `Firecracker`/`gVisor` microVMs (default-deny egress), iterating up to $R = 3$ turns against clean-`HEAD`-verified `LSP` and `pytest` suites with `(tool, args_sha256)` loop circuit breakers.
- **Severing the Lethal Trifecta (Chapter 19):** Untrusted issue/web text is parsed exclusively by a tool-less **Quarantined Reader** tagged `TAINTED_EXTERNAL`; a deterministic pre-execution **Policy Firewall** blocks unregistered tools, halts tasks exceeding `\$0.50`, rejects any `TAINTED_EXTERNAL` dataflow reaching guarded sinks (`git__push.remote`, `http__post.url`, `mail__send.to`), strips external Markdown images via CSP, and requires out-of-band **HITL UI confirmation** before irreversible mutations.

> **Production Postmortem — Outer WHERE Filters on ASOF Joins Dropping 100% of Cold-Start Fraudsters:**
> During a quarterly retraining of a payment fraud GBDT, an engineer appended `WHERE f.feature_ts >= e.event_ts - INTERVAL '24 HOURS'` beneath an `ASOF LEFT JOIN` on `device_velocity_features` to expire stale velocity counters.
> Because SQL evaluates outer `WHERE` predicates *after* join materialization, every transaction from a brand-new burner device (`f.feature_ts IS NULL`) or a device inactive for over $24$ hours evaluated to `NULL` / `FALSE` and was silently deleted from the training table.
> Offline out-of-time `PR-AUC` rose by $+4.2$ points because the surviving dataset contained only repeat returning customers, passing automated model-comparison gates; within six hours of canary promotion to $25\%$, organized credential-stuffing rings rotating fresh device fingerprints bypassed detection completely because the GBDT had never observed cold-start feature patterns during split construction.
> Moving `TTL` expiration strictly inside `SELECT CASE WHEN` alongside an explicit `is_cold_start_device_24h` flag (Section 22.1) and asserting exact `COUNT(*)` row-preservation equality between spine events and joined training matrices in CI permanently prevented recurrence.

## Key Engineering Takeaways

1. **Eliminate Training-Serving Skew at the Storage Architecture Layer:** Author streaming transformations once into dual-plane Feature Stores and assemble training matrices via row-preserving `ASOF LEFT JOIN` queries that apply `TTL` windows inside `SELECT CASE WHEN`.
2. **Match Drift Estimators to Modality Geometry and Multiple-Testing Scale:** Pair deduplicated tie-safe `PSI` and BH-FDR-controlled `KS` tests on tabular features and calibrated probabilities with median-heuristic Gram-permutation `MMD` on high-dimensional prompt and retrieval embeddings.
3. **Architect Systems Around Non-Negotiable End-to-End Invariants:** First-principles mathematics (Chapters 1–11), hardware-aware model and serving internals (Chapters 12–16), verifiable agent containment (Chapters 17–19), and continuous multimodal flows (Chapters 20–21) converge only when partitioned across explicit millisecond budgets, pre-retrieval security boundaries, and `< 5 min` automated rollback loops.

## Exercises

**Exercise 22.1 (Cold-Start Selection Bias Under Broken `ASOF` `WHERE` Clauses and Tie-Safe `PSI`):**
(a) Live checkout traffic comprises $85\%$ returning devices (`f.feature_ts` within $24\text{ h}$, base fraud rate $0.4\%$) and $15\%$ first-time cold-start devices (`f.feature_ts IS NULL`, base fraud rate $6.0\%$). Compute the true overall fraud base rate, the percentage of all fraudulent transactions silently deleted from the offline training dataset when an outer `WHERE f.feature_ts >= e.event_ts - INTERVAL '24 HOURS'` filter is applied after `ASOF LEFT JOIN`, and the distorted training fraud base rate.
(b) A zero-inflated counter (`failed_cvv_5m`) exhibits $92\%$ zeros and $8\%$ positive counts in the reference window, shifting during a card-testing attack to $72\%$ zeros and $28\%$ positive counts. Explain why naive $10$-decile splitting without tie deduplication produces degenerate empty bins, calculate the exact 2-bin tie-safe `PSI`, and state the required operational response.

**Exercise 22.2 (Gram-Matrix Permutation Scaling in Embedding `MMD` and Multi-Feature BH-FDR Control):**
(a) Given $m = 500$ reference prompt embeddings and $n = 500$ live prompt embeddings in $\mathbb{R}^{1024}$ evaluated across $B_{\mathrm{perm}} = 1{,}000$ permutations, compare the total floating-point operations of recomputing $d$-dimensional Euclidean distances on every shuffle against precomputing the $(m + n) \times (m + n)$ zero-diagonal RBF Gram matrix once and reusing $S_{xy} = \frac{1}{2}(S_{\mathrm{total}} - S_{xx} - S_{yy})$ (Listing 22.1).
(b) A nightly monitoring pipeline runs independent two-sample `KS` tests at unadjusted $\alpha = 0.05$ across $d = 200$ healthy stationary features. Compute the expected number of false-positive alerts per night and the probability $1 - (1 - \alpha)^d$ of at least one false alarm, then explain how Benjamini-Hochberg `FDR` control at $q = 0.05$ restores actionable paging.

**Exercise 22.3 (End-to-End Latency Budgeting: Two-Tier Streaming RAG Verification vs. Synchronous Blocking):**
An enterprise Hybrid RAG assistant enforces `TTFT p95 < 900 ms` and `>= 97%` claim faithfulness. Stage `p95` latencies are: `15 ms` JWT `SID` expansion, `65 ms` pre-filtered `BM25` + `HNSW` retrieval, `45 ms` `FP16` Cross-Encoder reranking, `700 ms` LLM prefill, `18 ms/token` decode (`TPOT`) across a $160$-token ($8$-sentence) answer, `25 ms` per-sentence NLI verification, and `75 ms` streaming gateway/network overhead (`20 ms` round-trip for short non-streamed abstention replies).
(a) Compute `p95 TTFT` and end-to-end completion latency under a naive post-generation full-answer NLI gate (evaluating all $8$ sentences sequentially before releasing the first token) versus the two-tier architecture (pre-generation Cross-Encoder abstention gate + asynchronous sentence-chunked streaming NLI).
(b) When $18\%$ of user queries have no authorized supporting evidence ($\max_d s_{\mathrm{CE}}(q, d) < \tau_{\mathrm{abstain}}$), compute the exact response latency for abstained queries and the percentage of total LLM GPU prefill-and-decode time saved across live traffic.
