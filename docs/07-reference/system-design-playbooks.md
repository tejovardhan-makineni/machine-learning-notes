# Reference 7.2: End-to-End ML & GenAI System Design Playbooks

Production machine learning architecture reviews rarely hinge on isolated layer equations;
they succeed or fail on **end-to-end systems integration**—partitioning latency budgets across multi-stage cascades,
eliminating temporal leakage with point-in-time feature joins, enforcing hard security and ACL invariants, and closing delayed or biased feedback loops.

| Blueprint | Latency & Throughput SLO | Primary Model Cascade | Non-Negotiable Correctness / Safety Invariant |
| :--- | :--- | :--- | :--- |
| **1. Real-Time Fraud Detection** | `p99 < 45 ms` at `15,000 QPS` | Calibrated C++ GBDT + Async Sequence/GNN | Point-in-time `AS OF` joins; `< 0.5%` legitimate GMV false declines |
| **2. Two-Stage Recommender** | `p99 < 80 ms` at `50,000 QPS` (`50M` items) | Two-Tower HNSW ANN $\to$ Multi-Task DCNv2 $\to$ MMR | Popularity & position debiasing; `< 60 s` intra-session freshness |
| **3. Enterprise Hybrid RAG** | `TTFT p95 < 900 ms`; `>= 97%` faithfulness | Contextual BM25 + Dense HNSW $\to$ RRF $\to$ Cross-Encoder | **`0.00%` cross-tenant ACL bleed** via pre-retrieval principal filtering |
| **4. Sandboxed Agent Platform** | `pass^5 >= 85%`; `<= USD 0.50` / task | Prefix-Cached Orchestrator + Lazy MCP + Worktrees | Severing the **Lethal Trifecta** via Dual-LLM taint gates & microVMs |

---

## Playbook 1: Sub-50ms Real-Time Fraud & Abuse Detection

### 1. Functional Requirements, SLOs & Millisecond Budget

- **Latency & Scale**: Authorize or block payment checkouts synchronously inside **`p99 < 45 ms`** at **`15,000 QPS`** peak load
  (`5 ms` TLS/gateway + `4 ms` Redis feature read + `6 ms` treelite C++ GBDT + `5 ms` calibration/policy + `25 ms` network margin).
- **Business Precision Constraint**: Hold false-decline rate **`< 0.5%` of legitimate Gross Merchandise Volume (`GMV`)** while maximizing dollar-weighted fraud recall.
- **High Availability**: `99.99%` uptime with tiered graceful degradation (step-up 3DS/2FA challenge on medium-high tickets; velocity-capped fail-open on low tickets).

### 2. Reference Architecture

```mermaid
flowchart LR
    Txn["Payment Checkout Event"] --> Svc["Auth Scoring Service (< 45ms p99)"]
    Kafka["Kafka Transaction Stream"] --> Flink["Flink Sliding-Window Velocity & Graph Counters"]
    Flink --> Redis["Online Feature Store (Redis Cluster < 4ms)"]
    Flink --> Iceberg["Offline Feature Store (Apache Iceberg AS OF)"]
    Redis --> Svc
    Svc --> GBDT["Isotonic-Calibrated GBDT (< 6ms C++)"]
    GBDT -->|"Clear Pass / High Risk"| Action["Approve / Step-Up 3DS / Decline"]
    GBDT -->|"Grey-Zone Risk (Async)"| Deep["Event-Sequence Transformer + GNN + Analyst Queue"]
    Action -->|"0.5% Exploration Holdout + 30-90d Chargebacks"| Iceberg
```

### 3. Data, Model & Delayed-Label Pipeline

- **Streaming Point-in-Time Features**:
  Stateful Flink operators maintain sliding-window counters (`failed_cvv_5m`, `distinct_cards_per_device_1h`, `amount_zscore_user_90d`, IP-to-billing geodesic velocity)
  written identically to Redis (`online`) and Apache Iceberg (`offline`).
  Offline training assembly eliminates temporal leakage via left-preserving `ASOF` joins—crucially applying the $24$-hour TTL **inside `SELECT`** (never in an outer `WHERE` clause, which would silently drop $100\%$ of cold-start burner devices lacking prior feature rows!):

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

- **Two-Speed Model Cascade & Expected-Loss Decisioning**:
  Synchronous **LightGBM / XGBoost** scores $250+$ tabular/velocity features in `< 6 ms`, mapped via **Isotonic Regression** to calibrated fraud probability $\hat{p}_{\mathrm{cal}}$
  so thresholds compare expected chargeback loss $\hat{p}_{\mathrm{cal}} \cdot \text{Amount}$ directly against customer friction cost.
  Borderline grey-zone transactions trigger an asynchronous **Event-Sequence Transformer + Heterogeneous GNN** that freezes mule rings within seconds.
- **Delayed & Censored Labels**:
  Chargebacks arrive $30\text{–}90$ days late and hard declines censor true labels (*reject inference*).
  Blend immediate early-fraud proxies (issuer stolen-card webhooks, failed 3DS challenges) with a strictly capped **`0.5%` low-ticket randomized exploration holdout** reweighted via Inverse Propensity Scoring (`IPS`).

### 4. Evaluation Metrics & Failure Mitigations

- **Offline / Online Metrics**:
  Out-of-time (`OOT`) Dollar-Weighted Recall at $0.5\%$ Legitimate Decline Rate, PR-AUC, `ECE < 0.01`, Net Fraud Basis Points (`bps`) saved.
- **Failure Mitigations**:
  *Redis cluster brownout* $\to$ automatic circuit-breaker fallback to payload-only GBDT (`< 3 ms`) + deterministic velocity caps;
  *Holiday base-rate surge* $\to$ daily Platt intercept recalibration without re-fitting trees.

---

## Playbook 2: Two-Stage Large-Scale Recommender & Ranking System

### 1. Functional Requirements, SLOs & Millisecond Budget

- **Scale & Latency**:
  Score **`50M+` catalog items** down to a personalized top-$20$ feed within **`p99 < 80 ms`** at **`50,000 QPS`**
  (`15 ms` parallel candidate retrieval + `12 ms` online feature hydration + `35 ms` GPU multi-task ranker + `5 ms` diversity re-ranking).
- **Freshness**:
  Newly uploaded items and intra-session user interactions must shift recommendations within **`< 60 seconds`**.

### 2. Reference Architecture

```mermaid
flowchart LR
    Req["User Context + Live Session Clicks"] --> Stage1["Stage 1: Multi-Source Candidate Dispatch (50M Catalog)"]
    subgraph Retrievers["Parallel Sub-Linear Retrievers (< 15ms)"]
        TwoTower["Two-Tower Bi-Encoder + HNSW / ScaNN"]
        CoClick["Real-Time Item-to-Item Co-Engagement Graph"]
        Bandit["Cold-Start Content & Thompson Exploration"]
    end
    Stage1 --> TwoTower
    Stage1 --> CoClick
    Stage1 --> Bandit
    TwoTower --> Stage2["Stage 2: Multi-Task Cross-Feature Ranker (1,000 -> 50 in < 35ms)"]
    CoClick --> Stage2
    Bandit --> Stage2
    Stage2 --> Stage3["Stage 3: MMR / DPP Diversity & Policy Re-Ranker (50 -> 20 in < 5ms)"]
    Stage3 --> Slate["Served Slate + Action Propensity Log"]
```

### 3. Retrieval, Multi-Task Ranking & Debiasing Pipeline

- **Stage 1 — Multi-Source Candidate Generation ($50\text{M} \to 1{,}000$)**:
  Online user tower $\mathbf{u} = f_\theta(x_u, h_{\mathrm{last\_20}})$ queries pre-indexed item embeddings $\mathbf{v}_i$ in **HNSW / ScaNN**.
  Trained with in-batch InfoNCE corrected via **$\ln Q(i)$ sampling-probability subtraction** ($\mathrm{logit}_{u,i} = \langle \mathbf{u}, \mathbf{v}_i \rangle / \tau - \ln p_{\mathrm{batch}}(i)$)
  so popular head items are not unfairly suppressed.
  Merged with real-time item-to-item (`I2I`) co-click neighbors and a $5\%$ cold-start exploration quota.
- **Stage 2 — Multi-Task Heavy Ranker ($1{,}000 \to 50$)**:
  **DCNv2 / DLRM** cross-feature network consuming explicit user-item interactions (`user_author_ctr_7d`, category affinity, recency)
  to predict calibrated probabilities $\hat{p}_{\mathrm{click}}, \mathbb{E}[\mathrm{dwell}], \hat{p}_{\mathrm{share}}, \hat{p}_{\mathrm{dislike}}$.
  A shallow **Position-Bias Tower** absorbs display rank during training and is pinned to `position = 1` at inference:

$$
\mathrm{Utility}(u, i) = w_{\mathrm{click}}\hat{p}_{\mathrm{click}} + w_{\mathrm{dwell}}\ln(1 + \mathbb{E}[\mathrm{dwell}]) + w_{\mathrm{share}}\hat{p}_{\mathrm{share}} - w_{\mathrm{neg}}\hat{p}_{\mathrm{dislike}}
$$

- **Stage 3 — Slate Diversity & Business Re-Ranking ($50 \to 20$)**:
  Greedy **Maximal Marginal Relevance (`MMR`)** or Determinantal Point Process (`DPP`) kernel penalizes embedding similarity against already-placed slate items,
  enforcing creator caps, impression fatigue limits, and trust-and-safety rules.

### 4. Evaluation Metrics & Failure Mitigations

- **Offline / Online Metrics**:
  Stage-1 `Recall@1000` (hard ceiling on overall system quality), stratified `NDCG@20`, per-head Log-Loss;
  Online **Team-Draft Interleaving** + 14-day user-clustered retention and creator Gini coverage A/B experiments.
- **Failure Mitigations**:
  *Feedback-loop echo chambers* $\to$ preserve $3\text{–}5\%$ bandit exploration traffic logged with exact action propensities;
  *Cold-start item starvation* $\to$ initialize item tower vectors from multimodal content encoders at publish time (`t = 0`).

---

## Playbook 3: Enterprise Citation-Grounded Hybrid RAG System

### 1. Functional Requirements & Hard Security Invariants

- **Security Invariant**:
  **`0.00%` unauthorized cross-tenant or role-ACL document leakage** across enterprise sources (Drive, SharePoint, Jira, Slack, SQL).
- **Latency & Quality SLOs**:
  **`TTFT p95 < 900 ms`** (`15 ms` JWT principal expansion + `65 ms` hybrid retrieval + `45 ms` GPU Cross-Encoder & pre-generation abstention gate + `700 ms` LLM prefill + `75 ms` network margin);
  citation faithfulness **`>= 97%`** via sentence-chunked streaming NLI verification without blocking first-token delivery.

### 2. Reference Architecture

```mermaid
flowchart LR
    Docs["Enterprise Connectors + Source ACLs"] --> Ingest["Table-Preserving Parser + Contextual Chunk Headers"]
    Ingest --> Hybrid["Dual Index: BM25 + Dense HNSW (Indexed with ACL Principal SIDs)"]
    Ask["User Query + Signed JWT"] --> Auth["Principal Expansion & Mandatory ACL Pre-Filter"]
    Auth --> Hybrid
    Hybrid -->|"Top-60 Fused via RRF"| Rerank["FP16 Cross-Encoder Reranker + Fast Abstain Gate (< 45ms)"]
    Rerank -->|"max_score < tau_abstain"| Abstain["Immediate Safe Abstention (< 150ms)"]
    Rerank -->|"Top-8 Verified Passages"| LLM["Streaming LLM Generator (TTFT p95 < 900ms)"]
    LLM --> NLI["Sentence-Chunked Streaming NLI Citation Verifier"]
    NLI --> Out["Streamed Cited Response + Span Grounding Badges"]
```

### 3. Ingestion, Hybrid Retrieval & Two-Tier Verification Pipeline

- **Layout-Aware Contextual Chunking**:
  Extract PDF/HTML tables as intact structured Markdown tables rather than broken text lines.
  Prepend a compact document/hierarchy context header (`[Doc: SOC2 Policy | Effective: 2026-02 | Sec 4.1]`) to every $500$-token chunk *before* computing both `BM25` postings and dense vectors.
- **Pre-Retrieval Hard ACL Filtering & Reciprocal Rank Fusion (`RRF`)**:
  Expand the caller's signed JWT into group security principals (`sids`) and push **mandatory pre-filtering** (`chunk.allowed_sids INTERSECT user.sids != EMPTY`)
  directly into BM25 and HNSW graph traversal—*never* rely on LLM prompts to hide unauthorized chunks.
  Fuse exact lexical matches ($\mathcal{R}_{\mathrm{BM25}}$) with dense semantic matches ($\mathcal{R}_{\mathrm{Dense}}$), where indicator $\mathbb{I}[d \in \mathcal{R}_r] \in \{0, 1\}$ assigns $0$ contribution whenever document $d$ is absent from retriever list $r$:

$$
\mathrm{RRF}(d) = \frac{\mathbb{I}[d \in \mathcal{R}_{\mathrm{BM25}}]}{60 + \mathrm{rank}_{\mathrm{BM25}}(d)} + \frac{\mathbb{I}[d \in \mathcal{R}_{\mathrm{Dense}}]}{60 + \mathrm{rank}_{\mathrm{Dense}}(d)}
$$

- **Two-Tier Verification (Preserving `TTFT p95 < 900 ms` + `>= 97%` Faithfulness)**:
  Buffering an entire completion behind a post-generation NLI classifier would add $3\text{–}8\text{ s}$ to `TTFT`. Production pipelines split verification into two stages:
  1. *Pre-Generation Cross-Encoder Threshold Gate (`< 45 ms`)*: Score top-$60$ RRF candidates down to top-$8$ passages; if $\max_d s_{\mathrm{CE}}(q, d) < \tau_{\mathrm{abstain}}$, trigger **immediate fast abstention** (`< 150 ms`) without running LLM prefill.
  2. *Sentence-Chunked Streaming NLI Verification*: Stream tokens immediately after prefill (`TTFT < 900 ms`) while evaluating a `< 25 ms` NLI entailment model asynchronously at each emitted sentence boundary `[chunk_id]`, flagging or retracting any unentailed claim mid-stream.

### 4. Evaluation Metrics & Failure Mitigations

- **Offline / Online Metrics**:
  `Recall@20`, `NDCG@8`, **RAG Triad** (Context Relevance, Claim Faithfulness, Answer Completeness), Automated Cross-Role ACL Penetration Suite (`0` leaks required).
- **Failure Mitigations**:
  *Permission revocation lag* $\to$ event-driven ACL tombstoning + real-time source-API permission check on top-$8$ candidate doc IDs (`< 20 ms` parallel);
  *Contradictory outdated memos* $\to$ metadata recency prior + explicit date-conflict surfacing.

---

## Playbook 4: Sandboxed Multi-Tool Coding & Enterprise Agent Platform

### 1. Functional Requirements & Containment SLOs

- **Reliability & Cost**:
  Achieve **`pass^5 >= 85%`** all-trial consistency on tier-1 workflows (automated bug-fix PRs, SQL diagnostics) within **`<= USD 0.50`** per task.
- **Security Containment**:
  Zero host escape, zero secret exfiltration under indirect prompt injection, and mandatory out-of-band human approval on external side effects.

### 2. Reference Architecture

```mermaid
flowchart LR
    Trigger["User Brief / CI Webhook"] --> Lead["Lead Orchestrator (Frozen Prefix KV on SGLang/vLLM)"]
    Lead <-->|"Lazy Schema Search & Hydration"| MCPGw["Namespaced MCP Tool Gateway"]
    Lead -->|"Clean Scoped Briefs"| Workers["Isolated Ephemeral Subagents (Git Worktrees)"]
    Workers --> MicroVM["Firecracker / gVisor Sandbox (LSP + Pytest + Default-Deny Egress)"]
    MicroVM -->|"Deterministic Compiler / Test Gate"| Workers
    MCPGw --> Firewall["Dual-LLM Taint Policy Engine & Out-of-Band HITL UI"]
    Lead --> Trace["OpenTelemetry Trajectory Spans & Nightly pass^5 CI"]
```

### 3. Execution, Verification & Security Pipeline

- **Prefix-Cached Orchestrator & Lazy MCP Gateway**:
  Freeze system instructions and a compact MCP capability directory at message index `0` (`>90%` RadixAttention KV-cache reuse across turns),
  hydrating full JSON Schemas on demand only for matched tools.
- **Worktree-Isolated Subagents + Deterministic Verifiers**:
  Spawn parallel subagents in clean contexts backed by copy-on-write `git worktree` microVMs (`Firecracker`/`gVisor`).
  Workers iterate up to $R = 3$ attempts against deterministic LSP diagnostics and `pytest` suites ($\epsilon_v \to 0$) before returning a verified diff summary.
- **Severing the Lethal Trifecta**:
  Parse untrusted ticket/web text via a tool-less **Quarantined Reader** labeled `TAINTED_EXTERNAL`,
  block tainted values from reaching network/exec sinks in a deterministic **Policy Firewall**, strip external Markdown images via CSP,
  and pause at an out-of-band **HITL UI Gate** for `git push`, deploys, or outbound emails:

```python
from __future__ import annotations

ALLOWLISTED_READ_ONLY: set[str] = {
    "repo__read_file",
    "repo__ripgrep",
    "lsp__diagnostics",
}

GUARDED_SINK_ARGS: dict[str, set[str]] = {
    "git__push": {"remote"},
    "http__post": {"url"},
    "mail__send": {"to", "cc", "bcc"},
}


def enforce_agent_sink_policy(
    tool_fqn: str,
    arg_taint_map: dict[str, bool],
    budget_spent_usd: float,
    max_budget_usd: float = 0.50,
) -> tuple[bool, str]:
    """Fail-closed pre-execution firewall guarding cost ceilings, tool allowlists, and tainted sinks."""
    if budget_spent_usd >= max_budget_usd:
        return False, f"BUDGET_EXCEEDED: {budget_spent_usd:.2f} >= {max_budget_usd:.2f} USD"
    if tool_fqn not in ALLOWLISTED_READ_ONLY and tool_fqn not in GUARDED_SINK_ARGS:
        return False, "BLOCKED_UNREGISTERED_TOOL"
    for restricted in GUARDED_SINK_ARGS.get(tool_fqn, set()):
        if arg_taint_map.get(restricted, False):
            return False, f"TAINT_BLOCK: '{tool_fqn}.{restricted}' derived from untrusted input"
    return True, "OK"
```

### 4. Evaluation Metrics & Failure Mitigations

- **Offline / Online Metrics**:
  Containerized environment-diff **`pass^5`** and **`pass@1`**, token/turn efficiency ratio, `100%` Indirect Prompt Injection sink-block rate, $7$-day merged-PR survival rate.
- **Failure Mitigations**:
  *Infinite edit-test oscillation* $\to$ `(tool, args_sha256)` duplicate-call circuit breaker;
  *Pre-existing flaky tests poisoning Reflexion* $\to$ run baseline test verification on clean `HEAD` prior to first agent edit.

---

**Previous:** [Reference 7.1: Math & Complexity Cheatsheet](./math-and-complexity-cheatsheet.md) | **Part Index:** [Part VII Overview](./README.md) | **Next:** [Reference 7.3: Glossary & Landmark Reading List](./glossary-and-reading-list.md)
