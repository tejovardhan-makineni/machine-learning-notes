# Part V: Agentic AI and Autonomous Systems

Classical supervised networks and single-pass Large Language Models approximate a stateless conditional mapping $y \sim p_\theta(\cdot \mid x)$,
transforming an immutable input prompt $x$ into an output sequence $y$ along one open-loop forward trajectory.
**Agentic AI systems** generalize inference into closed-loop feedback control over a Partially Observable Markov Decision Process (`POMDP`):
at turn $t$, a stochastic policy $\pi_\theta(a_t \mid h_t)$ conditions on an evolving interaction history $h_t = (u, a_1, o_1, \dots, a_{t-1}, o_{t-1})$
to emit structured tool actions $a_t$, execute them against stateful external environments—compilers, relational databases, web browsers, and enterprise microservices—and
assimilate grounded observations $o_t$ before deciding whether to revise its plan, invoke another capability, or terminate.
Crossing that boundary unlocks capabilities unreachable in static inference, including iterative test-driven bug repair,
multi-hop root-cause diagnosis, and adaptive recovery from live runtime errors,
while simultaneously introducing compounding failure modes in tail latency, token spend variance, trajectory error decay, and adversarial privilege escalation.

> **Engineering Rule #1 (Minimal Necessary Agency):** *Prefer deterministic workflows over autonomous loops until dynamic environment feedback requires open-ended control.*

Autonomy is never an architectural goal in itself; **verified task reliability per unit cost** is.
Whenever the Directed Acyclic Graph (`DAG`) of transformations is known ahead of time—such as extracting line items from an invoice,
validating schema invariants against SQL rules, and routing exceptions to an approval queue—explicit application code orchestrating narrow,
grammar-constrained LLM calls strictly dominates an open-ended agent across `p99` latency, unit testability, cost predictability, and regulatory auditability.
Production architectures therefore climb the five-tier **Agency Spectrum** reluctantly,
escalating to dynamic LLM-owned control flow only when the sequence or topology of actions genuinely depends on unpredictable runtime observations:

| Architecture Tier | Control Flow Owner | Latency Profile | Predictability | Compute & Token Spend | Error-Compounding Risk | Canonical Workload |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Single Constrained Call** | Application code ($1$ step) | $0.3\text{--}3\text{ s}$ | Very High (CFG schema) | $1\times$ baseline; hard ceiling | Single-step error $(1 - p)$ | Classification, typed extraction, summarization |
| **2. Deterministic Workflow** | Application DAG / state machine | $2\text{--}15\text{ s}$ | High (code gates per hop) | $2\text{--}8\times$ baseline; bounded | Low; assertions halt bad state | Ingestion ETL, intent routing, citation-checked RAG |
| **3. Bounded ReAct Loop** | Single LLM policy ($\le T_{\max}$) | $5\text{--}60\text{ s}$ | Moderate (adapts to tools) | $5\text{--}25\times$; requires KV caching | Moderate; curbed via poka-yoke ACI | Interactive SQL/BI analysts, log triage, agentic search |
| **4. Multi-Agent Orchestrator** | Lead orchestrator + isolated workers | $15\text{--}180\text{ s}$ | Moderate-Low | $15\text{--}100\times$; curbs parent bloat | High unless guarded by verifiers | Multi-file refactoring, parallel multi-source audits |
| **5. Open-Ended Env Agent** | Autonomous policy over VM / OS | Minutes to hours | Low (mutable world state) | $50\text{--}500\times+$; strict USD caps | Severe; needs microVM + `pass^k` | Autonomous software engineering, GUI computer use |

```mermaid
flowchart TD
    Start["Incoming Task Specification"] --> Q1{"Solved by one structured pass?"}
    Q1 -->|"Yes"| T1["Tier 1: Single Grammar-Constrained LLM Call"]
    Q1 -->|"No"| Q2{"Is the step DAG known a priori?"}
    Q2 -->|"Yes"| T2["Tier 2: Deterministic Workflow (Chaining / Router / Map-Reduce)"]
    Q2 -->|"No: Next step depends on live environment feedback"| Q3{"Fits cleanly inside one context window?"}
    Q3 -->|"Yes"| T3["Tier 3: Bounded Tool-Augmented ReAct Loop"]
    Q3 -->|"No: Needs context isolation or parallel workers"| Q4{"Requires unrestricted OS or Browser mutation?"}
    Q4 -->|"No"| T4["Tier 4: Multi-Agent Orchestrator + Verification Gates"]
    Q4 -->|"Yes"| T5["Tier 5: Sandboxed Open-Ended Environment Agent"]
```

Chapters 17 and 18 construct the runtime and distributed systems machinery required to make Tiers 3 through 5 dependable in production.
**Chapter 17** opens inside a single agent instance: we derive finite-state and context-free grammar token logit masking ($-\infty$ on invalid transitions),
formalize poka-yoke **Agent-Computer Interface (`ACI`)** contracts with idempotency keys and self-healing error envelopes,
compare **ReAct**, **Plan-and-Execute**, **Reflexion**, and **Language Agent Tree Search (`LATS`)** controllers,
and architect a four-tier working, episodic, semantic, and procedural memory hierarchy governed by the quadratic unit economics of `RadixAttention` prefix caching.
**Chapter 18** then confronts why monolithic single-context loops collapse past ten to twenty steps:
we prove the exact conditional Markov retry geometric series governing multi-agent error compounding ($p_{\mathrm{eff}}(R) \to \frac{p}{p + (1 - p)\epsilon_v}$),
contrast six canonical orchestration topologies, collapse chatty tool loops via sandboxed **`CodeAct`** Python composition,
and standardize vertical tool connectivity through the **Model Context Protocol (`MCP`)** alongside horizontal cross-organization delegation via **Agent-to-Agent (`A2A`)**.

**Chapter 19** closes Part V by establishing the statistical verification and adversarial security foundations without which no state-mutating agent can ship safely.
We assemble a three-tier evaluation pyramid culminating in the exact minimum-variance unbiased hypergeometric **`pass^k`** consistency estimator ($\binom{c}{k} / \binom{n}{k}$,
proving why naive plug-in $(c/n)^k$ severely overstates reliability),
calibrate **LLM-as-a-Judge** harnesses via Cohen's $\kappa$ and Rogan-Gladen prevalence correction,
audit late-2026 frontier agent benchmarks for pretraining contamination,
and engineer fail-closed **Dual-LLM provenance taint firewalls** and microVM sandboxes that deterministically sever the **Lethal Trifecta** of indirect prompt injection.
