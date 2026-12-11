# Part V: Agentic AI & Autonomous Systems

Classical deep learning models and single-pass Large Language Models (LLMs) approximate a stateless conditional distribution $y \sim p_\theta(\cdot \mid x)$,
mapping an immutable prompt $x$ to an output sequence $y$ in a single forward trajectory.
**Agentic AI systems** generalize this paradigm into a closed-loop control architecture over a Partially Observable Markov Decision Process (POMDP):
at step $t$, a policy $\pi_\theta(a_t \mid h_t)$ conditions on an evolving interaction history $h_t = (u, a_1, o_1, \dots, a_{t-1}, o_{t-1})$
to emit structured actions $a_t$, execute them against stateful external environments (compilers, databases, browsers, microservices),
and incorporate grounded observations $o_t$ before deciding whether to continue or terminate.

Transitioning from single-turn text generation to multi-step environment interaction unlocks capabilities impossible in static inference—iterative code synthesis and test repair,
multi-hop enterprise investigation, and dynamic recovery from unexpected API states—while introducing severe systems challenges in tail latency, compounded step error, cost variance, and adversarial security boundaries.

---

## 1. Engineering Rule #1: Minimal Necessary Agency

> **Engineering Rule #1:** *Prefer deterministic workflows over autonomous loops until dynamic environment feedback requires open-ended control.*

Autonomy is not an architectural objective; **verified reliability per unit cost** is.
Every runtime branching decision delegated to an LLM policy introduces stochastic trajectory variance, non-deterministic token spend, and multiplicative failure compounding:

- **Choose a Deterministic Workflow** whenever the Directed Acyclic Graph (DAG) of transformations is known ahead of time—for example,
  parsing a vendor PDF, validating line items against SQL constraints, and routing anomalies to an approval queue.
  Explicit application code orchestrating narrow, schema-constrained LLM calls strictly dominates open-ended agents on `p99` latency, unit testability, cost predictability, and compliance auditability.
- **Escalate to an Agentic Control Loop** only when the sequence or topology of actions depends on unpredictable runtime observations—such as isolating a root cause across an unfamiliar codebase,
  iteratively refining hypotheses against live SQL query results, or navigating mutable UI states.

---

## 2. The Agency Spectrum

Production LLM systems span five progressive tiers of runtime autonomy.
Sound architecture selects the lowest tier capable of meeting task accuracy and Service Level Objectives (SLOs):

| Architecture Tier | Control Flow Owner | Latency Profile | Predictability | Token & Compute Cost | Error-Compounding Risk | Ideal Use Case |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Single LLM Call** | Application code ($1$ step) | $0.3\text{–}3\text{ s}$ | Very High (CFG schema-enforced) | $1\times$ baseline; deterministic ceiling | Single-step error $(1 - p)$ | Classification, entity extraction, summarization |
| **2. Deterministic Workflow** (Prompt Chaining / Router / Map-Reduce) | Application DAG / explicit state machine | $2\text{–}15\text{ s}$ (parallelizable stages) | High (programmatic assertions between steps) | $2\text{–}8\times$ baseline; tightly bounded | Low; code gates catch malformed outputs early | Document ingestion pipelines, tiered intent routing, citation-checked RAG |
| **3. Tool-Augmented ReAct Loop** | Single LLM policy within step budget $T_{\max}$ | $5\text{–}60\text{ s}$ (sequential turns) | Moderate (path adapts to tool outputs) | $5\text{–}25\times$; requires prefix KV caching ([Ch. 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) | Moderate; mitigated via idempotent poka-yoke tools | Interactive SQL/BI analysts, log triage, multi-source enterprise search |
| **4. Multi-Agent Orchestrator** | Lead orchestrator + isolated worker contexts | $15\text{–}180\text{ s}$ (parallel fan-out + synthesis) | Moderate-Low (emergent coordination) | $15\text{–}100\times$; isolated subagents curb parent bloat | High unless guarded by objective verification gates | Multi-file codebase refactoring, parallel research synthesis, multi-domain audits |
| **5. Open-Ended Environment Agent** | Autonomous policy over container / OS / browser | Minutes to hours (asynchronous) | Low (unbounded environment state space) | $50\text{–}500\times+$; requires hard USD caps | Severe; demands microVM sandboxing, taint policy & `pass^k` CI | Autonomous software engineering, GUI computer use, exploratory scientific workflows |

```mermaid
flowchart TD
    Start["Incoming Task Specification"] --> Q1{"Solved by one structured pass?"}
    Q1 -->|"Yes"| T1["Tier 1: Single Constrained LLM Call"]
    Q1 -->|"No"| Q2{"Is the step sequence or DAG known a priori?"}
    Q2 -->|"Yes"| T2["Tier 2: Deterministic Workflow (Chaining / Router / Map-Reduce)"]
    Q2 -->|"No: Next action depends on live environment feedback"| Q3{"Fits inside one clean context window?"}
    Q3 -->|"Yes"| T3["Tier 3: Bounded Tool-Augmented ReAct Loop"]
    Q3 -->|"No: Requires context isolation or parallel workers"| Q4{"Needs unrestricted OS / Browser mutation?"}
    Q4 -->|"No"| T4["Tier 4: Multi-Agent Orchestrator + Verification Gates"]
    Q4 -->|"Yes"| T5["Tier 5: Sandboxed Open-Ended Environment Agent"]
```

---

## 3. Part V Chapter Roadmap

1. **[Chapter 5.1 — Tool Use, ReAct, Planning & Memory Architectures](./01-tool-use-react-planning-and-memory-architectures.md)**
   Formalizes Context-Free Grammar (CFG) constrained decoding and finite-state token masking ($-\infty$ on invalid transitions),
   **Agent-Computer Interface (`ACI`)** poka-yoke engineering, closed-loop controllers (**ReAct**, **Plan-and-Execute**, **Reflexion**, and **LATS** UCT/PUCT tree search),
   and the four-tier **Agent Memory Taxonomy** (Working, Episodic, Semantic, and Procedural memory) with quadratic multi-turn **prompt-caching unit economics**.
2. **[Chapter 5.2 — Multi-Agent Orchestration & Model Context Protocol (MCP)](./02-multi-agent-orchestration-and-mcp-protocols.md)**
   Derives multi-step error compounding ($p^k$) and the exact conditional Markov retry series showing how verification gates paired with isolated subagent contexts reshape trajectory reliability.
   Covers six canonical orchestration patterns, **`CodeAct`** programmatic tool composition, the **Model Context Protocol (MCP)** Host-Client-Server JSON-RPC 2.0 specification versus horizontal **Agent-to-Agent (`A2A`)** federation, lazy tool discovery, and coding worktree architectures.
3. **[Chapter 5.3 — Agent Evaluation Harnesses, Guardrails & Security](./03-agent-evaluation-harnesses-guardrails-and-security.md)**
   Constructs the three-layer agent evaluation pyramid from deterministic AST/DB-diff assertions to unbiased combinatorial **`pass@k`** vs. exact hypergeometric **`pass^k`** ($\binom{c}{k}/\binom{n}{k}$) consistency estimators,
   late-2026 frontier agent benchmark forensics, and bias-calibrated **LLM-as-a-Judge** harnesses.
   Formalizes indirect prompt injection, confused deputy escalation, the **Lethal Trifecta**, and fail-closed Dual-LLM taint tracking with microVM sandboxing.

---

## 4. Companion Hands-On Notebooks

Pair these chapters with the executable Jupyter labs (`31`–`36`, `43`–`44`, `52`–`53`) in the [companion notebooks repository](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks):

| Notebook | Core Engineering Lab Topic | Companion Chapter |
| :--- | :--- | :--- |
| **Notebook `31`** | Structured CFG/JSON constrained decoding, function-calling dispatch, and idempotent ACI schemas | [Chapter 5.1](./01-tool-use-react-planning-and-memory-architectures.md) |
| **Notebook `32`** | Bounded ReAct control loops, duplicate-call circuit breakers, and token-capped tool pagination | [Chapter 5.1](./01-tool-use-react-planning-and-memory-architectures.md) |
| **Notebook `33`** | Plan-and-Execute dynamic replanners, Reflexion verbal self-critique, and LATS UCT tree search | [Chapter 5.1](./01-tool-use-react-planning-and-memory-architectures.md) |
| **Notebook `34`** | Four-tier Agent Memory: KV-prefix-safe working compaction, time-decayed episodic, and semantic graphs | [Chapter 5.1](./01-tool-use-react-planning-and-memory-architectures.md) |
| **Notebook `35`** | Multi-agent orchestration: prompt chaining, intent routing, parallel sectioning, and orchestrator-workers | [Chapter 5.2](./02-multi-agent-orchestration-and-mcp-protocols.md) |
| **Notebook `36`** | Evaluator-optimizer critique loops, peer handoffs, and checkpointed finite-state workflow graphs | [Chapter 5.2](./02-multi-agent-orchestration-and-mcp-protocols.md) |
| **Notebook `43`** | Model Context Protocol (MCP) JSON-RPC 2.0 servers/clients and progressive lazy tool discovery | [Chapter 5.2](./02-multi-agent-orchestration-and-mcp-protocols.md) |
| **Notebook `44`** | Coding agent architectures: isolated Git worktrees, LSP/compiler verifiers, and ringed policy gates | [Chapter 5.2](./02-multi-agent-orchestration-and-mcp-protocols.md) |
| **Notebook `52`** | Stateful trajectory evaluation pyramid, unbiased `pass@k` vs. `pass^k`, and Cohen's $\kappa$ judge calibration | [Chapter 5.3](./03-agent-evaluation-harnesses-guardrails-and-security.md) |
| **Notebook `53`** | Indirect prompt-injection red-teaming, Lethal Trifecta taint firewalls, and microVM sandboxing | [Chapter 5.3](./03-agent-evaluation-harnesses-guardrails-and-security.md) |

---

**Previous:** [Chapter 4.5: Inference, KV-Cache & Quantization](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md) | **Part Index:** [Handbook Home](../index.md) | **Next:** [Chapter 5.1: Tool Use, ReAct, Planning & Memory](./01-tool-use-react-planning-and-memory-architectures.md) | **Next Part:** [Part VI: GenAI Production & Frontiers](../06-genai-production-and-frontiers/README.md)
