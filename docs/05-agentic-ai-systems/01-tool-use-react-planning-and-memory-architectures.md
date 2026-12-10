# Tool Use, ReAct, Planning & Memory Architectures

An LLM becomes an operational agent only when stochastic token generation is reliably coupled to deterministic execution engines and persistent multi-horizon state.
Productionizing that coupling requires four core subsystems:
**grammar-constrained structured decoding**, **Agent-Computer Interface (`ACI`) engineering**, **closed-loop reasoning and search controllers**, and a **KV-cache-preserving four-tier memory architecture**.

---

## 1. Structured Outputs & Constrained Decoding

Downstream compilers, SQL engines, and REST microservices require syntactically exact payloads rather than best-effort Markdown blocks.
Prompt instructions alone leave non-zero probability mass on malformed tokens (unescaped quotes, trailing commas, hallucinated argument names), causing brittle failures across multi-turn chains.

### Context-Free Grammars & Finite-State Token Logit Masking

Constrained decoding enforces formal grammar membership during autoregressive generation.
Given a target JSON Schema or domain DSL, the schema compiler lowers the specification into either a **Deterministic Finite Automaton (DFA)** (for regular schemas without arbitrary recursion)
or a **Pushdown Automaton (PDA)** backed by a **Context-Free Grammar (CFG)** $G = (V, \Sigma, R, S)$.

Because byte-pair encoding (BPE) vocabularies $\mathcal{V}$ contain multi-character tokens that frequently straddle structural boundaries (e.g., `": [` or `},`),
modern structured-decoding engines (Outlines, XGrammar, Guidance) pre-index vocabulary tokens against automaton states offline.
At decode step $t$ in parser state $s_t$, let $M(s_t) \subseteq \mathcal{V}$ denote the valid prefix-continuing token subset.
Raw model logits $z_t \in \mathbb{R}^{|\mathcal{V}|}$ are masked prior to temperature scaling:

$$
\tilde{z}_{t,v} = \begin{cases} z_{t,v} & \text{if } v \in M(s_t) \\ -\infty & \text{if } v \notin M(s_t) \end{cases}, \qquad p(y_t = v \mid y_{<t}, x) = \frac{\exp(\tilde{z}_{t,v} / \tau)}{\sum_{u \in \mathcal{V}} \exp(\tilde{z}_{t,u} / \tau)}
$$

By caching adaptive token bitmasks per state and separating context-independent character tries from stack-dependent transitions,
engines compute $M(s_t)$ on CPU in microseconds asynchronously alongside GPU Tensor-Core execution—guaranteeing $100\%$ syntactic validity (barring `max_tokens` cutoff) at near-zero decode overhead.

### Schema Complexity Pitfalls

1. **Combinatorial DFA State Explosion**:
   Deeply nested `anyOf`/`oneOf` unions, wide numeric bounded regexes, or large `minItems`/`maxItems` cardinalities trigger exponential automaton state blowup during compilation,
   spiking first-token latency (`TTFT`) or exhausting host RAM.
   Keep tool schemas flat and move semantic cross-field invariants (e.g., `start_date < end_date`) into deterministic post-parse validators.
2. **Reasoning Starvation from Key Ordering**:
   Autoregressive decoding conditions strictly left-to-right.
   Placing `"decision": boolean` *before* `"analysis": string` forces the model to commit to a verdict in a single token before expending test-time reasoning compute.
   Always order scratchpad/rationale fields before terminal classification or action parameters.
3. **Forced Hallucination via Missing Escape Hatches**:
   When required facts are absent from context, an overly rigid schema (`{"customer_id": int}`) coerces probability mass onto fabricated sentinel values (`0`, `12345`).
   Always provide an explicit discriminated union for uncertainty or clarification (`status: "ready" | "missing_context"`).

---

## 2. Tool & Function-Calling Interface Engineering (ACI)

Just as Human-Computer Interaction (HCI) reduces human operator error, **Agent-Computer Interface (ACI)** ergonomics directly determine agent solve rates.
Empirical coding and enterprise benchmarks repeatedly demonstrate that tightening tool contracts yields larger accuracy gains than upgrading model size:

| ACI Engineering Principle | Fragile Anti-Pattern | Production Poka-Yoke Design |
| :--- | :--- | :--- |
| **Poka-Yoke Schemas** | Relative file paths + line-number offset diffs (`@@ -42,7 +42,9 @@`) where models miscount lines | Require **absolute paths** and exact unique `target` / `replacement` blocks validated before write |
| **Idempotency Keys** | Retrying `POST /refund` on network timeout double-refunds customer | Mandate `idempotency_key: str` on every state-mutating tool; return cached receipt on replay |
| **Self-Healing Errors** | Dumping 90-line Python tracebacks or bare `HTTP 400 Bad Request` | Compact structured envelope: `error_code`, violated constraint, and valid enum/column suggestions |
| **Bounded Pagination** | Returning $50{,}000$ SQL rows or full raw HTML DOM into working memory | Hard cap ($4\text{–}12\text{ KB}$ or $100$ rows) + `truncated: true`, `total_count`, and `next_cursor` |

---

## 3. Agent Control Loops: ReAct, Planning, Reflexion & LATS

Given user goal $u$ and toolset $\mathcal{T}$ over trajectory history $h_t = (u, r_1, a_1, o_1, \dots, r_{t-1}, a_{t-1}, o_{t-1})$,
control loops trade off sequential latency against global search horizon:

1. **ReAct (Reason + Act + Observe)**:
   Interleaves an explicit verbal thought $r_t \sim \pi_\theta(\cdot \mid h_t)$, structured tool action $a_t \sim \pi_\theta(\cdot \mid h_t, r_t)$, and environment observation $o_t = \mathcal{E}(a_t)$.
   Highly responsive to unexpected observations, but vulnerable to local greedy myopia over $>15$ steps.
2. **Plan-and-Execute (and ReWOO)**:
   Decouples strategic decomposition from tactical execution.
   A frontier planner emits a structured subgoal DAG $P_0 = (g_1, \dots, g_m)$;
   fast worker calls execute step tools, invoking a dynamic **Replanner** $\mathcal{R}(P_k, o_{1:k})$ only when intermediate postconditions fail.
3. **Reflexion (Verbal Episodic Reinforcement)**:
   Wraps an actor loop with an objective evaluator $V(\tau_k) \in \{0, 1\}$ (unit test suite, SQL execution check).
   Upon failure, a critic call distills a concise root-cause reflection $c_k = \mathrm{Reflect}(\tau_k, \text{error}_k)$ appended to a sliding episodic buffer $\mathcal{M}_{\mathrm{refl}}$,
   steering trial $k+1$ via $\pi_\theta(a_t \mid h_t, \mathcal{M}_{\mathrm{refl}})$ without gradient updates.
4. **LATS (Language Agent Tree Search)**:
   Embeds LLM thought/action expansion inside Monte Carlo Tree Search (MCTS).
   Selection traverses from root state $s_0$ using Upper Confidence Trees (UCT):

$$
a^* = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c_{\mathrm{puct}} \sqrt{\frac{\ln N(s)}{1 + N(s, a)}} \right]
$$

where $Q(s, a)$ blends deterministic test pass rates with value critiques and $N(s, a)$ counts visits.
Because backtracking requires restoring prior world states, LATS applies strictly to **reversible or snapshotable environments** (ephemeral container snapshots, SQL savepoints)—never live external side-effect APIs.

| Controller | LLM Calls / Run | Handles Mid-Flight Surprises | Reversible Env Needed? | Canonical Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **ReAct** | $O(T)$ | Immediately every turn | No | Interactive debugging, live API diagnostics |
| **Plan-and-Execute** | $1\text{–}3$ plan + $O(M)$ worker | Via explicit Replanner trigger | No | Multi-stage reporting, structured ETL workflows |
| **Reflexion** | $K \times O(T)$ trials | Across trials via critique buffer | Idempotent / resettable test | Automated bug repair, complex query synthesis |
| **LATS / MCTS** | $O(B \cdot D)$ rollouts | Global multi-branch lookahead | **Yes (strictly required)** | Competitive programming, formal theorem proving |

---

## 4. Agent Memory Taxonomy & KV-Cache Prefix Preservation

Long-horizon agents partition state across four distinct memory subsystems rather than stuffing raw logs indefinitely into context:

```mermaid
flowchart LR
    Prefix["Frozen Prefix: System Prompt + Tool Schemas (Cached KV)"] --> WM["Working Memory: Append-Only Turn Log + State Scratchpad"]
    WM --> Policy["LLM Controller (ReAct / Planner)"]
    Policy -->|"Structured Call"| ACI["Poka-Yoke ACI Executor"]
    ACI -->|"Token-Bounded Observation"| WM
    WM <-->|"Cosine + Time-Decay Retrieval"| Ep["Episodic Memory (Past Trajectories & Reflections)"]
    WM <-->|"Entity-Relation Graph Upsert"| Sem["Semantic Memory (Bitemporal Facts & User Profile)"]
    Proc["Procedural Memory (Verified Code Skills & SOPs)"] -->|"Hydrated at Session Start"| Prefix
```

1. **Working Memory (Active Context Window & KV-Prefix Preservation)**:
   Holds the active turn log and current plan scratchpad.
   Prefix KV caches (`RadixAttention`) reuse prefill tensors if and only if leading tokens match **byte-for-byte**.
   Keep the system prompt and tool definitions immutable at index `0`, treat the turn list as **append-only**,
   and compact context only at high-watermark occupancy (e.g., $80\%$) by summarizing older middle turns into a stable checkpoint block.
2. **Episodic Memory (Experiential Trajectories)**:
   Stores timestamped session summaries and Reflexion post-mortems, retrieved via hybrid similarity, exponential recency decay, and event salience:

$$
\mathrm{Score}(m \mid q, t) = \alpha \cos(\mathbf{e}_q, \mathbf{e}_m) + \beta \exp\!\left(-\lambda (t - t_m)\right) + \gamma \cdot \mathrm{salience}(m)
$$

3. **Semantic Memory (Consolidated World & User Facts)**:
   Extracts durable knowledge into structured user profiles and bitemporal triples $(h, r, t, [t_{\mathrm{valid}}, t_{\mathrm{expired}}])$,
   running explicit conflict-resolution jobs so updated facts supersede stale entries rather than co-existing as contradictory chunks.
4. **Procedural Memory (Executable Skills & Playbooks)**:
   Persists *how* to solve tasks—domain SOP files (`SKILL.md`), few-shot trajectory exemplars, and unit-tested Python helper skills distilled from prior solved runs.

---

## 5. Reference Implementation: Typed ACI Registry & Bounded ReAct Executor

```python
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    json_schema: dict[str, Any]
    fn: Callable[..., Any]
    mutates_state: bool = False
    max_output_chars: int = 4000


class ChatModel(Protocol):
    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        ...


@dataclass
class BoundedReActExecutor:
    model: ChatModel
    system_prompt: str  # Immutable at index 0 to preserve prefix KV-cache hits
    max_steps: int = 10
    max_duplicate_calls: int = 2
    _tools: dict[str, ToolSpec] = field(default_factory=dict)
    _idempotency_cache: dict[str, str] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def _dispatch(self, name: str, args: dict[str, Any], idem_key: str | None) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({
                "ok": False,
                "error_code": "UNKNOWN_TOOL",
                "recovery_hint": f"Choose one of: {sorted(self._tools)}",
            })
        if spec.mutates_state and idem_key and idem_key in self._idempotency_cache:
            return self._idempotency_cache[idem_key]

        try:
            raw_out = spec.fn(**args)
            envelope = json.dumps({"ok": True, "result": raw_out}, default=str)
        except (TypeError, ValueError, KeyError) as exc:
            return json.dumps({
                "ok": False,
                "error_code": "SCHEMA_OR_VALUE_ERROR",
                "message": str(exc),
                "expected_parameters": spec.json_schema,
            })

        if len(envelope) > spec.max_output_chars:
            envelope = json.dumps({
                "ok": True,
                "truncated": True,
                "total_chars": len(envelope),
                "preview": envelope[: spec.max_output_chars],
                "recovery_hint": "Apply narrower filters or paginate with limit/cursor.",
            })
        if spec.mutates_state and idem_key:
            self._idempotency_cache[idem_key] = envelope
        return envelope

    def run(self, user_goal: str) -> str:
        tool_schemas = [
            {"name": s.name, "description": s.description, "parameters": s.json_schema}
            for s in self._tools.values()
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_goal},
        ]
        call_counts: dict[str, int] = {}

        for _ in range(self.max_steps):
            assistant_turn = self.model.generate(messages, tools=tool_schemas)
            messages.append(assistant_turn)
            call = assistant_turn.get("tool_call")
            if not call:
                return str(assistant_turn.get("content", ""))

            sig = hashlib.sha256(json.dumps(call, sort_keys=True).encode("utf-8")).hexdigest()
            call_counts[sig] = call_counts.get(sig, 0) + 1
            if call_counts[sig] > self.max_duplicate_calls:
                obs = json.dumps({
                    "ok": False,
                    "error_code": "DUPLICATE_CALL_CIRCUIT_BREAKER",
                    "recovery_hint": "Identical call already tried; alter arguments or conclude.",
                })
            else:
                obs = self._dispatch(
                    name=call["name"],
                    args=call.get("arguments", {}),
                    idem_key=call.get("idempotency_key"),
                )
            messages.append({"role": "tool", "name": call["name"], "content": obs})

        raise RuntimeError(f"Terminated: exceeded max_steps={self.max_steps} step budget.")
```

---

## 6. Production Failure Modes & Diagnostics

- **Infinite Tool Loops & Oscillatory Edits**:
  Agents get trapped repeating a failing query or toggling a file between two broken states.
  *Fix*: Hash canonical `(tool_name, sorted_args)` calls per trajectory, trip a duplicate-call circuit breaker at $2$ repeats, and enforce dual hard caps on `max_steps` and session USD cost.
- **Context Poisoning & Observation Snowballs**:
  An early wrong assumption or $30\text{k}$-token noisy stack dump anchors subsequent self-attention layers toward confirming the false premise.
  *Fix*: Enforce strict ACI output ceilings and delegate exploratory sub-investigations to isolated subagents that return only concise verified answers.
- **KV-Cache Thrashing from Dynamic System Prompts**:
  Embedding `datetime.now()` with second resolution, per-turn RAG snippets, or unsorted tool schemas inside message `0` invalidates $100\%$ of cached KV blocks every turn, inflating prefill compute and `TTFT` by $10\text{–}20\times$.
  *Fix*: Freeze system instructions and canonically sorted tool schemas; append volatile timestamps and retrieved memories near the tail of the message list.

---

**Previous:** [Part V Overview: Agentic AI & Autonomous Systems](../05-agentic-ai-systems/README.md) | **Part Index:** [Part V Overview](../05-agentic-ai-systems/README.md) | **Next:** [Chapter 5.2: Multi-Agent Orchestration & MCP Protocols](./02-multi-agent-orchestration-and-mcp-protocols.md)
