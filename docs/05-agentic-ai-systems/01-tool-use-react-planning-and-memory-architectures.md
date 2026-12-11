# Chapter 5.1: Tool Use, ReAct, Planning & Memory Architectures

An LLM becomes an operational agent only when stochastic token generation is reliably coupled to deterministic execution engines and persistent multi-horizon state.
While frontier reasoning models increasingly internalize multi-turn tool selection, code execution, and error recovery directly into policy weights via **Multi-Turn Tool-Integrated RLVR** ([Chapter 4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)), reliable deployment still depends on deterministic runtime scaffolding.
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

By caching adaptive token bitmasks per finite-state machine (`FSM`) state and separating context-independent character tries from stack-dependent transitions,
engines (such as `SGLang` and `vLLM`, detailed in [Chapter 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) compute $M(s_t)$ on CPU in microseconds asynchronously alongside GPU Tensor-Core execution—guaranteeing $100\%$ syntactic validity (barring `max_tokens` cutoff) at near-zero decode overhead. For `RLVR` reasoning models, **structural tag switching** (`XGrammar`) keeps `<think>...</think>` reasoning completely unconstrained ($M(s_t) = \mathcal{V}$) and engages JSON `PDA`/`CFG` masks strictly inside `<tool_call>...</tool_call>` delimiters.

### Schema Complexity Pitfalls

1. **Combinatorial DFA State Explosion**:
   Deeply nested `anyOf`/`oneOf` unions, wide numeric bounded regexes, or large `minItems`/`maxItems` cardinalities trigger exponential automaton state blowup during compilation,
   spiking Time To First Token (`TTFT`, [Chapter 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) or exhausting host RAM.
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
   Selection traverses from root state $s_0$ using **Upper Confidence Trees (UCT)** (evaluating any unvisited child action with $N(s, a) = 0$ first before applying the exploration bonus) or AlphaZero-style prior-guided **PUCT** weighted by policy probability $P_\theta(a \mid s)$:

$$
a^*_{\mathrm{UCT}} = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c \sqrt{\frac{\ln N(s)}{N(s, a)}} \right], \qquad a^*_{\mathrm{PUCT}} = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c_{\mathrm{puct}} P_\theta(a \mid s) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]
$$

where $Q(s, a)$ blends deterministic test pass rates with value critiques and $N(s, a)$ counts state-action visits.
Because backtracking requires restoring prior world states, LATS applies strictly to **reversible or snapshotable environments** (ephemeral container snapshots, SQL savepoints)—never live external side-effect APIs.

| Controller | LLM Calls / Run ($b$ = Branching, $D$ = Depth) | Handles Mid-Flight Surprises | Reversible Env Needed? | Canonical Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **ReAct** | $O(T)$ | Immediately every turn | No | Interactive debugging, live API diagnostics |
| **Plan-and-Execute** | $1\text{–}3$ plan + $O(m)$ worker | Via explicit Replanner trigger | No | Multi-stage reporting, structured ETL workflows |
| **Reflexion** | $K \times O(T)$ trials | Across trials via critique buffer | Idempotent / resettable test | Automated bug repair, complex query synthesis |
| **LATS / MCTS** | $O(b \cdot D)$ per rollout | Global multi-branch lookahead | **Yes (strictly required)** | Competitive programming, formal theorem proving |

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
   Prefix KV caches (`RadixAttention`, [Chapter 4.5](../04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md)) reuse prefill tensors if and only if leading tokens match **byte-for-byte**.
   Keep the system prompt and canonically sorted tool definitions immutable at index `0`, treat the turn list as **append-only**,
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

### Prompt Caching Unit Economics in Multi-Turn Agents

Suppose a $T$-turn agent starts with a frozen initial prefix of length $L_{\mathrm{prefix}}$ (system prompt + sorted tool schemas + user brief) and appends $\Delta L$ new tokens (assistant tool invocation + bounded observation) after each turn.
At turn $t \in \{1, \dots, T\}$, prompt length is $L_t = L_{\mathrm{prefix}} + (t - 1)\Delta L$, producing **quadratic cumulative input volume**:

$$
L_{\mathrm{cum}}(T) = \sum_{t=1}^{T} L_t = T L_{\mathrm{prefix}} + \frac{T(T - 1)}{2}\Delta L
$$

Let $c_{\mathrm{in}}$ denote the base uncached input token rate, $\gamma_{\mathrm{write}} \in [1.0, 1.25]$ the cache-write fee multiplier on newly prefilled tokens, and $\gamma_{\mathrm{hit}} \in [0.10, 0.25]$ the cached-read discount multiplier on byte-identical prefix hits.
While a cache-thrashing trajectory (mutating message `0` or dropping turn `1` via a naive sliding window) pays full prefill cost $C_{\mathrm{uncached}}(T) = c_{\mathrm{in}} L_{\mathrm{cum}}(T)$, an **append-only KV-stable trajectory** writes each token once and reads prior prefixes at discount $\gamma_{\mathrm{hit}}$:

$$
C_{\mathrm{cached}}(T) = c_{\mathrm{in}} \left[ \gamma_{\mathrm{write}}\Big(L_{\mathrm{prefix}} + (T - 1)\Delta L\Big) + \gamma_{\mathrm{hit}}\left((T - 1)L_{\mathrm{prefix}} + \frac{(T - 1)(T - 2)}{2}\Delta L\right) \right]
$$

For a $T = 25$-turn coding/analytics session with $L_{\mathrm{prefix}} = 16{,}000$ and $\Delta L = 1{,}000$ ($L_{\mathrm{cum}} = 700{,}000$ input tokens), only $40{,}000$ tokens are newly written while $660{,}000$ hit the prefix cache.
At $\gamma_{\mathrm{hit}} = 0.10$ and $\gamma_{\mathrm{write}} \in [1.0, 1.25]$, effective billed input drops to $106{,}000\text{--}116{,}000$ token-equivalents—cutting session input cost by **$6.03\text{--}6.60\times$** (and **$6.31\text{--}6.86\times$** at $L_{\mathrm{prefix}} = 32{,}000$, or **$7.5\text{--}8.3\times$** across $50$-turn sessions), whereas mid-prompt edits or per-turn FIFO sliding windows shift token offsets and forfeit $100\%$ of prefix reuse.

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
    # Keyed by (tool_name, idem_key) -> (args_sha256, cached_json_envelope)
    _idempotency_cache: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    @staticmethod
    def _parse_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
        if raw_args is None:
            return {}, None
        if isinstance(raw_args, dict):
            return raw_args, None
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return None, f"Malformed JSON arguments string: {exc.msg}"
            if isinstance(parsed, dict):
                return parsed, None
            return None, "Decoded JSON arguments must be a JSON object."
        return None, f"Unsupported arguments payload type: {type(raw_args).__name__}"

    def _dispatch(
        self,
        name: str,
        args: dict[str, Any],
        args_hash: str,
        idem_key: str | None,
    ) -> str:
        spec = self._tools.get(name)
        if spec is None:
            return json.dumps({
                "ok": False,
                "error_code": "UNKNOWN_TOOL",
                "recovery_hint": f"Choose one of: {sorted(self._tools)}",
            })

        if spec.mutates_state and not idem_key:
            return json.dumps({
                "ok": False,
                "error_code": "MISSING_IDEMPOTENCY_KEY",
                "recovery_hint": "State-mutating tools require a non-empty 'idempotency_key' parameter.",
            })

        cache_slot = (name, str(idem_key)) if (spec.mutates_state and idem_key) else None
        if cache_slot is not None and cache_slot in self._idempotency_cache:
            cached_hash, cached_envelope = self._idempotency_cache[cache_slot]
            if cached_hash != args_hash:
                return json.dumps({
                    "ok": False,
                    "error_code": "IDEMPOTENCY_KEY_CONFLICT",
                    "recovery_hint": "Reuse idempotency_key only for identical arguments; mint a fresh key for modified parameters.",
                })
            return cached_envelope

        try:
            raw_out = spec.fn(**args)
        except (TypeError, ValueError, KeyError) as exc:
            return json.dumps({
                "ok": False,
                "error_code": "SCHEMA_OR_VALUE_ERROR",
                "message": str(exc),
                "expected_parameters": spec.json_schema,
            })
        except Exception as exc:  # Broad catch converts runtime/IO faults into self-healing observations
            return json.dumps({
                "ok": False,
                "error_code": "TOOL_EXECUTION_ERROR",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "recovery_hint": "Inspect error details, adjust inputs, or fall back to an alternative tool.",
            })

        # Check payload length BEFORE single-pass JSON envelope encoding to prevent broken mid-escape slices
        raw_rendered = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, default=str)
        if len(raw_rendered) > spec.max_output_chars:
            envelope = json.dumps({
                "ok": True,
                "truncated": True,
                "total_chars": len(raw_rendered),
                "preview": raw_rendered[: spec.max_output_chars],
                "recovery_hint": "Apply narrower filters or paginate with limit/cursor.",
            })
        else:
            envelope = json.dumps({"ok": True, "result": raw_out}, default=str)

        if cache_slot is not None:
            self._idempotency_cache[cache_slot] = (args_hash, envelope)
        return envelope

    def run(self, user_goal: str) -> str:
        tool_schemas = [
            {"name": s.name, "description": s.description, "parameters": s.json_schema}
            for s in sorted(self._tools.values(), key=lambda s: s.name)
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

            name = str(call.get("name", ""))
            parsed_args, parse_err = self._parse_arguments(call.get("arguments"))
            if parsed_args is None:
                obs = json.dumps({
                    "ok": False,
                    "error_code": "INVALID_ARGUMENTS_JSON",
                    "message": parse_err,
                    "recovery_hint": "Emit arguments as a valid JSON object matching the tool schema.",
                })
                messages.append({"role": "tool", "name": name, "content": obs})
                continue

            # Pop schema-level idempotency_key so clean_args matches spec.fn and canonical loop hashing
            clean_args = dict(parsed_args)
            idem_key = clean_args.pop("idempotency_key", None) or call.get("idempotency_key")
            canonical_payload = json.dumps({"name": name, "arguments": clean_args}, sort_keys=True, default=str)
            sig = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
            args_hash = hashlib.sha256(
                json.dumps(clean_args, sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()

            call_counts[sig] = call_counts.get(sig, 0) + 1
            if call_counts[sig] > self.max_duplicate_calls:
                obs = json.dumps({
                    "ok": False,
                    "error_code": "DUPLICATE_CALL_CIRCUIT_BREAKER",
                    "recovery_hint": "Identical (tool, arguments) call already tried; alter arguments or conclude.",
                })
            else:
                obs = self._dispatch(
                    name=name,
                    args=clean_args,
                    args_hash=args_hash,
                    idem_key=idem_key,
                )
            messages.append({"role": "tool", "name": name, "content": obs})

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
