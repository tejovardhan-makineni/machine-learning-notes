# Chapter 17: Agent-Computer Interfaces, Constrained Decoding, Planning Loops, and Multi-Tier Memory

During the first week of production traffic for an autonomous incident-debugging agent, finance alerts tripped before engineering alerts did: median inference spend reached \$4.80 per ticket, nearly nine times the capacity plan. Inspecting the telemetry exposed two interacting systems defects. First, a single line at the top of the system prompt—`f"Current UTC time: {datetime.now():%Y-%m-%d %H:%M:%S}"`—mutated the timestamp starting at byte offset `18` (seconds digits at bytes `35–36`) inside KV block `0` of message `0` on every turn, invalidating `100%` of the serving cluster's `RadixAttention` prefix KV cache (Chapter 16) across all $25$ turns and forcing the cluster to re-prefill $1.4\text{ million}$ cumulative input tokens (\$4.20 in uncached input plus \$0.60 in output) per session. Second, whenever a SQL diagnostic tool failed, it dumped a raw $90$-line database traceback; the agent repeatedly retried the exact same malformed query until exhausting its $25$-step ceiling because the runtime's duplicate-call detector hashed the entire raw `tool_call` payload—including a freshly minted per-turn `call_id` UUID that guaranteed every identical retry produced a distinct SHA-256 digest.

An LLM becomes an operational software agent only when stochastic token generation is coupled deterministically to external execution engines and multi-horizon state. Even though frontier models increasingly internalize multi-step tool selection and error recovery directly into policy weights through **Multi-Turn Tool-Integrated Verifiable-Reward RL (`RLVR`)** (Chapter 14), production reliability still lives or dies in four runtime subsystems: **grammar-constrained structured decoding**, **poka-yoke Agent-Computer Interface (`ACI`) contracts**, **closed-loop reasoning and tree-search controllers**, and **KV-prefix-preserving multi-tier memory**.

## 17.1 Grammar-Constrained Decoding and Schema Pitfalls

Downstream SQL engines, compilers, and REST microservices demand syntactically exact payloads rather than best-effort Markdown fences. Prompt instructions alone always leave non-zero probability mass on unescaped quotation marks, trailing commas, or hallucinated parameter names, and even a $0.5\%$ per-turn syntax error rate compounds into frequent failures over multi-turn trajectories.

**Constrained decoding** enforces formal language membership directly inside the autoregressive sampling loop. Given a target JSON Schema or domain-specific language, a grammar compiler lowers the specification into either a **Deterministic Finite Automaton (`DFA`)** for regular non-recursive schemas or a **Pushdown Automaton (`PDA`)** backed by a **Context-Free Grammar (`CFG`)** $G = (V, \Sigma, R, S)$ when recursive structures are permitted. Because byte-pair encoding (`BPE`, Chapter 13) vocabularies $\mathcal{V}$ contain multi-character subword tokens that straddle structural delimiters—such as `": [` or `},`—modern structured-decoding runtimes (`XGrammar`, `Outlines`, `Guidance`, integrated natively into `SGLang` and `vLLM` in Chapter 16) pre-index vocabulary tokens against automaton states offline. At decode step $t$ in parser state $s_t$, let $M(s_t) \subseteq \mathcal{V}$ denote the subset of tokens forming valid grammatical continuations. Raw model logits $z_t \in \mathbb{R}^{|\mathcal{V}|}$ are masked prior to temperature scaling $\tau$:

$$
\tilde{z}_{t,v} = \begin{cases} z_{t,v} & \text{if } v \in M(s_t) \\ -\infty & \text{if } v \notin M(s_t) \end{cases}, \qquad p(y_t = v \mid y_{<t}, x) = \frac{\exp(\tilde{z}_{t,v} / \tau)}{\sum_{u \in \mathcal{V}} \exp(\tilde{z}_{t,u} / \tau)}
$$

By separating context-independent character tries from stack-dependent transitions and caching packed token bitmasks per `FSM` state, the host CPU computes $M(s_t)$ asynchronously in single-digit microseconds while GPU Tensor Cores execute the forward pass—guaranteeing $100\%$ syntactic validity (barring `max_tokens` truncation) at near-zero `TPOT` overhead.

When serving `RLVR` reasoning policies (Chapter 14), however, enforcing a rigid JSON `DFA`/`CFG` mask from decode token `0` suppresses free-form `<think>...</think>` scratchpad deduction and degrades multi-step parameter synthesis. Modern engines (`XGrammar` structural tags in `SGLang` and `vLLM`) solve this via **`<think>`-to-`CFG` structural tag switching**: generation proceeds completely unconstrained ($M(s_t) = \mathcal{V}$) inside `<think>...</think>` and conversational preamble spans, activating the JSON `PDA`/`CFG` bitmask *strictly* upon encountering an opening `<tool_call>` tag and releasing it at `</tool_call>`. Agents thus retain full unconstrained test-time reasoning expressivity while still guaranteeing $100\%$ schema-valid tool payloads at the execution boundary.

Syntactic validity does not, however, protect against poorly engineered schemas, which fail in three characteristic ways. First, **combinatorial `DFA` state explosion** occurs when schemas combine deeply nested `anyOf`/`oneOf` unions, wide bounded numeric regular expressions, or large `minItems`/`maxItems` repetition bounds; compilation latency spikes `TTFT` by seconds or exhausts host DRAM, so production tool schemas stay flat and defer cross-field semantic invariants (`start_date < end_date`) to deterministic post-parse code checks. Second, **reasoning starvation from key ordering** arises because causal attention generates JSON keys strictly left-to-right: placing `"approve_refund": boolean` *ahead* of `"policy_analysis": string` forces the policy to commit to an irreversible boolean decision in a single token before expending test-time reasoning compute, whereas ordering rationale and evidence fields first restores full chain-of-thought conditioning. Third, **forced hallucination from missing escape hatches** occurs whenever required facts are absent from context and a rigid schema (`{"customer_id": integer}`) leaves zero grammatical path to express uncertainty, coercing probability mass onto fabricated sentinel integers (`0` or `12345`); every tool contract should therefore provide an explicit discriminated union (`status: "ready" | "missing_context"`).

## 17.2 Poka-Yoke Agent-Computer Interface (ACI) Engineering

Borrowing the manufacturing principle of *poka-yoke* (mistake-proofing), **Agent-Computer Interface (`ACI`)** engineering shapes tool signatures, state semantics, and error feedback around the cognitive failure modes of autoregressive models. Across software-engineering and enterprise benchmarks, tightening ACI ergonomics consistently delivers larger end-to-end accuracy gains than swapping in a larger foundation checkpoint.

Consider code-editing tools: asking an LLM to emit unified diff headers (`@@ -42,7 +42,9 @@`) against relative file paths fails frequently because subword tokenizers do not count line numbers natively. Replacing line-offset diffs with a poka-yoke tool requiring **absolute paths** and exact, unique `target` and `replacement` text blocks verified for uniqueness prior to disk mutation eliminates off-by-one corruption entirely. Similarly, network timeouts during state-mutating calls (`POST /issue_refund`) cause naive retry loops to double-charge or double-refund customers unless every mutating tool mandates an explicit `idempotency_key: str` whose cached receipt is replayed safely on duplicate delivery.

| ACI Engineering Principle | Fragile Anti-Pattern | Production Poka-Yoke Design |
| :--- | :--- | :--- |
| **Mistake-Proof Signatures** | Relative paths + line-number offset diffs (`@@ -42,7 +42,9 @@`) where models miscount lines | Require **absolute paths** and unique `target` / `replacement` blocks validated prior to write |
| **Idempotency Contracts** | Retrying `POST /refund` after timeout double-refunds the customer | Mandate `idempotency_key: str` on every state-mutating tool; reject parameter mismatches |
| **Self-Healing Diagnostics** | Dumping 90-line Python stack traces or bare `HTTP 400 Bad Request` strings | Compact JSON envelope with `error_code`, violated constraint, and valid enum/column hints |
| **Bounded Pagination** | Returning $50{,}000$ SQL rows or unstripped HTML DOM trees into working context | Hard cap ($4\text{--}12\text{ KB}$ or $100$ rows) with `truncated: true`, `total_count`, and `next_cursor` |

When errors do occur, feeding raw stack traces back into working memory wastes thousands of tokens and distracts future attention heads; self-healing ACI wrappers catch domain exceptions at the boundary and return compact recovery hints alongside expected schema parameters. Likewise, hard output ceilings with cursor metadata prevent a single unselective `SELECT *` query from overflowing the context window.

## 17.3 Closed-Loop Controllers: ReAct, Plan-and-Execute, Reflexion, and LATS

Given user objective $u$ and registered toolset $\mathcal{T}$ over trajectory history $h_t = (u, r_1, a_1, o_1, \dots, r_{t-1}, a_{t-1}, o_{t-1})$, runtime controllers trade off sequential latency against global planning horizon across four canonical architectures.

**ReAct (Reason + Act + Observe)** interleaves an explicit verbal reasoning trace $r_t \sim \pi_\theta(\cdot \mid h_t)$, a grammar-constrained tool invocation $a_t \sim \pi_\theta(\cdot \mid h_t, r_t)$, and an environment observation $o_t = \mathcal{E}(a_t)$ on every turn. ReAct adapts immediately to surprising runtime outputs, making it the default workhorse for interactive log triage and live diagnostics, yet suffers local greedy myopia when trajectories stretch beyond fifteen steps. **Plan-and-Execute** (and **ReWOO**, which substitutes symbolic variable placeholders across tool steps) separates strategic decomposition from tactical execution: a frontier planner emits an explicit subgoal DAG $P_0 = (g_1, \dots, g_m)$, fast worker calls discharge individual steps, and a dynamic **Replanner** $\mathcal{R}(P_k, o_{1:k})$ fires only when an intermediate postcondition fails.

When an objective binary or scalar verifier $V(\tau_k) \in \{0, 1\}$ is available—such as a compiler exit status or unit-test suite—**Reflexion** wraps an actor loop across episodic trials: upon failure, a critic prompt distills the execution trace and test failure into a concise root-cause post-mortem $c_k = \mathrm{Reflect}(\tau_k, \text{error}_k)$ stored in a sliding episodic buffer $\mathcal{M}_{\mathrm{refl}}$, steering trial $k + 1$ via $\pi_\theta(a_t \mid h_t, \mathcal{M}_{\mathrm{refl}})$ as verbal reinforcement without weight updates.

For high-stakes combinatorial synthesis where single trajectories get trapped in dead-end designs, **Language Agent Tree Search (`LATS`)** embeds LLM thought-and-action expansion inside Monte Carlo Tree Search (`MCTS`). Starting from root world state $s_0$, selection descends the tree using either **Upper Confidence Trees (`UCT`)**—expanding any unvisited child action with $N(s, a) = 0$ first before applying the logarithmic exploration bonus—or AlphaZero-style prior-guided **`PUCT`** weighted by the policy's action probability $P_\theta(a \mid s)$:

$$
a^*_{\mathrm{UCT}} = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c \sqrt{\frac{\ln N(s)}{N(s, a)}} \right], \qquad a^*_{\mathrm{PUCT}} = \arg\max_{a \in \mathcal{A}(s)} \left[ Q(s, a) + c_{\mathrm{puct}} P_\theta(a \mid s) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]
$$

Here $Q(s, a)$ aggregates backpropagated test pass rates and value critiques across $N(s, a)$ state-action visits. Because exploring alternative branches requires restoring world state $s$ without lingering side effects, `LATS` applies strictly to **reversible or snapshotable environments**—ephemeral container filesystems, git commits, or database savepoints—and must never run directly against live external mutation APIs.

| Controller | LLM Calls / Run ($b$ = Branch, $D$ = Depth) | Adapts to Mid-Flight Surprises | Reversible Env Required? | Canonical Production Workload |
| :--- | :---: | :---: | :---: | :--- |
| **ReAct** | $O(T)$ | Immediately every turn | No | Interactive debugging, live API diagnostics |
| **Plan-and-Execute** | $1\text{--}3$ plan + $O(m)$ worker | Via explicit Replanner trigger | No | Multi-stage reporting, structured ETL pipelines |
| **Reflexion** | $K \times O(T)$ trials | Across trials via critique buffer | Idempotent / resettable test | Automated bug repair, complex SQL synthesis |
| **LATS / MCTS** | $O(b \cdot D)$ per rollout | Global multi-branch lookahead | **Yes (strictly required)** | Competitive algorithms, formal theorem proving |

## 17.4 Multi-Tier Agent Memory and Quadratic Prompt-Caching Economics

Long-horizon agents prevent context bloat and cross-session amnesia by partitioning state across four specialized memory tiers rather than accumulating raw transcripts indefinitely:

```mermaid
flowchart LR
    Prefix["Frozen Prefix: System Prompt + Sorted Schemas (Cached KV)"] --> WM["Working Memory: Append-Only Turn Log + Scratchpad"]
    WM --> Policy["LLM Controller (ReAct / Planner)"]
    Policy -->|"Grammar-Constrained Call"| ACI["Poka-Yoke ACI Executor"]
    ACI -->|"Bounded JSON Observation"| WM
    WM <-->|"Cosine + Recency + Salience"| Ep["Episodic Memory (Past Trajectories & Reflections)"]
    WM <-->|"Bitemporal Graph Upsert"| Sem["Semantic Memory (Consolidated Facts & Profiles)"]
    Proc["Procedural Memory (Verified Code Skills & SOPs)"] -->|"Hydrated at Session Start"| Prefix
```

**Working memory** manages the active context window. Because `RadixAttention` prefix caches (Chapter 16) reuse precomputed KV blocks if and only if leading token IDs match **byte-for-byte**, working memory must freeze the system prompt and canonically sorted tool schemas at index `0`, treat the turn history as strictly **append-only**, and trigger context compaction only at high-watermark occupancy (typically $80\%$ of window budget) by summarizing older middle turns into a stable checkpoint block rather than sliding a per-turn `FIFO` window. **Episodic memory** persists timestamped session digests and Reflexion post-mortems across runs, scoring candidate memories $m$ at query time $t$ by blending semantic cosine similarity, exponential recency decay, and outcome salience:

$$
\mathrm{Score}(m \mid q, t) = \alpha \cos(\mathbf{e}_q, \mathbf{e}_m) + \beta \exp\!\left(-\lambda (t - t_m)\right) + \gamma \cdot \mathrm{salience}(m)
$$

**Semantic memory** distills durable user preferences and domain facts into structured records or bitemporal triples $(h, r, t, [t_{\mathrm{valid}}, t_{\mathrm{expired}}])$, running explicit conflict-resolution jobs so updated facts expire superseded entries rather than surfacing contradictory chunks side-by-side. **Procedural memory** codifies *how* tasks are solved—curated operational runbooks (`SKILL.md`), validated few-shot exemplars, and unit-tested helper scripts hydrated into the session prefix when matching workflows start.

### Worked Numerical Example 17.1 — 25-Turn Quadratic Prompt-Caching Unit Economics

To quantify why our opening incident burned \$4.80 per ticket—and how ACI pagination plus KV-prefix stability eliminate over $90\%$ of that spend—model a $T$-turn agent starting with a frozen prefix of $L_{\mathrm{prefix}}$ tokens (system prompt, sorted tool schemas, and task brief) and appending $\Delta L$ new tokens (assistant tool call plus bounded observation) after each completed turn. At turn $t \in \{1, \dots, T\}$, active prompt length is $L_t = L_{\mathrm{prefix}} + (t - 1)\Delta L$, yielding **quadratic cumulative input volume**:

$$
L_{\mathrm{cum}}(T) = \sum_{t=1}^{T} L_t = T L_{\mathrm{prefix}} + \frac{T(T - 1)}{2}\Delta L
$$

In the opening unpaginated incident ($T = 25$, bloated tool catalog $L_{\mathrm{prefix}} = 32{,}000$, raw stack-trace growth $\Delta L = 2{,}000$), cumulative input reached $L_{\mathrm{cum}}(25) = 25(32{,}000) + 300(2{,}000) = \mathbf{1{,}400{,}000\text{ tokens}}$ (\$4.20 uncached input at \$3.00 per $10^6$ tokens). Let $c_{\mathrm{in}}$ denote the base uncached input token price, $\gamma_{\mathrm{write}} \in [1.0, 1.25]$ the cache-write multiplier charged once on newly prefilled tokens, and $\gamma_{\mathrm{hit}} \in [0.10, 0.25]$ the cached-read multiplier charged on byte-identical prefix hits. Any trajectory that mutates message `0` forfeits $100\%$ of prefix reuse and pays full uncached prefill $C_{\mathrm{uncached}}(T) = c_{\mathrm{in}} L_{\mathrm{cum}}(T)$. By contrast, an **append-only KV-stable trajectory** writes each token into the cache once ($L_{\mathrm{prefix}} + (T - 1)\Delta L$ total writes across $T$ turns) and reads all previously cached prefixes at discount $\gamma_{\mathrm{hit}}$:

$$
C_{\mathrm{cached}}(T) = c_{\mathrm{in}} \left[ \gamma_{\mathrm{write}}\Big(L_{\mathrm{prefix}} + (T - 1)\Delta L\Big) + \gamma_{\mathrm{hit}}\left((T - 1)L_{\mathrm{prefix}} + \frac{(T - 1)(T - 2)}{2}\Delta L\right) \right]
$$

Evaluate the remediated $T = 25$-turn paginated baseline ($L_{\mathrm{prefix}} = 16{,}000$ tokens after schema pruning and $\Delta L = 1{,}000$ tokens/turn under bounded ACI envelopes):

1. **Cumulative Input Volume**: $L_{\mathrm{cum}}(25) = 25(16{,}000) + \frac{25 \times 24}{2}(1{,}000) = 400{,}000 + 300{,}000 = \mathbf{700{,}000\text{ input tokens}}$ ($2\times$ smaller than the $1.4\text{M}$-token unpaginated incident before caching even applies).
2. **Cache Partitioning**: Only $16{,}000 + 24(1{,}000) = \mathbf{40{,}000\text{ tokens}}$ are newly prefilled across the entire session, whereas $700{,}000 - 40{,}000 = \mathbf{660{,}000\text{ tokens}}$ ($94.3\%$ of volume!) hit the `RadixAttention` prefix cache.
3. **Billed Cost Reduction**: At $\gamma_{\mathrm{hit}} = 0.10$, effective billed volume drops to $1.0(40{,}000) + 0.10(660{,}000) = \mathbf{106{,}000\text{ token-equivalents}}$ when $\gamma_{\mathrm{write}} = 1.0$ (**$6.60\times$ savings**), or $1.25(40{,}000) + 0.10(660{,}000) = \mathbf{116{,}000\text{ token-equivalents}}$ when $\gamma_{\mathrm{write}} = 1.25$ (**$6.03\times$ savings**, or **$6.31\times\text{--}6.86\times$** at $L_{\mathrm{prefix}} = 32{,}000$, and **$7.5\times\text{--}8.3\times$** across $50$-turn sessions).

## 17.5 Reference Implementation: Hardened ACI Registry and Bounded ReAct Executor

Listing 17.1 implements a production-hardened `BoundedReActExecutor` that freezes canonically sorted tool schemas and `system_prompt` at index `0`, pops schema-level `"idempotency_key"` out of `parsed_args` into `clean_args` prior to hashing and function dispatch, rejects mutating calls missing an idempotency key with `"MISSING_IDEMPOTENCY_KEY"`, truncates oversized payloads *prior* to single-pass JSON serialization, and hashes strictly canonicalized `(name, clean_args)` pairs so per-turn `call_id` or `idempotency_key` metadata cannot bypass the duplicate-call circuit breaker.

### Listing 17.1 — Typed Poka-Yoke ACI Registry and KV-Prefix-Preserving BoundedReActExecutor

```python
# Listing 17.1: Typed Poka-Yoke ACI registry and KV-prefix-preserving BoundedReActExecutor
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
        except Exception as exc:
            return json.dumps({
                "ok": False,
                "error_code": "TOOL_EXECUTION_ERROR",
                "exception_type": type(exc).__name__,
                "message": str(exc),
                "recovery_hint": "Inspect error details, adjust inputs, or fall back to an alternative tool.",
            })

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


if __name__ == "__main__":
    ledger: list[int] = []

    class ScriptedModel:
        def __init__(self, turns: list[dict[str, Any]]) -> None:
            self._turns = list(turns)

        def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
            return self._turns.pop(0)

    turns = [
        {"role": "assistant", "tool_call": {"call_id": "c1", "name": "refund", "arguments": {"cents": 500}}},
        {"role": "assistant", "tool_call": {"call_id": "c2", "name": "refund", "arguments": {"cents": 500, "idempotency_key": "k1"}}},
        {"role": "assistant", "tool_call": {"call_id": "c3", "name": "refund", "arguments": {"cents": 500, "idempotency_key": "k2"}}},
        {"role": "assistant", "content": "done"},
    ]
    ex = BoundedReActExecutor(model=ScriptedModel(turns), system_prompt="Frozen prefix", max_duplicate_calls=2)
    ex.register(ToolSpec("refund", "Issue refund", {"type": "object"}, lambda cents: ledger.append(cents) or "ok", mutates_state=True))
    msgs_capture: list[dict[str, Any]] = []
    orig_gen = ex.model.generate
    ex.model.generate = lambda m, tools: (msgs_capture.clear(), msgs_capture.extend(m), orig_gen(m, tools))[2]  # type: ignore[method-assign]
    assert ex.run("Refund 500") == "done" and ledger == [500]
    tool_codes = [json.loads(m["content"]).get("error_code") for m in msgs_capture if m["role"] == "tool"]
    assert tool_codes == ["MISSING_IDEMPOTENCY_KEY", None, "DUPLICATE_CALL_CIRCUIT_BREAKER"]
```

> **Production Postmortem — Per-Turn Call IDs Defeating Loop Circuit Breakers and Dynamic Timestamps Thrashing Prefix Caches:** In the \$4.80-per-ticket incident that opened this chapter, two subtle serializer bugs interacted catastrophically. First, a Python dictionary comprehension built `tools` from an unordered `set` of plugin descriptors while prepending a second-granularity timestamp to message `0`; even when no timestamp changed within the same second, non-deterministic tool ordering shuffled JSON schema tokens across worker processes, driving cluster-wide `RadixAttention` cache hit rates from $93\%$ down to $0\%$. Second, the loop guard hashed `json.dumps(assistant_turn["tool_call"], sort_keys=True)` verbatim. Because the model provider attached a unique `"call_id": "call_abc..."` to every invocation, twenty consecutive identical failing SQL queries produced twenty distinct digests and bypassed `max_duplicate_calls = 2`. Sorting tool schemas deterministically by name, moving session timestamps into the initial user turn, and popping `"idempotency_key"` before hashing `{"name": name, "arguments": clean_args}` restored a $94\%$ prefix-cache hit rate, halted stuck queries on attempt three, and dropped median ticket cost from \$4.80 to \$0.34.

## Key Engineering Takeaways

1. **Enforce Syntax at the Logit Layer, Semantics in Code:** Use `FSM`/`CFG` token masking ($-\infty$ on invalid continuations) with `<think>`-to-`<tool_call>` structural tag switching for $100\%$ valid JSON without starving reasoning, keep schemas flat, order rationale fields *ahead* of terminal decisions, and include discriminated-union escape hatches for missing context.
2. **Invest in Poka-Yoke ACI Contracts:** Absolute file paths, exact `target`/`replacement` blocks, mandatory `idempotency_key` slots on mutating calls, structured self-healing error hints, and hard output pagination eliminate the majority of single-agent tool failures.
3. **Match Controller Search Depth to Environment Reversibility:** Default to bounded ReAct or Plan-and-Execute for live non-reversible APIs; deploy Reflexion when automated tests verify outcomes, and reserve `LATS` (`UCT`/`PUCT`) strictly for snapshotable environments.
4. **Treat Byte-Identical Prefix Stability as a Core Financial Invariant:** Freeze `system_prompt` and sorted tool schemas at index `0` and append turns monotonically so $O(T^2)$ cumulative token volume executes at $90\%$ prefix-cache read discounts.

Even a perfectly prefix-cached, poka-yoke single-agent loop eventually hits two harder scaling limits once tasks span dozens of files or organizational boundaries: exponential multi-step error decay ($p^k$) and working-memory attention dilution. Chapter 18 derives the mathematics of verification-gated multi-agent orchestration and introduces `CodeAct`, `MCP`, and `A2A`.

## Exercises

**Exercise 17.1 (Multi-Turn Prompt-Caching Break-Even and Prefix-Invalidation Penalty):** Using the exact multi-turn cost equations $L_{\mathrm{cum}}(T)$ and $C_{\mathrm{cached}}(T)$ with base input price $c_{\mathrm{in}}$ of \$3.00 per $10^6$ tokens, cache-write multiplier $\gamma_{\mathrm{write}} = 1.25$, and cache-hit multiplier $\gamma_{\mathrm{hit}} = 0.10$, analyze an enterprise refactoring session of $T = 40$ turns with frozen prefix $L_{\mathrm{prefix}} = 24{,}000$ tokens and per-turn growth $\Delta L = 1{,}500$ tokens. Calculate (a) total cumulative input tokens $L_{\mathrm{cum}}(40)$, (b) uncached session input cost in USD with a dynamic message-`0` timestamp invalidating the full prefix on every turn, (c) append-only prefix-cached input cost $C_{\mathrm{cached}}(40)$ in USD and the resulting cost-reduction factor, and (d) the exact minimum turn count $T_{\min}$ at which $\gamma_{\mathrm{write}} = 1.25$ caching becomes strictly cheaper than uncached inference.

**Exercise 17.2 (LATS UCT versus PUCT Branch Selection Under Policy Priors):** At root snapshot state $s_0$ with total visit count $N(s_0) = 25$, a `LATS` coding controller compares three previously visited refactoring branches $(a_1, a_2, a_3)$ having empirical value estimates $Q(s_0, a) = (0.72, 0.68, 0.55)$, visit counts $N(s_0, a) = (16, 6, 3)$, and LLM policy prior probabilities $P_\theta(a \mid s_0) = (0.20, 0.65, 0.15)$. Compute the exact selection scores and chosen branch under (a) `UCT` with exploration constant $c = 1.0$ and (b) `PUCT` with $c_{\mathrm{puct}} = 1.5$. Explain why `PUCT` avoids wasting expensive container test rollouts on low-prior branches, and state why neither tree-search rule may be run directly against non-snapshotable external REST APIs.

**Exercise 17.3 (Schema Key Ordering and Duplicate-Call Canonicalization Audit):** Diagnose two production ACI regressions: (a) a constrained wire-transfer compliance tool defined with ordered JSON keys `{"approve_wire": boolean, "risk_tier": integer, "audit_rationale": string}` exhibits $22\%$ higher false approvals than an otherwise identical tool—explain the causal left-to-right autoregressive mechanism and write a corrected schema incorporating an explicit uncertainty escape hatch; (b) an executor hashes `hashlib.sha256(json.dumps(call, sort_keys=True).encode())` over raw provider `tool_call` payloads containing `"call_id"` and `"idempotency_key"`—explain why infinite duplicate loops never trip and specify the exact canonicalization rule used in Listing 17.1.
