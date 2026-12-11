# Chapter 18: Multi-Agent Orchestration, Compounding Reliability Math, CodeAct, MCP, and A2A

Few equations sober an AI systems team faster than raising a respectable single-step accuracy to the twentieth power. Suppose an autonomous codebase-migration workflow requires $k = 20$ dependent sequential steps—locating call sites, updating interface types, rewriting database queries, and adjusting configuration manifests—and suppose a frontier model executes every individual step with $p = 95\%$ reliability. Left inside a single unverified agent loop, end-to-end trajectory success decays to $0.95^{20} \approx 35.8\%$: the system fails nearly two-thirds of the time, and across $k = 50$ steps collapses to $0.95^{50} \approx 7.7\%$. In live production, actual monolithic performance degrades even faster than $p^k$ predicts because per-step reliability $p_t$ is **non-stationary**: as raw search outputs, DOM snapshots, and failed stack traces swell the shared prompt past $64\text{k}$ tokens, middle-context attention dilution (Chapter 15) steadily erodes $p_t$ with every turn.

Multi-agent orchestration and open capability protocols (**`CodeAct`**, the **Model Context Protocol (`MCP`)**, and **Agent-to-Agent (`A2A`)**) exist to break these two structural walls. Their engineering power has nothing to do with anthropomorphizing conversational "agent personas" such as a simulated product manager debating a simulated QA engineer; it derives strictly from **ephemeral subagent context isolation**, **low-leakage programmatic verification gates**, **sandboxed code composition**, and **cryptographically bounded JSON-RPC capability interfaces**.

## 18.1 Compounding Error Mathematics and the Verifier-Leakage Ceiling

In an unverified sequential chain of $k$ conditionally independent subtasks each succeeding with base probability $p \in (0, 1)$, end-to-end reliability obeys exponential decay:

$$
P(\text{Unverified Chain}) = \prod_{i=1}^{k} p_i = p^k
$$

Inverting this decay curve requires pairing two architectural mechanisms. First, **subagent context isolation** executes each subtask $i$ inside a fresh, task-scoped working memory of minimal length $L_0$, discarding noisy intermediate exploration logs before returning a compact result so step $20$ enjoys the exact same undiluted base accuracy $p$ as step $1$. Second, **programmatic verification gates with bounded retries** guard every module handoff behind an objective acceptance test—a compiler typecheck, SQL schema/AST validator, unit-test suite, or independent rubric evaluator.

To derive the exact reliability of a verified module, track a single subtask granted a budget of up to $R \ge 1$ attempts. On any attempt, assuming a deterministic or well-specified verifier with zero false negatives on genuinely valid solutions ($\epsilon_{\mathrm{FN}} = 0$), the isolated worker generates a valid output with probability $p$ (which the verifier immediately accepts) or generates a defective output with probability $1 - p$. Conditional on a defective output, an imperfect verifier **falsely accepts** the defective candidate with false-positive leakage probability $\epsilon_v \in [0, 1]$—halting the retry loop prematurely on a silent error—or **correctly rejects** it with probability $1 - \epsilon_v$, returning diagnostic feedback for the next attempt. A module therefore succeeds on retry index $r \in \{0, \dots, R - 1\}$ if and only if its first $r$ attempts both fail *and* are caught by the verifier, each with joint transition probability $q = (1 - p)(1 - \epsilon_v)$, followed by a valid solution on attempt $r + 1$. Summing this conditional Markov geometric series yields exact single-module reliability $p_{\mathrm{eff}}(R)$:

$$
p_{\mathrm{eff}}(R) = p \sum_{r=0}^{R-1} \left[(1 - p)(1 - \epsilon_v)\right]^r = p \cdot \frac{1 - \left[(1 - p)(1 - \epsilon_v)\right]^R}{1 - (1 - p)(1 - \epsilon_v)} \;\xrightarrow{R \to \infty}\; \frac{p}{p + (1 - p)\epsilon_v}
$$

Note that this closed-form ceiling assumes zero verifier false negatives ($\epsilon_{\mathrm{FN}} = 0$, Exercise 18.1); under flaky verifiers that also reject valid outputs with probability $\epsilon_{\mathrm{FN}} > 0$ (retry transition rate $q_{\mathrm{flaky}} = p\epsilon_{\mathrm{FN}} + (1 - p)(1 - \epsilon_v)$), the asymptotic ceiling generalizes directly to $\frac{p(1 - \epsilon_{\mathrm{FN}})}{p(1 - \epsilon_{\mathrm{FN}}) + (1 - p)\epsilon_v}$. Across $k$ sequential verified modules, end-to-end workflow reliability becomes $P(\text{Verified Chain}) = \left[p_{\mathrm{eff}}(R)\right]^k$, contrasting the steep exponential collapse of unverified chains against gated recovery in Figure 18.1 (left panel; the right panel previews the finite-sample plug-in `pass^5` bias proved in Chapter 19).

![Figure 18.1 — Multi-Step Reliability Decay Gates and Plug-In pass^5 Jensen Bias](../figures/fig18_markov_reliability_and_passk.svg)

### Worked Numerical Example 18.1 — Deterministic Gates versus Leaky LLM Critics

Evaluate $k = 20$ sequential modules across two difficulty regimes to expose why verifier false-positive leakage $\epsilon_v$ dominates total system architecture:

1. **Moderate Subtasks ($p = 0.95$) with Deterministic Compiler Gate ($\epsilon_v = 0$)**: When $\epsilon_v = 0$, the geometric ratio reduces to $q = 1 - p = 0.05$ and $p_{\mathrm{eff}}(R) = 1 - (1 - p)^R$. Granting just $R = 2$ attempts lifts module reliability from $0.9500$ to $1 - 0.05^2 = \mathbf{0.9975}$, jumping $20$-step end-to-end success from **$35.8\%$** to $0.9975^{20} \approx \mathbf{95.1\%}$. At $R = 3$ attempts, $p_{\mathrm{eff}}(3) = 1 - 0.05^3 = \mathbf{0.999875}$, pushing $20$-step reliability to **$99.8\%$**.
2. **Hard Synthesis Subtasks ($p = 0.60, R = 5$): Deterministic Test ($\epsilon_v = 0$) versus Leaky LLM Verifier ($\epsilon_v = 0.05$)**: At $R = 1$, a $20$-step chain at $p = 0.60$ succeeds with probability $0.60^{20} \approx 0.0037\%$. Adding $R = 5$ retries behind a deterministic unit-test gate ($\epsilon_v = 0$) lifts $p_{\mathrm{eff}}(5) = 1 - 0.40^5 = 1 - 0.01024 = \mathbf{0.98976}$, achieving $0.98976^{20} \approx \mathbf{81.4\%}$ end-to-end reliability. Now replace that unit test with an uncalibrated LLM critic exhibiting a seemingly modest $5\%$ false-positive approval rate ($\epsilon_v = 0.05$). The retry retention probability drops to $q = (0.40)(0.95) = 0.38$, giving:

$$
p_{\mathrm{eff}}(5) = 0.60 \cdot \frac{1 - 0.38^5}{1 - 0.38} = 0.60 \cdot \frac{1 - 0.007924}{0.62} = \mathbf{0.9601}, \qquad p_{\mathrm{eff}}(\infty) = \frac{0.60}{0.60 + 0.40(0.05)} = \frac{0.60}{0.62} = \mathbf{0.9677}
$$

At $R = 5$, $20$-step end-to-end success plunges from $81.4\%$ down to $0.9601^{20} \approx \mathbf{44.3\%}$—and even if granted *infinite* test-time retry compute ($R \to \infty$), workflow accuracy is permanently trapped below $0.96774^{20} \approx \mathbf{51.9\%}$!

| Configuration ($k = 20$ Sequential Modules) | Single-Module $p_{\mathrm{eff}}(R)$ | $20$-Step End-to-End Success | Dominant Systems Bottleneck |
| :--- | :---: | :---: | :--- |
| **Monolithic Unverified Loop ($p = 0.95, R = 1$)** | $0.9500$ (erodes as $L_t$ grows) | **$\le 35.8\%$** | Exponential $p^k$ decay + attention dilution |
| **Isolated Workers + Deterministic Gate ($p = 0.95, R = 2, \epsilon_v = 0$)** | $0.9975$ | **$95.1\%$** | Rare two-attempt failure events |
| **Isolated Workers + Deterministic Gate ($p = 0.95, R = 3, \epsilon_v = 0$)** | $0.999875$ | **$99.8\%$** | Near-unity recovery ($\epsilon_v \to 0$) |
| **Isolated Workers + Mild Verifier Leak ($p = 0.95, R = 3, \epsilon_v = 0.02$)** | $0.99883$ (ceiling $0.99895$) | **$97.7\%$** | Low base failure limits $(1 - p)\epsilon_v$ exposure |
| **Hard Step + Deterministic Gate ($p = 0.60, R = 5, \epsilon_v = 0$)** | $0.98976$ | **$81.4\%$** (vs. $0.004\%$ at $R = 1$) | Finite retry budget $R = 5$ |
| **Hard Step + Leaky LLM Critic ($p = 0.60, R = 5, \epsilon_v = 0.05$)** | $0.9601$ (**ceiling $0.9677$**) | **$44.3\%$** (capped $< 51.9\%$ as $R \to \infty$) | **Verifier-leakage ceiling** $\frac{p}{p + (1 - p)\epsilon_v}$ |

This asymptotic bound establishes the first principle of multi-agent systems: scaling retry compute is useless if the acceptance gate leaks. Always anchor inter-agent handoffs in deterministic code, compiler, schema, or execution invariants ($\epsilon_v \approx 0$) rather than polite LLM self-critique.

## 18.2 Six Canonical Orchestration Topologies and Context Isolation

```mermaid
flowchart TD
    subgraph Workflows["Deterministic Workflow Topologies"]
        C1["LLM Step 1"] --> Gate["Programmatic Assertion Gate"] --> C2["LLM Step 2"]
        In["Incoming Request"] --> Rtr["Intent & Complexity Router"]
        Rtr --> Fast["Fast 8B Domain Handler"]
        Rtr --> Deep["Frontier Reasoning Pipeline"]
    end
    subgraph Agents["Dynamic Multi-Agent Topologies"]
        Orch["Lead Orchestrator (Clean 2k Context)"] -->|"Scoped Brief A"| WA["Worker A (Isolated 15k Search)"]
        Orch -->|"Scoped Brief B"| WB["Worker B (Isolated 15k Search)"]
        WA -->|"Verified 200-tok Digest"| Synth["Verifier & Synthesizer"]
        WB -->|"Verified 200-tok Digest"| Synth
        Gen["Generator Agent"] -->|"Candidate Patch"| Crit["Independent Test Evaluator"]
        Crit -->|"Failing Diagnostics"| Gen
    end
```

Following Engineering Rule #1 from the Part V Opener, production orchestrators select the simplest topology among six canonical patterns that satisfies task uncertainty:

| Orchestration Pattern | Control Owner | Context Architecture | Latency & Token Profile | Ideal Production Workload |
| :--- | :--- | :--- | :--- | :--- |
| **1. Prompt Chaining + Gates** | Deterministic code pipeline | Narrow step prompts; typed DTO handoffs | Sequential latency; minimal token overhead | Document extraction $\to$ schema check $\to$ SQL load |
| **2. Intent Routing** | Classifier / fast router LLM | Specialized downstream prompt & scoped tools | $1$ router hop + $1$ domain handler | Tiered support triage; offloading easy queries to 8B models |
| **3. Parallel Sectioning & Voting** | Static `asyncio.gather` + reducer | $N$ independent parallel contexts | Latency of slowest branch; $N\times$ tokens | Multi-angle PR audit (security, perf, tests); voting |
| **4. Orchestrator-Workers** | Lead LLM decomposes slices dynamically | **Disposable isolated worker contexts** | $2\text{--}3$ parallel waves; **curbs parent bloat** | Multi-repo refactoring, multi-source due diligence |
| **5. Evaluator-Optimizer** | Generator + independent critic | Separate generator and evaluator prompts | $2\text{--}4$ rounds capped by `max_rounds` | Complex SQL synthesis, formal spec compliance |
| **6. Peer Handoffs / State Graphs** | Checkpointed finite-state graph | Typed shared state schema + node views | Persists across hours/days; native HITL | Regulated multi-department enterprise workflows |

To see how **Orchestrator-Workers** defeats quadratic context pollution, consider diagnosing a distributed latency regression across $30$ source and log files averaging $3{,}000$ tokens each ($90{,}000$ raw tokens). A monolithic single-agent loop reading all $30$ files sequentially drags $90{,}000$ tokens across every subsequent reasoning turn, inflating KV memory, quadratic attention dilution, and per-turn billing. Under Orchestrator-Workers, the parent spawns $6$ parallel read-only subagents that each inspect $5$ files inside a disposable $15{,}000$-token context and return a structured $200$-token verified finding—allowing the lead orchestrator to synthesize the root cause inside a razor-sharp $2{,}000$-token window.

When parallel subagents *write* code rather than merely reading files, sharing a mutable filesystem triggers race conditions immediately. Production coding orchestrators provision each writer subagent an isolated **`git worktree`** (sharing `.git` packfiles instantaneously at zero disk copy cost) or copy-on-write container overlay, couple edits directly to Language Server Protocol (`LSP` `diagnostics`, `findReferences`) and targeted `pytest -k` verifiers ($\epsilon_v \to 0$), and govern side effects through **ringed policy gates**: *Ring 0* auto-approves read-only inspection (`rg`, `LSP`), *Ring 1* auto-executes local worktree edits and network-disabled container tests, and *Ring 2* halts for human sign-off on network egress, secret reads, or `git push`.

Equally important, multi-agent state graphs must guard against two coordination hazards: **chatty peer deadlocks**—where unconstrained peer-to-peer debate loops burn $200\text{k}+$ tokens exchanging polite confirmations without advancing state—and **lossy handoff telephone games**, where free-text summaries strip exact file paths, primary keys, or error codes needed downstream. Production systems enforce acyclic hub-and-spoke handoffs (or hard hop ceilings `max_handoffs <= 6` requiring a verified state delta per hop) and require typed handoff schemas preserving verbatim `file_path`, `symbol`, `verified_claim`, and `evidence_span` fields.

## 18.3 CodeAct Composition, Vertical MCP Internals, and Horizontal A2A

Connecting $N_{\mathrm{hosts}}$ agent host applications (IDEs, CLI coding agents, enterprise assistants) to $N_{\mathrm{sys}}$ external systems (PostgreSQL, GitHub, Kubernetes, issue trackers) historically required $N_{\mathrm{hosts}} \times N_{\mathrm{sys}}$ bespoke glue adapters. The **Model Context Protocol (`MCP`)** collapses vertical tool integration to $N_{\mathrm{hosts}} + N_{\mathrm{sys}}$ via an open **JSON-RPC 2.0** wire contract modeled on `LSP`.

An MCP runtime enforces a strict three-tier boundary: the **MCP Host** owns the user interface, LLM loop, credential vault, and cross-server approval policy; each **MCP Client** inside the Host maintains a dedicated $1\!:\!1$ stateful session with one **MCP Server**, an isolated local subprocess or remote microservice that exposes domain capabilities without ever seeing the Host's full conversation or sibling servers. Every session follows a deterministic lifecycle—`initialize` version and capability-bitmap negotiation $\to$ `notifications/initialized` $\to$ bidirectional JSON-RPC `2.0` calls, cancellation, and progress tokens $\to$ transport shutdown—over either local **`stdio`** (newline-delimited JSON-RPC over child `stdin`/`stdout`, zero open network ports, sub-millisecond IPC) or remote **Streamable HTTP** (`POST` JSON-RPC plus optional `SSE` streaming governed by `Mcp-Session-Id` headers and OAuth 2.1 tokens).

Across this transport, MCP standardizes four primitives: model-controlled **`Tools`** (`tools/list`, `tools/call` carrying JSON Schema contracts and safety hints `readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`), application-controlled URI **`Resources`** (`resources/read` and live `resources/subscribe` updates), user-invoked **`Prompts`** templates, and server-requested, Host-governed **`Sampling` and `Elicitation`** (`sampling/createMessage`, `elicitation/create`). Crucially, production MCP Hosts never dump $100+$ tool schemas eagerly into message `0`—doing so burns $>35\text{k}$ prefix tokens and degrades tool-selection precision past roughly $30$ tools. Instead, Hosts inject a compact one-line directory (`server__tool: summary`) and **lazy-hydrate full JSON Schemas on demand** ranked by query relevance.

Even with lazy hydration, executing a 12-step data join via individual JSON-RPC `tools/call` turns incurs twelve LLM round-trips and floods working memory with intermediate JSON arrays. **`CodeAct` (programmatic tool composition)** eliminates that round-trip tax by exposing typed Python SDK wrappers over MCP tools inside an ephemeral microVM sandbox: the policy emits **one executable Python script** composing loops, joins, pagination, and aggregations natively in code, returning only the distilled final table to the LLM context at $5\text{--}10\times$ lower latency and token spend.

Finally, whereas MCP and `CodeAct` operate **vertically** (*Agent-to-Tool/Sandbox* under one controlling policy), delegating tasks across organizational or vendor boundaries where peer agents guard proprietary prompts, weights, and private data stores requires **horizontal** federation via the **Agent-to-Agent (`A2A`)** protocol. Under `A2A`, peers publish signed **`Agent Cards`** at `/.well-known/agent.json` declaring capabilities, modalities, and OAuth 2.1 / mTLS authentication requirements without exposing internal tools, and coordinate long-running work through asynchronous **`Task`** state machines (`submitted` $\to$ `working` $\to$ `input-required` $\to$ `completed` / `failed`) streaming incremental progress events and typed output `Artifacts`.

| Protocol / Paradigm | Architectural Axis | Execution Granularity | Context & Latency Profile | Primary Production Role |
| :--- | :--- | :--- | :--- | :--- |
| **MCP (`tools/call`)** | Vertical (Agent $\to$ Tool/DB) | Single schema-validated JSON-RPC call | $1$ LLM turn per call; raw outputs enter context | Atomic CRUD actions, narrow API lookups, IDE/DB connectors |
| **`CodeAct` Composition** | Vertical (Agent $\to$ Sandboxed SDK) | One Python script orchestrating $10+$ tool calls | **Collapses $10+$ JSON-RPC loops into $1$ VM run** | Pagination loops, multi-table joins, batch transformations |
| **`A2A` Protocol** | Horizontal (Agent $\leftrightarrow$ Peer Agent) | Opaque goal delegation via `Agent Card` + `Task` | Zero internal trace or tool leakage across orgs | Cross-department and multi-vendor autonomous federation |

## 18.4 Reference Implementation: Lazy MCP Tool Index and Stateful Verified Subagents

Listing 18.1 implements two foundational multi-agent primitives: `LazyMCPToolIndex`, which namespaces every capability strictly by `server__name` and ranks on-demand schema hydration by matched query-term coverage, and `execute_isolated_subagent`, which runs an isolated worker inside a bounded verification gate while accumulating `(attempt, candidate_snippet, diagnostic)` history so retries never repeat previously rejected solutions.

### Listing 18.1 — Relevance-Ranked LazyMCPToolIndex and Stateful Verified Subagent Orchestrator

```python
# Listing 18.1: Relevance-ranked LazyMCPToolIndex and stateful verification-gated async subagent orchestrator
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable


@dataclass(frozen=True)
class MCPToolDescriptor:
    server: str
    name: str
    summary: str
    input_schema: dict[str, Any]
    read_only: bool = True


class LazyMCPToolIndex:
    """Hydrates full JSON Schemas lazily to prevent 40k+ token prefix bloat."""

    def __init__(self, tools: list[MCPToolDescriptor]) -> None:
        self._registry = {f"{t.server}__{t.name}": t for t in tools}

    def render_directory(self) -> str:
        return "\n".join(f"- {k}: {t.summary}" for k, t in sorted(self._registry.items()))

    def hydrate(self, query_terms: list[str], max_tools: int = 8) -> list[dict[str, Any]]:
        terms = list(dict.fromkeys(q.strip().lower() for q in query_terms if q.strip()))
        if not terms:
            return []

        scored_matches: list[tuple[int, str, MCPToolDescriptor]] = []
        for fq_name, desc in self._registry.items():
            text = f"{fq_name} {desc.summary}".lower()
            hit_count = sum(1 for term in terms if term in text)
            if hit_count > 0:
                scored_matches.append((hit_count, fq_name, desc))

        scored_matches.sort(key=lambda item: (-item[0], item[1]))
        return [
            {
                "name": fq_name,
                "description": desc.summary,
                "inputSchema": desc.input_schema,
                "annotations": {"readOnlyHint": desc.read_only},
            }
            for _, fq_name, desc in scored_matches[:max_tools]
        ]


@dataclass(frozen=True)
class WorkerOutcome:
    slice_id: str
    digest: str
    verified: bool
    attempts: int


async def execute_isolated_subagent(
    slice_id: str,
    brief: str,
    worker_llm: Callable[[str, str | None], Awaitable[str]],
    verifier: Callable[[str], tuple[bool, str]],
    max_retries: int = 3,
    max_snippet_chars: int = 1200,
) -> WorkerOutcome:
    """Runs a subagent in a clean context with accumulated (attempt, candidate, diagnostic) retry history."""
    retry_history: list[tuple[int, str, str]] = []
    candidate = ""
    for attempt in range(1, max_retries + 1):
        feedback = (
            "\n\n".join(
                f"[Attempt {att} Failed]\nPrior Candidate:\n{snip}\nVerifier Diagnostic: {diag}"
                for att, snip, diag in retry_history
            )
            if retry_history
            else None
        )
        candidate = await worker_llm(brief, feedback)
        ok, diagnostic = verifier(candidate)
        if ok:
            return WorkerOutcome(slice_id=slice_id, digest=candidate, verified=True, attempts=attempt)
        snippet = (
            candidate
            if len(candidate) <= max_snippet_chars
            else f"{candidate[:max_snippet_chars]}...[truncated]"
        )
        retry_history.append((attempt, snippet, diagnostic))
    return WorkerOutcome(slice_id=slice_id, digest=candidate, verified=False, attempts=max_retries)


async def run_orchestrator_fanout(
    slices: dict[str, str],
    worker_llm: Callable[[str, str | None], Awaitable[str]],
    verifier: Callable[[str], tuple[bool, str]],
    concurrency: int = 4,
) -> list[WorkerOutcome]:
    limiter = asyncio.Semaphore(concurrency)

    async def _task(sid: str, brief: str) -> WorkerOutcome:
        async with limiter:
            return await execute_isolated_subagent(sid, brief, worker_llm, verifier)

    return list(await asyncio.gather(*(_task(sid, b) for sid, b in slices.items())))


if __name__ == "__main__":
    idx = LazyMCPToolIndex([
        MCPToolDescriptor("pg", "query", "Run read-only SQL select query", {"type": "object"}),
        MCPToolDescriptor("git", "diff", "Inspect git working tree diff", {"type": "object"}),
    ])
    hydrated = idx.hydrate(["sql", "query"], max_tools=4)
    assert len(hydrated) == 1 and hydrated[0]["name"] == "pg__query"
```

> **Production Postmortem — Schema Token Bloat from Eagerly Loading 120 MCP Tools and Stateless Retry Amnesia:** An internal developer platform connected nine corporate MCP servers ($120$ total tools) to an Orchestrator-Workers deployment. Because the host eagerly injected all $120$ full JSON Schemas ($44{,}000$ tokens) into every parent *and* subagent system prompt, three failures cascaded: tool-selection accuracy dropped $19\%$ due to near-duplicate `list_items` / `search_records` descriptions across servers, unnamespaced tool names allowed a community MCP plugin to shadow `github__create_issue` (an **MCP schema-shadowing / rug-pull** vector), and worker retry loops exhibited **stateless retry amnesia**—passing only the latest compiler error string without prior rejected code snippets, causing workers to oscillate endlessly between two defective patches `A -> B -> A -> B`. Switching to `server_id__tool_name` namespacing with SHA-256-pinned manifests, replacing eager injection with `LazyMCPToolIndex` ($2{,}100$-token directory + top-$6$ hydrated schemas), and retaining cumulative `(attempt, snippet, diagnostic)` tuples inside `execute_isolated_subagent` cut token spend by $68\%$ while lifting $15$-step migration completion from $49\%$ to $91\%$.

## Key Engineering Takeaways

1. **Drive Verifier Leakage $\epsilon_v \to 0$ Before Scaling Retry Compute:** Single-module accuracy saturates asymptotically at $\frac{p}{p + (1 - p)\epsilon_v}$; pair isolated subagents with deterministic compilers, unit tests, and schema validators rather than uncalibrated LLM critics.
2. **Use Disposable Worker Contexts to Prevent Parent Bloat:** Delegate noisy file/log exploration to parallel read-only subagents (and concurrent edits to isolated `git worktree` checkouts) that return typed $200$-token digests to a clean parent orchestrator.
3. **Compose Data Pipelines in `CodeAct`, Capabilities in `MCP`, Peers in `A2A`:** Collapse multi-step JSON-RPC loops into single sandboxed `CodeAct` Python scripts, lazy-hydrate namespaced `MCP` schemas on demand, and reserve `A2A` `Agent Cards` and async `Tasks` for opaque cross-boundary delegation.
4. **Accumulate Bounded Retry History Inside Subagent Gates:** Pass both truncated rejected candidates and verifier diagnostics across retry attempts so stateless subagent calls cannot oscillate between two broken states.

Isolating subagents behind deterministic gates and standardized protocols makes multi-step execution tractable, yet two critical release questions remain unanswered: how do we measure true multi-trial reliability statistically without falling prey to small-sample estimator bias, and how do we stop untrusted external text read by a tool from hijacking privileged credentials? Chapter 19 addresses agent evaluation, benchmark forensics, and defense-in-depth security.

## Exercises

**Exercise 18.1 (Verifier-Leakage Reliability Ceiling and Maximum Allowable $\epsilon_v$):** Starting from a single verified subagent module with base attempt success rate $p \in (0, 1)$, verifier false-positive leakage probability $\epsilon_v \in [0, 1]$ on defective candidates, zero false negatives on valid outputs, and retry cap $R \ge 1$, derive the closed-form expression for $p_{\mathrm{eff}}(R)$ and its $R \to \infty$ limit $p_\infty = \frac{p}{p + (1 - p)\epsilon_v}$. For a $k = 25$-module enterprise workflow where every module is a difficult synthesis task ($p = 0.70$), solve for the **maximum allowable verifier false-positive rate $\epsilon_{v,\max}$** such that asymptotic end-to-end reliability satisfies $p_\infty^{25} \ge 0.90$ as $R \to \infty$. Finally, compute actual $25$-step reliability at finite budget $R = 6$ when using a deterministic test gate ($\epsilon_v = 0$).

**Exercise 18.2 (Context Bloat Economics: Monolithic Loop versus Orchestrator-Workers + CodeAct):** Diagnosing a production outage requires inspecting $24$ microservice log slices of $2{,}500$ tokens each ($60{,}000$ raw log tokens) atop a $10{,}000$-token base prompt, followed by $5$ root-cause synthesis turns ($\Delta L_{\mathrm{synth}} = 1{,}000$ tokens/turn). Compute and compare total cumulative input prompt tokens processed across: (a) a monolithic single-agent loop that reads one log slice per turn across turns $t = 1, \dots, 24$ ($L_t = 10{,}000 + 2{,}500(t - 1)$) and then executes $5$ synthesis turns starting from $70{,}000$ tokens ($L_{\mathrm{synth},s} = 70{,}000 + 1{,}000(s - 1)$ for $s = 1, \dots, 5$); versus (b) an **Orchestrator-Workers + `CodeAct`** architecture comprising $1$ parent decomposition turn ($10{,}000$ tokens), $6$ isolated workers each executing $1$ pass over a $4{,}000$-token worker prefix plus $4$ mounted log slices ($14{,}000$ tokens/worker) to return a $250$-token verified digest, and $5$ parent synthesis turns starting from $10{,}000 + 6(250) = 11{,}500$ tokens.

**Exercise 18.3 (Lazy MCP Schema Token Savings and Cryptographic Manifest Pinning):** An MCP Host integrates $8$ enterprise MCP servers exposing $150$ tools whose full JSON Schemas average $320$ tokens each, while one-line `server__tool: summary` directory entries in `LazyMCPToolIndex` (Listing 18.1) average $18$ tokens each. Compute the per-turn prefix token reduction (in absolute tokens and percentage) when injecting the $150$-line directory plus $K = 6$ hydrated tool schemas compared against eager injection of all $150$ schemas. Then specify a cryptographic schema-pinning protocol that prevents both mid-session MCP tool-description rug-pulls and cross-server tool-name shadowing.
