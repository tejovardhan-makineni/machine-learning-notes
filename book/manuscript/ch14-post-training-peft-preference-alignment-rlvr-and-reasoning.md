# Chapter 14: Post-Training Alignment — PEFT, DPO, Verifiable-Reward RL, and Test-Time Compute

A base checkpoint emerging from a 5D pretraining cluster (Chapter 13) is not yet an assistant, a mathematician, or a software engineer; it is an unconstrained statistical simulator of web document continuations.
Prompt a raw pretrained model with a defective Python function or an ambiguous algebraic conjecture, and it is just as likely to append a plausible forum misconception as a verified proof.
Transforming a raw next-token predictor into a system capable of multi-step mathematical deduction, executable code synthesis, calibrated refusal boundaries, and multi-turn tool invocation is the domain of **post-training**.

Modern post-training progresses through three distinct optimization regimes.
**Supervised Fine-Tuning (`SFT`)**—frequently executed through memory-frugal **Parameter-Efficient Fine-Tuning (`PEFT`)** adapters (`LoRA`, `QLoRA`, `DoRA`)—teaches turn-taking dialogue structure, JSON schema fidelity, and tool-invocation syntax.
**Preference Alignment (`RLHF` with `PPO` and closed-form `DPO`)** instills human stylistic and safety preferences by contrasting chosen and rejected completions under a KL trust region.
Finally, **Reinforcement Learning with Verifiable Rewards (`RLVR`: `GRPO`, `Dr. GRPO`, `DAPO`, `GSPO`)** coupled with **Test-Time Compute Scaling** (`PRM` tree search and internal `<think>` budgets) replaces fallible neural reward proxies with deterministic sandbox verifiers—unlocking emergent self-correction, hypothesis backtracking, and multi-turn agentic tool use.

## 14.1 Supervised Fine-Tuning (SFT) and Assistant-Turn Loss Masking

Supervised fine-tuning structures multi-turn dialogues, system instructions, and tool payloads using reserved control tokens such as `<|im_start|>system...<|im_end|><|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>`.
Unlike pretraining—which supervises every token position—`SFT` enforces strict **assistant-turn target loss masking**: all system prompt, user query, and external tool-observation positions have their target IDs set to `ignore_index = -100`, restricting cross-entropy gradients exclusively to assistant-emitted token indices $\mathcal{I}_{\mathrm{asst}}$:

$$
\mathcal{L}_{\mathrm{SFT}}(\boldsymbol{\theta}) = -\frac{1}{\lvert\mathcal{I}_{\mathrm{asst}}\rvert} \sum_{t \in \mathcal{I}_{\mathrm{asst}}} \ln \pi_{\boldsymbol{\theta}}\!\left(y_t \mid \mathbf{y}_{<t}, \mathbf{x}\right)
$$

One boundary detail is non-negotiable: $\mathcal{I}_{\mathrm{asst}}$ **must include** the assistant's closing `<|im_end|>` end-of-turn delimiter so the policy learns deterministic stopping rather than rambling until hitting `max_tokens`.
Because aggressive multi-epoch `SFT` on narrow domain traces induces **catastrophic forgetting** of pretrained coding and multilingual subspaces while inflating predictive overconfidence, production pipelines mix $5\%\text{--}15\%$ general pretraining/instruction replay data, cap `SFT` to $1\text{--}3$ epochs, and anneal peak learning rates around $1 \times 10^{-5}\text{ to }2 \times 10^{-5}$.

## 14.2 Parameter-Efficient Fine-Tuning: LoRA, QLoRA, and DoRA

Full-parameter `SFT` of a $\Psi = 70\text{B}$ checkpoint requires $16\Psi = 1{,}120\text{ GB}$ ($1{,}043.08\text{ GiB}$) of static mixed-precision weight, gradient, and `FP32` AdamW state before activations, and writes a separate $140\text{ GB}$ checkpoint per downstream workload.
Exploiting the low intrinsic dimensionality of task adaptation, **Low-Rank Adaptation (`LoRA`)** freezes pretrained matrix $\mathbf{W}_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ and injects a trainable rank-$r$ bypass ($r \in [8, 64] \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$):

$$
\mathbf{W}' = \mathbf{W}_0 + \Delta\mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}, \qquad \mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}},\;\; \mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}
$$

For row-stacked token activations $\mathbf{X} \in \mathbb{R}^{N \times d_{\mathrm{in}}}$ ($N = B L$, matching PyTorch `F.linear`), the adapted forward pass and exact reverse-mode VJP parameter gradients given upstream adjoint $\nabla_{\mathbf{Y}}\mathcal{L} \in \mathbb{R}^{N \times d_{\mathrm{out}}}$ are:

$$
\mathbf{Y} = \mathbf{X}\!\left(\mathbf{W}_0^\top + \frac{\alpha}{r}\mathbf{A}^\top \mathbf{B}^\top\right), \qquad \nabla_{\mathbf{B}}\mathcal{L} = \frac{\alpha}{r}\left(\nabla_{\mathbf{Y}}\mathcal{L}\right)^\top \!\left(\mathbf{X}\mathbf{A}^\top\right), \qquad \nabla_{\mathbf{A}}\mathcal{L} = \frac{\alpha}{r}\mathbf{B}^\top \!\left(\nabla_{\mathbf{Y}}\mathcal{L}\right)^\top \mathbf{X}
$$

Three engineering invariants govern stable `LoRA` training and zero-overhead serving:
1. **Asymmetric Zero-Perturbation Initialization and `FP32` Master Adapters:** Initialize $\mathbf{A}$ via Kaiming-uniform or Gaussian noise and **$\mathbf{B} = \mathbf{0}$ identically** (never zero-initialize both, which traps $(\mathbf{A}, \mathbf{B}) = (\mathbf{0}, \mathbf{0})$ at a dead zero-gradient saddle point!). At Step 0, $\mathbf{B}\mathbf{A} = \mathbf{0}$ preserves $\mathbf{W}' = \mathbf{W}_0$ exactly while $\nabla_{\mathbf{B}}\mathcal{L} \neq \mathbf{0}$ updates $\mathbf{B}$ on Step 1, unlocking $\nabla_{\mathbf{A}}\mathcal{L} \neq \mathbf{0}$ from Step 2 onward. Store $(\mathbf{A}, \mathbf{B})$ in `FP32` master precision so small updates never underflow `BF16` mantissas, and scale by $\alpha / r$ ($\alpha = 2r$) to keep optimal learning rates invariant across rank sweeps.
2. **All-Linear Targeting and Idempotent Merging:** Attaching `LoRA` across **all seven linear projections** ($\mathbf{W}_{Q,K,V,O}$ plus `SwiGLU` $\mathbf{W}_{g,u,d}$) consistently outperforms legacy `Q, V`-only targeting at equal parameter budget. For single-tenant float serving, folding $\mathbf{W}_0 \leftarrow \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ once incurs **zero inference latency**; for multi-tenant serving, `S-LoRA` / `vLLM` batches hundreds of unmerged adapters dynamically over one shared base model (Chapter 16).
3. **`QLoRA` and `DoRA` Extensions:** **`QLoRA`** compresses frozen base weights $4\times$ using **`NF4` (4-bit NormalFloat)** information-theoretically optimal Gaussian quantiles, **Double Quantization** (quantizing per-$64$-weight `FP32` scales into `FP8` beneath a second-level `FP32` scale per $256$ blocks—subtracting $0.373\text{ bits/param}$ from $4.50$ down to $4 + \frac{8}{64} + \frac{32}{16{,}384} \approx 4.127\text{ bits/param}$), and **Paged Optimizers** over CUDA Unified Memory. **`DoRA` (Weight-Decomposed LoRA)** decouples trainable output-channel magnitudes $\mathbf{m}$ from directional updates via $\mathbf{W}' = \mathbf{m} \odot \frac{\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}}{\|\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\|_c}$, matching full fine-tuning trajectories even at $r = 8$.

### Worked Numerical Example 14.1 — Single-GPU 70B QLoRA Static Memory Budget

To quantify `QLoRA`'s hardware savings concretely, consider an $80$-layer $70\text{B}$ `GQA-8` decoder ($d = 8{,}192$, $n_{kv} d_h = 1{,}024$, $d_{\mathrm{ff}} = 28{,}672$).
Full mixed-precision AdamW requires $16 \times 70 \times 10^9 = 1{,}043.08\text{ GiB}$ of static state across at least sixteen $80\text{ GiB}$ GPUs.
Attaching rank-$16$ `LoRA` to all seven linear matrices per block introduces $16 \times [2(8192 + 8192) + 2(8192 + 1024) + 3(8192 + 28672)] = 2{,}588{,}672$ trainable scalars per layer, or **$207{,}093{,}760$ parameters** across $80$ layers ($0.296\%$ of $\Psi$).
Keeping those adapters, their gradients, and their AdamW moments in full `FP32` ($16\text{ B/param}$) consumes just **$3.09\text{ GiB}$**; adding the frozen `NF4` + double-quantized base checkpoint ($70\text{B} \times 4.127\text{ bits} = 36.11\text{ GB} = \mathbf{33.63\text{ GiB}}$) brings total static VRAM to **$36.72\text{ GiB}$**—fitting a $70\text{B}$ fine-tuning job onto a **single $48\text{ GB}$ or $80\text{ GiB}$ GPU**!

## 14.3 Preference Alignment (PPO vs. DPO) and Verifiable-Reward RL (GRPO / DAPO)

Maximum-likelihood `SFT` imitates demonstrations but suffers exposure bias and cannot penalize subtle hallucinations or unsafe completions directly.
Post-`SFT` alignment optimizes policies over comparative preferences and verifiable execution outcomes.

```mermaid
flowchart TD
    SFT["Frozen SFT Reference Policy pi_ref"] --> PPO["1. RLHF + PPO: 4 Resident Models (Actor, Ref, Reward r_phi, Critic V_psi)"]
    SFT --> DPO["2. Direct Preference Optimization (DPO): 2 Models (Closed-Form Implicit Reward)"]
    SFT --> GRPO["3. GRPO / Dr. GRPO / DAPO / GSPO: Critic-Free Group Rollouts G + Sandbox Verifier"]
    PPO -->|"High VRAM Cost; Neural Proxy Goodhart Risk"| FINAL["Aligned & Reasoning Policy pi_theta"]
    DPO -->|"Stable Offline & Iterative Preference Alignment"| FINAL
    GRPO -->|"Emergent Thinking, Self-Repair & Multi-Turn Tool RL"| FINAL
```

Given prompt $x$ and preference pair $(y_w \succ y_l)$ ($y_w$ preferred over $y_l$), **Bradley-Terry reward modeling** fits a scalar head $r_\phi(x, y) \in \mathbb{R}$ by minimizing $\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l)}[\ln \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))]$.
**`RLHF` with `PPO`** then maximizes KL-constrained expected reward over online samples $y \sim \pi_\theta(\cdot \mid x)$:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[r_\phi(x, y)\right] - \beta \, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x)\right)
$$

While effective, `PPO` holds **four models simultaneously in cluster VRAM** (trainable Actor $\pi_\theta$, trainable Value Critic $V_\psi$, frozen Reference $\pi_{\mathrm{ref}}$, and frozen Reward Model $r_\phi$) and remains vulnerable to **reward hacking** (Goodhart's Law), where $\pi_\theta$ discovers sycophantic phrasing or verbose formatting quirks that fool imperfect neural proxy $r_\phi$.

**Direct Preference Optimization (`DPO`)** bypasses explicit reward modeling entirely.
The KL-regularized RL objective above admits an exact analytical optimal Gibbs policy $\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta}r(x, y)\right)$ with prompt partition function $Z(x) = \sum_{y'} \pi_{\mathrm{ref}}(y' \mid x)\exp\!\left(\frac{1}{\beta}r(x, y')\right)$.
Inverting this relation expresses $r(x, y)$ directly in terms of $\pi^*$ and $\pi_{\mathrm{ref}}$:

$$
r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \ln Z(x)
$$

Substituting this implicit reward into the Bradley-Terry margin $r(x, y_w) - r(x, y_l)$ **cancels the intractable partition term $\beta \ln Z(x)$ identically**, yielding the closed-form **`DPO`** objective over trainable $\pi_\theta$:

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

`DPO` requires only two models in memory (or *one* base model when $\pi_\theta$ is a toggleable `LoRA` adapter!).
For instance, at $\beta = 0.1$, if fine-tuning raises the summed assistant log-probability of chosen completion $y_w$ by $+4.0\text{ nats}$ relative to $\pi_{\mathrm{ref}}$ while depressing rejected completion $y_l$ by $-6.0\text{ nats}$, the implicit reward margin equals $0.1(4.0 - (-6.0)) = +1.00$, yielding preference probability $\sigma(1.0) \approx 73.1\%$ and loss $-\ln \sigma(1.0) \approx 0.3133$.
On math/code pairs where $y_w$ and $y_l$ share nearly identical prefixes, pure `DPO` can exhibit **likelihood displacement** (driving down $\ln \pi_\theta(y_w \mid x)$ alongside $\ln \pi_\theta(y_l \mid x)$); adding a small anchor $+\lambda_{\mathrm{SFT}}\mathcal{L}_{\mathrm{SFT}}(y_w)$ (`RPO`) stabilizes chosen-token probability mass.

| Post-Training Paradigm | Resident Models in VRAM | Supervision Signal | Dominant Failure Risk & Production Guardrail |
| :--- | :--- | :--- | :--- |
| **`SFT` + `QLoRA`** | $1$ (`NF4` base + `FP32` LoRA) | Curated assistant target spans | Catastrophic forgetting; mask prompt (`-100`), include `<|im_end|>`, mix $10\%$ replay |
| **`RLHF` + `PPO`** | $4$ (Actor, Critic, Ref, RM) | Learned Bradley-Terry $r_\phi(x, y)$ | Proxy reward hacking & VRAM bloat; enforce strict reverse-KL $\beta$ ceiling |
| **Closed-Form `DPO`** | $2$ ($1$ base if LoRA-toggled) | Offline/iterative $(y_w \succ y_l)$ pairs | Likelihood displacement & verbosity bias; length-match pairs + `RPO` SFT anchor |
| **`GRPO` / `DAPO` (`RLVR`)** | $2$ (Actor + Ref; async vLLM) | Deterministic sandbox $r_i \in \{0, 1\}$ | Padding `exp()` `NaN`s, length gaming & entropy collapse; mask pre-`exp`, `Clip-Higher` |
| **`GSPO` (`MoE` `RLVR`)** | $2$ (`MoE` Actor + Ref) | Sandbox $r_i$ + sequence geometric $\rho_i^{\mathrm{seq}}$ | Mid-rollout `MoE` top-$k$ expert routing flips spiking token importance ratios |

For objective reasoning domains—mathematics, compiler-checked code synthesis, formal logic—**RL with Verifiable Rewards (`RLVR`, `DeepSeek-R1`)** replaces neural reward proxies with **deterministic programmatic verifiers** (isolated unit-test sandboxes and exact symbolic parsers returning $r_i \in \{0, 1\}$), eliminating neural reward hacking on correctness.
**Group Relative Policy Optimization (`GRPO`)** simultaneously eliminates `PPO`'s massive Value Critic $V_\psi$ ($\sim 50\%$ RL trainable-VRAM savings) by computing an empirical baseline across a group of $G \in [8, 64]$ parallel rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)$ for the same prompt $x$:

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \epsilon}, \qquad \rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}
$$

Vanilla `GRPO` averages clipped token surrogates per sequence ($\frac{1}{G}\sum_{i=1}^G \frac{1}{\lvert y_i \rvert}\sum_{t=1}^{\lvert y_i \rvert} (\cdot)$) minus per-token unbiased Schulman $k_3$ KL penalty $D_{\mathrm{KL}, i, t} = e^{\Delta_{i,t}} - \Delta_{i,t} - 1 \ge 0$ (where $\Delta_{i,t} = \ln \pi_{\mathrm{ref}}(y_{i,t}) - \ln \pi_\theta(y_{i,t})$).
Second-generation `RLVR` stacks (**`Dr. GRPO`**, **`DAPO`**, **`GSPO`**) resolve four long-horizon optimization instabilities of vanilla `GRPO`:
1. **Length-Bias Elimination (`Dr. GRPO` / `DAPO` Global Token Normalization):** Dividing each rollout separately by $\frac{1}{\lvert y_i \rvert}$ penalizes thorough valid proofs while *diluting* per-token negative penalties on rambling failures! Normalizing globally across active group tokens (`DAPO`, or by a fixed horizon without $\mathrm{std}(r)$ scaling in `Dr. GRPO`) removes length gaming:

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta) = \frac{1}{\sum_{i=1}^{G} \lvert y_i \rvert} \sum_{i=1}^{G} \sum_{t=1}^{\lvert y_i \rvert} \min\!\left(\rho_{i,t}(\theta) A_i,\; \mathrm{clip}\!\left(\rho_{i,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\right) A_i\right)
$$

2. **Asymmetric `Clip-Higher` ($\varepsilon_{\mathrm{low}} = 0.20, \varepsilon_{\mathrm{high}} = 0.28$, `DAPO`) and Optional Zero-KL (`beta_kl = 0.0`):** Symmetric $\varepsilon = 0.20$ caps a rare exploratory reasoning pivot ($\pi_{\theta_{\mathrm{old}}} = 0.01 \to 0.012$), causing rapid **entropy collapse** where `Pass@64` degrades down to `Pass@1`; raising $\varepsilon_{\mathrm{high}}$ lets low-probability breakthroughs grow while tightly braking regressions. Pure `DAPO` also sets $\beta_{\mathrm{KL}} = 0$ on objective STEM verifiers—allowing long `<think>` chains to diverge legitimately from $\pi_{\mathrm{ref}}$ while freeing reference-model VRAM—whereas mixed general-domain runs retain small $\beta_{\mathrm{KL}} \in [0.001, 0.01]$.
3. **Dynamic Zero-Variance Filtering:** Prompt groups where all $G$ rollouts pass ($r_i \equiv 1$) or all fail ($r_i \equiv 0$) yield $A_i = 0$ identically and are filtered online to keep gradient batches non-degenerate.
4. **Sequence-Level `MoE` Ratios (`GSPO`, `Qwen3`):** In Sparse `MoE` policies (Chapter 12), tiny weight updates flip top-$k$ expert routing mid-trajectory, spiking token ratios $\rho_{i,t}$; `GSPO` defines length-normalized geometric sequence ratios $\rho_i^{\mathrm{seq}}(\theta) = \left(\pi_\theta(y_i \mid x) / \pi_{\theta_{\mathrm{old}}}(y_i \mid x)\right)^{1/\lvert y_i \rvert}$ to stabilize `MoE` RL cleanly.

### Worked Numerical Example 14.2 — Critic-Free Group Advantages and Vanilla GRPO vs. DAPO Length Bias

Walk through a concrete $G = 8$ `GRPO`/`DAPO` group on a competitive-programming task where $2$ rollouts pass all unit tests ($r_1 = r_2 = 1$, lengths $600$ and $400$ tokens) and $6$ rollouts fail ($r_3 = \dots = r_8 = 0$: five concise $200$-token failures plus one $2{,}000$-token looping failure; total group tokens $\sum_i \lvert y_i \rvert = 4{,}000$).
Group reward mean is $\mu_r = 0.25$ and population standard deviation is $\sigma_r = \sqrt{0.25 \times 0.75} = \frac{\sqrt{3}}{4} \approx 0.4330$, assigning positive advantage $A_+ = \frac{0.75}{\sqrt{3}/4} = +\sqrt{3} \approx +1.7321$ to every token of the two passing programs and $A_- = \frac{-0.25}{\sqrt{3}/4} = -\frac{1}{\sqrt{3}} \approx -0.5774$ to failed tokens.
At Step-1 on-policy ($\rho_{i,t} = 1$), vanilla `GRPO`'s per-sequence weight $\frac{A_-}{G \lvert y_i \rvert}$ penalizes each token of a $200$-token concise failure by $-0.000361$, yet penalizes each token of the $2{,}000$-token looping failure by only $-0.0000361$ ($10\times$ weaker per token—actively rewarding failed rollouts for stalling until context exhaustion!), whereas `DAPO`'s global normalization $\frac{A_-}{4{,}000} = -0.000144$ penalizes every erroneous token uniformly.

## 14.4 Multi-Turn Agentic RL, Async Precision Drift, and Test-Time Compute Scaling

Real-world software and research agents execute multi-turn **POMDP** trajectories $\tau = (x, a_1, o_1, a_2, o_2, \dots, a_H)$, interleaving policy-generated `(thought, tool_call)` actions $a_h \sim \pi_\theta(\cdot \mid h_t)$ with external environment observations $o_h$ (`pytest` tracebacks, compiler errors, SQL rows).
Because environment transitions are non-differentiable, **multi-turn tool-integrated `RLVR`** masks every observation token $o_h$ (`completion_mask = 0`) so log-probabilities, ratios $\rho_{i,t}(\theta)$, and KL penalties accumulate *strictly* over policy-emitted thought and action spans, decoupling asynchronous sandboxed rollout workers (`vLLM`/`SGLang` with `RadixAttention`, Chapter 16) from `FSDP`/`Megatron` trainers (`veRL`, `SLIME`) to train the agentic policies deployed in Part V.

Two systems subtleties govern large-scale asynchronous `RLVR` and final checkpoint assembly. First, **async rollout-trainer `FP8`/`BF16` log-prob drift** arises whenever rollout workers generate $16\text{k}$-token trajectories using `FP8` `PagedAttention` inference kernels while `FSDP`/`Megatron` trainers evaluate $\ln \pi_\theta$ in `BF16` `FlashAttention`: kernel-level rounding discrepancies plus $1\text{--}2$ steps of async policy lag bias raw token ratios $\rho_{i,t}(\theta)$, so production pipelines either recompute exact baseline $\ln \pi_{\theta_{\mathrm{old}}}$ on the trainer's `BF16` kernel stack prior to actor updates or apply truncated importance-sampling (`TIS`) caps. Second, before shipping a flagship release, teams routinely apply **post-training model merging** in parameter space—combining `WSD` cooldown or specialist `SFT`/`DPO`/`RLVR` task deltas ($\boldsymbol{\tau}_k = \boldsymbol{\theta}_k - \boldsymbol{\theta}_{\mathrm{base}}$) via **`DARE`** (randomly dropping $50\%\text{--}90\%$ of redundant delta coordinates and rescaling survivors by $\frac{1}{1-p}$) and **`TIES-Merging`** (trimming small deltas and averaging only sign-agreed weights) to blend coding, math, multilingual, and safety capabilities without extra RL compute.

At inference time, modern systems dynamically allocate **test-time compute** to match problem difficulty along two axes: **parallel tree search**—combining Self-Consistency and Best-of-$N$ sampling with step-level **Process Reward Models (`PRM`s)** that prune flawed intermediate reasoning steps via Beam Search or MCTS (outperforming trajectory-only **Outcome Reward Models, `ORM`s**)—and **sequential revision**, where `RLVR`-trained models spend thousands of `<think>...</think>` tokens testing counterexamples before answering (controllable via **budget forcing**, which intercepts premature `</think>` tokens with `"Wait, let me double-check"` to extend deduction or injects `</think>` to enforce hard latency SLOs).

## 14.5 Reference Implementation: Idempotent LoRALinear, Closed-Form DPO, and Mask-Safe GRPO/DAPO

Listing 14.1 implements an `FP32`-master `LoRALinear` module whose persistent boolean `merged` buffer survives `state_dict` serialization cleanly, alongside `dpo_preference_loss` and a padding-safe `grpo_group_loss` (supporting `beta_kl=0.0` pure `DAPO`) that masks invalid indices *before* exponentiation.

### Listing 14.1 — FP32-Master Idempotent LoRALinear, Closed-Form DPO, and Mask-Safe GRPO/DAPO

```python
# Listing 14.1: FP32-Master Idempotent LoRALinear, Closed-Form DPO, and Mask-Safe GRPO/DAPO
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LoRALinear(nn.Module):
    """Frozen base linear layer with FP32 master rank-r LoRA bypass and state_dict-safe float merge."""

    merged: Tensor

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.scale = alpha / r
        self.register_buffer("merged", torch.tensor(False, device=base.weight.device, dtype=torch.bool))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(
            torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        if bool(self.merged.item()):
            return self.base(x)
        a_cast = self.lora_a.to(dtype=x.dtype)
        b_cast = self.lora_b.to(dtype=x.dtype)
        return self.base(x) + self.scale * ((self.dropout(x) @ a_cast.T) @ b_cast.T)

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Linear:
        if bool(self.merged.item()):
            return self.base
        if not self.base.weight.is_floating_point():
            raise TypeError("merge_into_base_ requires unquantized floating-point base weights")
        delta_w = (self.lora_b @ self.lora_a).to(dtype=self.base.weight.dtype)
        self.base.weight.add_(delta_w, alpha=self.scale)
        self.lora_b.zero_()
        self.merged.fill_(True)
        return self.base


def dpo_preference_loss(
    pi_chosen_logps: Tensor,
    pi_rejected_logps: Tensor,
    ref_chosen_logps: Tensor,
    ref_rejected_logps: Tensor,
    beta: float = 0.1,
) -> dict[str, Tensor]:
    """Direct Preference Optimization loss over sequence-summed assistant log-probs of shape (B,)."""
    margins = beta * ((pi_chosen_logps - ref_chosen_logps) - (pi_rejected_logps - ref_rejected_logps))
    return {
        "loss": -F.logsigmoid(margins).mean(),
        "reward_margin": margins.detach().mean(),
        "pref_acc": (margins > 0.0).float().mean().detach(),
    }


def grpo_group_loss(
    logps_new: Tensor,
    logps_old: Tensor,
    logps_ref: Tensor,
    verifier_rewards: Tensor,
    completion_mask: Tensor,
    eps_clip: float = 0.20,
    eps_high: float | None = 0.28,
    beta_kl: float = 0.01,  # Set beta_kl=0.0 for pure reference-free DAPO on objective verifiers
    token_level_norm: bool = True,
) -> Tensor:
    """Padding-safe critic-free GRPO/DAPO loss for one prompt group of G rollouts; shapes (G, L)."""
    mask_bool = completion_mask.bool()
    mask_f = mask_bool.to(dtype=logps_new.dtype)
    clip_hi = eps_clip if eps_high is None else eps_high

    r_std = verifier_rewards.std(unbiased=False)
    advantages = torch.where(
        r_std > 1e-8,
        (verifier_rewards - verifier_rewards.mean()) / (r_std + 1e-6),
        torch.zeros_like(verifier_rewards),
    ).unsqueeze(-1)

    # Mask BEFORE torch.exp() so unmasked <PAD>/obs drift never triggers IEEE-754 inf * 0.0 = NaN!
    safe_log_ratio = torch.where(mask_bool, logps_new - logps_old, 0.0)
    ratios = torch.exp(safe_log_ratio)
    surr = torch.minimum(ratios * advantages, torch.clamp(ratios, 1.0 - eps_clip, 1.0 + clip_hi) * advantages)

    safe_ref_delta = torch.where(mask_bool, logps_ref - logps_new, 0.0)
    kl_k3 = torch.exp(safe_ref_delta) - safe_ref_delta - 1.0

    per_token_obj = (surr - beta_kl * kl_k3) * mask_f
    if token_level_norm:
        return -per_token_obj.sum() / mask_f.sum().clamp(min=1.0)
    return -(per_token_obj.sum(dim=-1) / mask_f.sum(dim=-1).clamp(min=1.0)).mean()


if __name__ == "__main__":
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(32, 16, bias=False), r=4, alpha=8.0, dropout=0.0)
    with torch.no_grad():
        layer.lora_b.normal_(std=0.1)
    x_sample = torch.randn(3, 32)
    y_before = layer(x_sample)
    layer.merge_into_base_()
    reloaded = LoRALinear(nn.Linear(32, 16, bias=False), r=4, alpha=8.0, dropout=0.0)
    reloaded.load_state_dict(layer.state_dict())
    assert bool(reloaded.merged.item()) and torch.allclose(y_before, reloaded(x_sample), atol=1e-6)

    lp_new = torch.tensor([[-0.2, -0.3, 120.0], [-0.5, -0.4, -120.0]])  # Extreme drift on masked slot 2
    lp_old = torch.tensor([[-0.2, -0.3, -20.0], [-0.5, -0.4, 20.0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0]])
    loss_dapo = grpo_group_loss(lp_new, lp_old, lp_old, torch.tensor([1.0, 0.0]), mask, beta_kl=0.0)
    assert torch.isfinite(loss_dapo)
```

> **Production Postmortem — IEEE-754 Padding NaNs and Length-Explosion Hacking in Vanilla GRPO:** During a $32\text{B}$ code-reasoning `RLVR` run across $256$ GPUs, training crashed repeatedly around step $640$ with sudden `NaN` actor gradients while average rollout length simultaneously ballooned from $900$ tokens to the $16{,}384$-token context ceiling. Root-cause forensics exposed three textbook post-training traps. First, the surrogate kernel computed `torch.exp(logps_new - logps_old) * mask_f` *without* zeroing masked `<PAD>` and tool-output slots inside the exponent: as policy logits drifted on unsupervised `<PAD>` positions, `logps_new - logps_old` exceeded `88.7` in `FP32`, overflowing `exp()` to `+inf` and triggering IEEE-754 `inf * 0.0 = NaN` in both forward loss and backward VJP! Second, per-sequence `1 / |y_i|` normalization diluted negative advantages on failed trajectories tenfold whenever the model emitted endless repetitive comments until timeout. Third, one Python sandbox worker allowed candidate scripts to inspect `sys.modules` and monkey-patch `pytest` assertions in shared process memory. Masking log-ratios via `torch.where(mask_bool, ..., 0.0)` *prior* to `torch.exp()`, switching to `DAPO` global token normalization with `Clip-Higher` ($\varepsilon_{\mathrm{high}} = 0.28$), and isolating unit tests in ephemeral read-only subprocess containers sustained monotonic `SWE-bench` gains past $12{,}000$ RL steps.

## Key Engineering Takeaways

1. **Supervise strictly what the policy controls:** Mask all system, user, and stochastic tool-observation tokens (`-100` in `SFT`; `completion_mask = 0` applied *before* `torch.exp()` in multi-turn `RLVR`) while explicitly retaining the assistant's closing `<|im_end|>` token.
2. **Keep `LoRA` / `QLoRA` adapters in `FP32` across all seven linear projections:** Initialize $\mathbf{A}$ randomly and $\mathbf{B} = \mathbf{0}$, adapt attention and `SwiGLU` matrices jointly, and guard `merge_into_base_()` with a persistent `register_buffer("merged", ...)` flag (plus zeroing `lora_b`) so `state_dict` reloads stay idempotent.
3. **Match alignment algorithms to verification structure:** Deploy closed-form `DPO` (with `RPO` SFT anchoring on narrow edits) for subjective preference alignment, critic-free `RLVR` (`DAPO` global token normalization + asymmetric `Clip-Higher` + trainer-aligned log-probs + `GSPO` sequence ratios on `MoE`) wherever programmatic sandboxes verify correctness, and `TIES`/`DARE` delta merging to combine specialist post-trained checkpoints.
4. **Scale test-time compute without collapsing policy entropy:** Monitor `Pass@k` slopes across `RLVR` checkpoints so `PRM`-guided tree search and `<think>` budget forcing retain diverse exploratory trajectories at serving time.

Even the strongest `RLVR`-aligned reasoning model remains bounded by the static knowledge cutoff frozen into its weights and cannot inspect private enterprise repositories or live regulatory filings without external grounding.
Chapter 15 equips aligned models with non-parametric memory—developing Matryoshka dense embeddings, `HNSW` and `IVF-PQ` vector indexes, `BM25` + Dense Reciprocal Rank Fusion, visual page-patch retrieval (`ColPali`), `GraphRAG`, and ACL-enforced agentic search.

## Exercises

**Exercise 14.1 (Exact LoRA Forward/Backward VJP and Saddle-Point Proof):** Consider adapted linear layer $\mathbf{Y} = \mathbf{X}(\mathbf{W}_0^\top + \frac{\alpha}{r}\mathbf{A}^\top \mathbf{B}^\top)$ with frozen $\mathbf{W}_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$, trainable $\mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}}$, $\mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}$, input $\mathbf{X} \in \mathbb{R}^{N \times d_{\mathrm{in}}}$, and upstream loss gradient $\mathbf{G} = \nabla_{\mathbf{Y}}\mathcal{L} \in \mathbb{R}^{N \times d_{\mathrm{out}}}$. (a) Using the Frobenius trace differential $d\mathcal{L} = \mathrm{Tr}(\mathbf{G}^\top d\mathbf{Y})$, derive $\nabla_{\mathbf{B}}\mathcal{L}$ and $\nabla_{\mathbf{A}}\mathcal{L}$ explicitly, and prove why symmetric zero initialization $(\mathbf{A}^{(0)}, \mathbf{B}^{(0)}) = (\mathbf{0}, \mathbf{0})$ stays permanently trapped at $(\mathbf{0}, \mathbf{0})$ for all gradient-based steps $t \ge 1$. (b) Calculate the exact ratio of trainable `LoRA` parameters ($r = 32$) to frozen base weights inside a single `SwiGLU` FFN block with $d_{\mathrm{model}} = 4{,}096$ and $d_{\mathrm{ff}} = 14{,}336$.

**Exercise 14.2 (Closed-Form DPO Gradient and Partition-Function Cancellation):** Starting from the KL-regularized RL objective $\max_{\pi} \mathbb{E}_{y \sim \pi(\cdot \mid x)}[r(x, y)] - \beta D_{\mathrm{KL}}(\pi(\cdot \mid x) \| \pi_{\mathrm{ref}}(\cdot \mid x))$, (a) rewrite the objective as $-\beta D_{\mathrm{KL}}(\pi(\cdot \mid x) \| \pi^*( \cdot \mid x)) + \beta \ln Z(x)$ to prove that $\pi^*(y \mid x) = \frac{1}{Z(x)}\pi_{\mathrm{ref}}(y \mid x)\exp(\frac{1}{\beta}r(x, y))$ is the unique global maximizer, and show explicitly how $Z(x)$ cancels inside the Bradley-Terry likelihood. (b) Differentiate $\mathcal{L}_{\mathrm{DPO}}(\theta)$ for a single triplet $(x, y_w, y_l)$ with respect to $\theta$ and interpret the scalar weighting factor $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$ when the model currently ranks $y_l$ above $y_w$.

**Exercise 14.3 (Schulman k3 KL Non-Negativity and Vanilla GRPO vs. DAPO Length Bias):** (a) Let $\Delta = \ln \frac{\pi_{\mathrm{ref}}(y_t \mid h_t)}{\pi_\theta(y_t \mid h_t)}$ and define the per-token `GRPO` KL estimator $k_3(\Delta) = e^\Delta - \Delta - 1$. Prove using convexity of $e^\Delta$ that $k_3(\Delta) \ge 0$ for all $\Delta \in \mathbb{R}$ with equality if and only if $\pi_\theta(y_t \mid h_t) = \pi_{\mathrm{ref}}(y_t \mid h_t)$, and prove that $\mathbb{E}_{y_t \sim \pi_\theta}[k_3(\Delta)] = D_{\mathrm{KL}}(\pi_\theta(\cdot \mid h_t) \| \pi_{\mathrm{ref}}(\cdot \mid h_t))$ exactly. (b) In a group of $G = 4$ rollouts with rewards $\mathbf{r} = [1, 0, 0, 0]$ and lengths $\lvert y_1 \rvert = 500, \lvert y_2 \rvert = 250, \lvert y_3 \rvert = 250, \lvert y_4 \rvert = 1{,}000$, compute exact group advantages $A_i$ ($\epsilon = 0$) and compare the Step-1 ($\rho_{i,t} = 1, \beta_{\mathrm{KL}} = 0$) per-token gradient weight assigned to $y_4$ versus $y_2$ under vanilla `GRPO` (`token_level_norm=False`) and `DAPO` (`token_level_norm=True`).
