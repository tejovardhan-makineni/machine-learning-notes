# Chapter 4.3: Post-Training: PEFT, RLHF, DPO, GRPO & Test-Time Compute

Autoregressive pretraining models the raw empirical distribution of internet documents—equally willing to complete a buggy code snippet, echo a forum fallacy, or continue an unsafe prompt.
**Post-training** converts a pretrained sequence completer into an aligned, instruction-following, tool-using reasoning engine through three successive stages: **Supervised Fine-Tuning (SFT)** (and parameter-efficient **PEFT** adapters), **Preference & Verifiable Reinforcement Learning (`RLHF`, `DPO`, `GRPO`/`DAPO`)**, and **Test-Time Compute & Multi-Turn Agentic RL** over structured reasoning trajectories.

---

## 1. Supervised Fine-Tuning (SFT) & Assistant-Turn Loss Masking

SFT structures multi-turn dialogues, system prompts, and tool interactions using dedicated control tokens (e.g., `<|im_start|>system...<|im_end|><|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>`).
Unlike pretraining—which scores every token—SFT enforces **assistant-turn target loss masking**: all system, user, and environment/tool-observation token positions have their target labels set to `ignore_index = -100`, restricting gradient updates exclusively to assistant completion tokens $\mathcal{I}_{\mathrm{asst}}$ (explicitly **including** the assistant's closing `<|im_end|>` token so the policy learns deterministic stopping!):

$$
\mathcal{L}_{\mathrm{SFT}}(\boldsymbol{\theta}) = -\frac{1}{|\mathcal{I}_{\mathrm{asst}}|} \sum_{t \in \mathcal{I}_{\mathrm{asst}}} \ln \pi_{\boldsymbol{\theta}}\!\left(y_t \mid \mathbf{y}_{<t}, \mathbf{x}\right)
$$

* **Catastrophic Forgetting & Calibration Drift**: Multi-epoch SFT on narrow domain tasks overwrites pretrained coding, math, and multilingual subspaces while inflating output overconfidence. Mitigate by mixing $5\%\text{--}15\%$ general instruction/pretraining replay data, capping training to $1\text{--}3$ epochs, and lowering peak learning rate to $1\times 10^{-5}\text{--}2\times 10^{-5}$.

---

## 2. Parameter-Efficient Fine-Tuning (PEFT): LoRA, QLoRA & DoRA

Full-weight SFT of a $70\text{B}$ model consumes $> 1.1\text{ TB}$ of static mixed-precision AdamW memory ($16\Psi$ bytes) and emits an unwieldy $140\text{ GB}$ checkpoint per customized workload.
Exploiting the low **intrinsic rank** of downstream weight updates, **Low-Rank Adaptation (LoRA)** freezes the pretrained matrix $\mathbf{W}_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ and trains a rank-$r$ residual bypass ($r \in [8, 64] \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$):

$$
\mathbf{W}' = \mathbf{W}_0 + \Delta \mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}, \qquad \mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}},\;\; \mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}
$$

For row-stacked input token activations $\mathbf{X} \in \mathbb{R}^{N \times d_{\mathrm{in}}}$ ($N = B L$, matching PyTorch `F.linear` and Chapters 4.1 & 4.5), the adapted forward projection and exact VJP parameter gradients given upstream adjoint $\nabla_{\mathbf{Y}}\mathcal{L} \in \mathbb{R}^{N \times d_{\mathrm{out}}}$ are:

$$
\mathbf{Y} = \mathbf{X}\!\left(\mathbf{W}_0^\top + \frac{\alpha}{r}\mathbf{A}^\top \mathbf{B}^\top\right) \in \mathbb{R}^{N \times d_{\mathrm{out}}}, \qquad \nabla_{\mathbf{B}}\mathcal{L} = \frac{\alpha}{r}\left(\nabla_{\mathbf{Y}}\mathcal{L}\right)^\top \left(\mathbf{X}\mathbf{A}^\top\right), \qquad \nabla_{\mathbf{A}}\mathcal{L} = \frac{\alpha}{r}\mathbf{B}^\top \left(\nabla_{\mathbf{Y}}\mathcal{L}\right)^\top \mathbf{X}
$$

* **Asymmetric Zero-Perturbation Initialization & `FP32` Master Adapters**:
  Initialize $\mathbf{A} \sim \mathcal{N}(0, \sigma^2)$ (or Kaiming uniform) and **$\mathbf{B} = \mathbf{0}$ identically** (never initialize both to zero, which traps $(\mathbf{A}, \mathbf{B}) = (\mathbf{0}, \mathbf{0})$ at a zero-gradient saddle point!).
  At Step 0, $\mathbf{B}\mathbf{A} = \mathbf{0}$ guarantees $\mathbf{W}' = \mathbf{W}_0$ exactly, while $\nabla_{\mathbf{B}}\mathcal{L} = \frac{\alpha}{r}(\nabla_{\mathbf{Y}}\mathcal{L})^\top (\mathbf{X}\mathbf{A}^\top) \neq \mathbf{0}$ updates $\mathbf{B}$ on Step 1 (unlocking $\nabla_{\mathbf{A}}\mathcal{L} \neq \mathbf{0}$ from Step 2 onward).
  Keep trainable $(\mathbf{A}, \mathbf{B})$ in `FP32` master precision so small AdamW steps never underflow `BF16` mantissas, and scale by $\alpha / r$ (typically $\alpha = 2r$) to stabilize optimal learning rates across rank sweeps.
* **Target Layer Selection & Idempotent Zero-Latency Merging**:
  Adapting **all linear projections** ($\mathbf{W}_{Q,K,V,O}$ plus SwiGLU FFN $\mathbf{W}_{g,u,d}$ across all $N_{\mathrm{layers}}$ blocks) consistently outperforms legacy `Q, V`-only targeting at matched parameter count.
  For single-tenant unquantized float serving, folding $\mathbf{W}_0 \leftarrow \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ once incurs **zero inference latency overhead**; for multi-tenant serving, `vLLM` / `S-LoRA` multiplexes hundreds of $50\text{ MB}$ unmerged adapters over one shared frozen base batch ([Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)).
* **QLoRA (4-Bit Quantized LoRA)**:
  Compresses frozen base weights $4\times$ (enabling $70\text{B}$ fine-tuning inside $48\text{ GB}$ total VRAM; see quantization internals in [Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)) via three techniques:
  1. **`NF4` (4-Bit NormalFloat)**: Information-theoretically optimal $16$-bin quantile data type tailored to normally distributed neural weights $\mathcal{N}(0, 1)$, dequantized dynamically to `BF16` during forward/backward GEMMs while LoRA adapters remain in `FP32`.
  2. **Double Quantization**: Quantizes the per-$64$-weight `FP32` block scales themselves into `FP8` beneath a second-level `FP32` scale per $256$ blocks—subtracting $0.373\text{ bits/param}$ from $4.50$ to yield $4 + \frac{8}{64} + \frac{32}{16{,}384} \approx \mathbf{4.127\text{ bits/param}}$ ($36.11\text{ GB} = 33.63\text{ GiB}$ for a $70\text{B}$ checkpoint, plus $3.09\text{ GiB}$ `FP32` rank-$16$ LoRA state $= 36.72\text{ GiB}$ total static VRAM).
  3. **Paged Optimizers**: Leverages CUDA Unified Memory to page Adam optimizer states smoothly between GPU HBM and host CPU RAM during long-context activation spikes.
* **DoRA (Weight-Decomposed LoRA)**:
  Reparameterizes $\mathbf{W}' = \mathbf{m} \odot \frac{\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}}{\|\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\|_c}$ into a trainable row/output-channel magnitude vector $\mathbf{m}$ and directional low-rank adapter, matching full fine-tuning's magnitude-vs-direction learning trajectory even at $r = 8$.

---

## 3. Preference Alignment & Verifiable Reinforcement Learning

Maximum-likelihood SFT suffers from exposure bias and cannot learn *negative* constraints (what *not* to hallucinate or emit) from demonstrations alone.
Post-SFT alignment shifts from imitation to **preference optimization** and **verifiable reinforcement learning**.

```mermaid
flowchart TD
    SFT["Frozen SFT Reference Policy pi_ref"] --> PPO["1. RLHF + PPO: 4 Models in VRAM (Actor, Ref, Reward r_phi, Critic V_psi)"]
    SFT --> DPO["2. Direct Preference Optimization (DPO): 2 Models (Actor + Ref; Closed-Form Implicit Reward)"]
    SFT --> GRPO["3. GRPO / DAPO / GSPO + RLVR: Critic-Free Group Rollouts G + Programmatic Sandbox Verifier"]
    PPO -->|"High Complexity; Neural Reward Hacking Risk"| FINAL["Aligned & Reasoning Policy pi_theta"]
    DPO -->|"Stable Offline / Iterative Preference Alignment"| FINAL
    GRPO -->|"Emergent Thinking, Self-Repair & Multi-Turn Tool RL"| FINAL
```

### 3.1 Bradley-Terry Reward Modeling & RLHF with PPO

Given prompt $x$ and human/AI preference pair $(y_w \succ y_l)$ ($y_w$ chosen over $y_l$), a scalar **Reward Model** $r_\phi(x, y) \in \mathbb{R}$ is trained under the **Bradley-Terry** pairwise preference likelihood:

$$
\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\ln \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right]
$$

**RLHF with PPO** subsequently optimizes policy $\pi_\theta$ on online sampled completions $y \sim \pi_\theta(\cdot \mid x)$ to maximize expected reward regularized by a token-level reverse KL penalty to $\pi_{\mathrm{ref}}$:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[r_\phi(x, y)\right] - \beta \, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x)\right)
$$

* **Systems Cost & Reward Hacking**: PPO requires **four models resident in cluster VRAM** (trainable Actor $\pi_\theta$, trainable Value Critic $V_\psi$, frozen Reference $\pi_{\mathrm{ref}}$, and frozen Reward Model $r_\phi$). Furthermore, $r_\phi$ is an imperfect neural proxy: pushing optimization too far (small $\beta$) triggers **reward hacking** (Goodhart's Law), where $\pi_\theta$ exploits superficial formatting, sycophantic flattery, or excessive length that fool $r_\phi$.

### 3.2 Direct Preference Optimization (DPO): Exact Closed-Form Derivation

Rafailov et al. proved that the KL-regularized RL objective above admits a closed-form optimal Gibbs policy $\pi^*(y \mid x)$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y'} \pi_{\mathrm{ref}}(y' \mid x) \exp\!\left(\frac{1}{\beta} r(x, y')\right)
$$

Solving algebraically for $r(x, y)$ expresses any reward function directly via its optimal policy $\pi^*$ and prompt-only partition function $Z(x)$:

$$
r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \ln Z(x)
$$

Substituting this implicit reward into the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$ **cancels the intractable partition term $\beta \ln Z(x)$ identically**!
Replacing $\pi^*$ with trainable policy $\pi_\theta$ yields the **Direct Preference Optimization (DPO)** loss:

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left[\ln \sigma\!\left(\beta \ln \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \ln \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right]
$$

DPO eliminates both separate reward-model training and online value critics, requiring only **two models** ($\pi_\theta$ and $\pi_{\mathrm{ref}}$—or **one** base model in VRAM when $\pi_\theta$ is a toggleable LoRA adapter).

### 3.3 GRPO (Group Relative Policy Optimization) & RLVR (Verifiable Rewards)

For complex multi-step deduction (mathematics, code synthesis, formal logic, software engineering), **RL with Verifiable Rewards (RLVR, `DeepSeek-R1`)** replaces learned neural reward models with **deterministic programmatic verifiers** (unit-test execution sandboxes, compiler typecheckers, exact symbolic answer parsers returning $r_i \in \{0, 1\}$ plus structural format checks), eliminating neural reward hacking on correctness!

**Group Relative Policy Optimization (GRPO)** removes PPO's massive Value Critic $V_\psi$ ($\sim 50\%$ RL trainable-memory reduction) by estimating the baseline empirically across a group of $G$ parallel rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)$ ($G \in [8, 64]$) sampled for the same prompt $x$:

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \epsilon}
$$

Every token $t$ in completion $y_i$ receives group-normalized advantage $A_i$ inside a clipped importance-sampled surrogate objective with per-token Schulman $k_3$ KL regularization against $\pi_{\mathrm{ref}}$:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left(\min\!\left(\rho_{i,t}(\theta) A_i,\, \mathrm{clip}\!\left(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta D_{\mathrm{KL}, i, t}\!\left(\pi_\theta \| \pi_{\mathrm{ref}}\right)\right)
$$

where $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}$.

### 3.4 Post-GRPO RLVR Stabilization (`Dr. GRPO`, `DAPO` & `GSPO`)

Scaling vanilla GRPO across tens of thousands of long-CoT RL steps exposes four subtle optimization instabilities addressed by second-generation RLVR algorithms:

1. **Length-Bias Removal (`Dr. GRPO` / `DAPO` Global Token Normalization)**: Dividing each rollout separately by $\frac{1}{|y_i|}$ penalizes long valid proofs while *diluting* negative penalties on failed rollouts (encouraging the policy to ramble endlessly when losing!). Replacing per-sequence $\frac{1}{G}\sum_{i=1}^G \frac{1}{|y_i|}$ with a **global group token denominator** $\frac{1}{\sum_{i=1}^G |y_i|}\sum_{i=1}^G \sum_{t=1}^{|y_i|} (\cdot)$ (`DAPO`) or fixed max-token horizon (`Dr. GRPO`, which also omits $\mathrm{std}(r)$ division to avoid over-weighting trivial/impossible prompts) eliminates length gaming.
2. **Asymmetric `Clip-Higher` ($\varepsilon_{\mathrm{high}} > \varepsilon_{\mathrm{low}}$, `DAPO`)**: Symmetric clipping ($\varepsilon = 0.20$) caps a rare exploratory reasoning token ($\pi_{\theta_{\mathrm{old}}} = 0.01$) at $0.012$, starving low-probability "aha" pivot tokens and driving rapid **entropy collapse**. Decoupling bounds ($\varepsilon_{\mathrm{low}} = 0.20, \varepsilon_{\mathrm{high}} = 0.28$) lets positive-advantage exploratory tokens grow while tightly braking probability drops:

$$
\mathcal{J}_{\mathrm{DAPO}}(\theta) = \frac{1}{\sum_{i=1}^{G} |y_i|} \sum_{i=1}^{G} \sum_{t=1}^{|y_i|} \min\!\left(\rho_{i,t}(\theta) A_i,\; \mathrm{clip}\!\left(\rho_{i,t}(\theta),\, 1 - \varepsilon_{\mathrm{low}},\, 1 + \varepsilon_{\mathrm{high}}\right) A_i\right)
$$

3. **Dynamic Zero-Variance Group Filtering**: Groups where all $G$ rollouts succeed ($r_i \equiv 1$) or all fail ($r_i \equiv 0$) yield $A_i = 0$ identically; `DAPO` filters zero-variance groups online and continues sampling frontier prompts until assembling a full non-degenerate gradient batch.
4. **Sequence-Level Importance Ratios for MoE Stability (`GSPO`, `Qwen3`)**: In Sparse MoE models ([Chapter 4.1](./01-attention-mechanisms-and-transformer-architectures.md)), minor actor updates flip top-$k$ expert selections mid-rollout, causing extreme token-level ratio spikes $\rho_{i,t}(\theta)$ that collapse RL training. **Group Sequence Policy Optimization (`GSPO`)** defines the importance ratio at the sequence level via length-normalized geometric likelihood $\rho_i^{\mathrm{seq}}(\theta) = \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\mathrm{old}}}(y_i \mid x)}\right)^{1/|y_i|}$, stabilizing massive MoE RLVR runs without router-replay overhead.

---

## 4. Test-Time Compute Scaling & Multi-Turn Tool-Integrated Agentic RL

Rather than spending an identical fixed FLOP budget on `"2 + 2"` and a repository-wide bug fix, modern reasoning systems scale test-time and environment-interaction compute along three axes:

1. **Parallel Sampling & Step-Level Tree Search**:
   * **Chain-of-Thought (`CoT`) & Self-Consistency**: Samples $N$ diverse reasoning paths and selects the modal final answer via majority vote.
   * **Best-of-$N$ with ORM vs. PRM**: An **Outcome Reward Model (ORM)** scores only complete trajectories, whereas a **Process Reward Model (PRM)** scores the validity of *each intermediate reasoning step* $s_k$. PRMs power **step-level Beam Search and Monte Carlo Tree Search (MCTS)** to prune flawed algebraic/logical branches early, yielding steep log-linear accuracy gains up to $N = 64\text{--}256$.
2. **Sequential Revision, Thinking Tokens & Budget Forcing**:
   * RLVR policies autonomously allocate thousands of internal `<think> ... </think>` tokens to hypothesis generation, counterexample testing, and self-repair before emitting a concise user-facing answer.
   * **Budget Forcing**: At serving time, intercepting premature `</think>` tokens and appending `"Wait, let me double-check this step"` forces extended reasoning compute, whereas injecting `</think>` enforces deterministic latency ceilings.
3. **Multi-Turn Tool-Integrated Agentic RL (Bridge to [Part V](../05-agentic-ai-systems/README.md))**:
   * Real-world coding, search, and data-science agents operate over multi-turn Partially Observable Markov Decision Process (**POMDP**) trajectories $\tau = (x, a_1, o_1, a_2, o_2, \dots, a_H)$, alternating policy-generated `(thought, tool_call)` segments $a_h \sim \pi_\theta(\cdot \mid h_t)$ with external environment observations $o_h$ (sandbox `pytest` tracebacks, `ripgrep` hits, SQL results).
   * Because environment transitions are stochastic and non-differentiable, multi-turn RLVR **masks all environment observation tokens $o_h$ (`completion_mask = 0`)** while computing log-probabilities, importance ratios $\rho_{i,t}(\theta)$, and KL penalties strictly over policy-emitted thought and action tokens, rewarded by end-of-episode sandbox verification.
   * Production agentic RL frameworks (`veRL`, `SLIME`, `OpenRLHF`) decouple asynchronous sandboxed rollout workers (`vLLM`/`SGLang` with `RadixAttention` prefix caching, [Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)) from `FSDP`/`Megatron` trainer GPUs—training the tool-use policies orchestrated in [Part V](../05-agentic-ai-systems/README.md).

---

## 5. Reference Implementation: `FP32`-Master Idempotent `LoRALinear` + DPO & Mask-Safe GRPO

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LoRALinear(nn.Module):
    """Frozen base linear layer with FP32 master rank-r LoRA bypass and state_dict-safe weight merge."""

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
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))  # B = 0 ensures exact W' == W_0 at Step 0

    def forward(self, x: Tensor) -> Tensor:
        if bool(self.merged.item()):
            return self.base(x)
        lora_a = self.lora_a.to(dtype=x.dtype)
        lora_b = self.lora_b.to(dtype=x.dtype)
        adapter_out = (self.dropout(x) @ lora_a.T) @ lora_b.T
        return self.base(x) + self.scale * adapter_out

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Linear:
        if bool(self.merged.item()):
            return self.base
        if not self.base.weight.is_floating_point():
            raise TypeError("merge_into_base_ is only valid for unquantized floating-point base weights")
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
    """Direct Preference Optimization (DPO) loss over sequence-summed assistant log-probs of shape (B,)."""
    chosen_implicit_r = beta * (pi_chosen_logps - ref_chosen_logps)
    rejected_implicit_r = beta * (pi_rejected_logps - ref_rejected_logps)
    margins = chosen_implicit_r - rejected_implicit_r
    loss = -F.logsigmoid(margins).mean()
    accuracy = (margins > 0.0).float().mean().detach()
    return {"loss": loss, "reward_margin": margins.detach().mean(), "pref_acc": accuracy}


def grpo_group_loss(
    logps_new: Tensor,
    logps_old: Tensor,
    logps_ref: Tensor,
    verifier_rewards: Tensor,
    completion_mask: Tensor,
    eps_clip: float = 0.2,
    eps_high: float | None = None,
    beta_kl: float = 0.01,
    token_level_norm: bool = True,
) -> Tensor:
    """Mask-safe critic-free GRPO/DAPO loss for one prompt group of G rollouts; shapes (G, L)."""
    mask_bool = completion_mask.bool()
    mask_f = mask_bool.to(dtype=logps_new.dtype)
    clip_hi = eps_clip if eps_high is None else eps_high

    r_std = verifier_rewards.std(unbiased=False)
    advantages = torch.where(
        r_std > 1e-8,
        (verifier_rewards - verifier_rewards.mean()) / (r_std + 1e-6),
        torch.zeros_like(verifier_rewards),
    )
    adv_t = advantages.unsqueeze(-1)

    # Mask BEFORE torch.exp() so divergent <PAD>/env-obs tokens never produce IEEE-754 inf * 0.0 = NaN!
    safe_log_ratio = torch.where(mask_bool, logps_new - logps_old, 0.0)
    ratios = torch.exp(safe_log_ratio)
    unclipped = ratios * adv_t
    clipped = torch.clamp(ratios, 1.0 - eps_clip, 1.0 + clip_hi) * adv_t

    # Non-negative unbiased k3 KL divergence estimator: exp(r) - r - 1 >= 0 where r = ln(pi_ref / pi_new)
    safe_log_ratio_ref = torch.where(mask_bool, logps_ref - logps_new, 0.0)
    kl_penalty = torch.exp(safe_log_ratio_ref) - safe_log_ratio_ref - 1.0

    per_token_obj = (torch.minimum(unclipped, clipped) - beta_kl * kl_penalty) * mask_f
    if token_level_norm:
        return -per_token_obj.sum() / mask_f.sum().clamp(min=1.0)
    valid_counts = mask_f.sum(dim=-1).clamp(min=1.0)
    return -(per_token_obj.sum(dim=-1) / valid_counts).mean()
```

---

## 6. Failure Modes & Production Pitfalls

* **Verbosity / Length Bias Inflation**: Both human/LLM judges and summed log-ratios $\sum_{t=1}^{|y|} \ln \frac{\pi_\theta(y_t)}{\pi_{\mathrm{ref}}(y_t)}$ bias DPO and vanilla GRPO policies toward $2\times\text{--}3\times$ longer responses stuffed with redundant headers. Control via length-matched preference pairs, length-normalized margins (`SimPO`), or `DAPO` global token normalization.
* **DPO Likelihood Displacement on Near-Identical Pairs**: When $y_w$ and $y_l$ differ by only a few tokens (e.g., one sign flip in a math derivation), minimizing $\mathcal{L}_{\mathrm{DPO}}$ often **drives down $\ln \pi_\theta(y_w \mid x)$ alongside $\ln \pi_\theta(y_l \mid x)$**, shifting probability mass onto out-of-distribution tokens! Add a small SFT anchor $+\lambda_{\mathrm{SFT}} \mathcal{L}_{\mathrm{SFT}}(y_w)$ (`RPO`) on reasoning datasets.
* **Mode / Entropy Collapse Destroying Test-Time Scaling**: Aggressive symmetric clipping or tiny $\beta$ collapses sampling diversity so $N = 64$ rollouts converge to near-identical text—erasing Best-of-$N$ and Self-Consistency gains (`Pass@64` collapses down to `Pass@1`). Use asymmetric `Clip-Higher` and monitor `Pass@k` scaling slopes throughout RL checkpoints.
* **Verifier Gaming in Single- & Multi-Turn RLVR**: Even programmatic verifiers can be hacked if unit-test harnesses share process memory with generated code (monkey-patching `assert` or reading test fixtures from disk), omit randomized edge cases, or fail to mask environment observation tokens $o_t$ out of the policy gradient.

---

**Navigation**: Previous: [Chapter 4.2: Tokenization, Pretraining & Scaling Laws](./02-tokenization-pretraining-and-scaling-laws.md) | Part Index: [Part IV: Transformers & LLMs](./README.md) | Next: [Chapter 4.4: RAG, Dense Embeddings & Hybrid Retrieval](./04-rag-embeddings-and-hybrid-retrieval.md)
