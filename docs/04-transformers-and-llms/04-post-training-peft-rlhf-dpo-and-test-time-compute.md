# Chapter 4.4: Post-Training: PEFT, RLHF, DPO, GRPO & Test-Time Compute

Autoregressive pretraining models the raw empirical distribution of internet documents—equally willing to complete a buggy code snippet, echo a forum fallacy, or continue an unsafe prompt.
**Post-training** converts a pretrained sequence completer into an aligned, instruction-following, self-correcting reasoning engine through three successive stages: **Supervised Fine-Tuning (SFT)** (and parameter-efficient **PEFT** adapters), **Preference & Verifiable Reinforcement Learning (`RLHF`, `DPO`, `GRPO`)**, and **Test-Time Compute Scaling** over structured reasoning trajectories.

---

## 1. Supervised Fine-Tuning (SFT) & Assistant-Turn Loss Masking

SFT structures multi-turn dialogues, system prompts, and tool interactions using dedicated control tokens (e.g., `<|im_start|>system...<|im_end|><|im_start|>user...<|im_end|><|im_start|>assistant...<|im_end|>`).
Unlike pretraining—which scores every token—SFT enforces **assistant-turn target loss masking**: all system, user, and environment/tool-observation token positions have their target labels set to `ignore_index = -100`, restricting gradient updates exclusively to assistant completion tokens $\mathcal{I}_{\mathrm{asst}}$ (explicitly **including** the assistant's closing `<|im_end|>` token so the policy learns deterministic stopping!):

$$
\mathcal{L}_{\mathrm{SFT}}(\boldsymbol{\theta}) = -\frac{1}{|\mathcal{I}_{\mathrm{asst}}|} \sum_{t \in \mathcal{I}_{\mathrm{asst}}} \log \pi_{\boldsymbol{\theta}}\!\left(y_t \mid \mathbf{y}_{<t}, \mathbf{x}\right)
$$

* **Catastrophic Forgetting & Calibration Drift**: Multi-epoch SFT on narrow domain tasks overwrites pretrained coding, math, and multilingual subspaces while inflating output overconfidence. Mitigate by mixing $5\%\text{--}15\%$ general instruction/pretraining replay data, capping training to $1\text{--}3$ epochs, and lowering peak learning rate to $1\times 10^{-5}\text{--}2\times 10^{-5}$.

---

## 2. Parameter-Efficient Fine-Tuning (PEFT): LoRA, QLoRA & DoRA

Full-weight SFT of a $70\text{B}$ model consumes $> 1.1\text{ TB}$ of static mixed-precision AdamW memory ($16\Psi$ bytes) and emits an unwieldy $140\text{ GB}$ checkpoint per customized workload.
Exploiting the low **intrinsic rank** of downstream weight updates, **Low-Rank Adaptation (LoRA)** freezes the pretrained matrix $\mathbf{W}_0 \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ and trains a rank-$r$ residual bypass ($r \in [8, 64] \ll \min(d_{\mathrm{in}}, d_{\mathrm{out}})$):

$$
\mathbf{W}' = \mathbf{W}_0 + \Delta \mathbf{W} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}, \qquad \mathbf{A} \in \mathbb{R}^{r \times d_{\mathrm{in}}},\;\; \mathbf{B} \in \mathbb{R}^{d_{\mathrm{out}} \times r}
$$

* **Asymmetric Zero-Perturbation Initialization**:
  Initialize $\mathbf{A} \sim \mathcal{N}(0, \sigma^2)$ (or Kaiming uniform) and **$\mathbf{B} = \mathbf{0}$ identically** (never initialize both to zero, which creates a saddle point with zero gradients!).
  At Step 0, $\mathbf{B}\mathbf{A} = \mathbf{0}$ guarantees $\mathbf{W}' = \mathbf{W}_0$ exactly, while $\nabla_{\mathbf{B}}\mathcal{L} = \frac{\alpha}{r}\bar{\mathbf{Y}}(\mathbf{A}\mathbf{X})^\top \neq \mathbf{0}$ updates $\mathbf{B}$ on Step 1.
  Scaling by $\alpha / r$ (typically $\alpha = 2r$) keeps optimal learning rates invariant when sweeping rank $r$.
* **Target Layer Selection & Zero-Latency Merging**:
  Adapting **all linear projections** ($\mathbf{W}_{Q,K,V,O}$ plus SwiGLU FFN $\mathbf{W}_{g,u,d}$) consistently outperforms legacy `Q, V`-only targeting at matched parameter count.
  For single-tenant serving, folding $\mathbf{W}_0 \leftarrow \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ incurs **zero inference latency overhead**; for multi-tenant serving, `vLLM` / `S-LoRA` multiplexes hundreds of $50\text{ MB}$ unmerged `(A, B)` adapters over one shared frozen base batch!
* **QLoRA (4-Bit Quantized LoRA)**:
  Compresses frozen base weights $4\times$ (enabling $70\text{B}$ fine-tuning on $48\text{ GB}$ total VRAM) via three techniques:
  1. **`NF4` (4-Bit NormalFloat)**: Information-theoretically optimal $16$-bin quantile data type tailored to normally distributed neural weights $\mathcal{N}(0, 1)$, dequantized dynamically to `BF16` during forward/backward GEMMs while LoRA adapters remain in `BF16`/`FP32`.
  2. **Double Quantization**: Quantizes the per-$64$-weight `FP32` block scales themselves into `FP8`, reclaiming $\sim 0.37$ bits per parameter ($\sim 3\text{ GB}$ saved at $70\text{B}$).
  3. **Paged Optimizers**: Leverages CUDA Unified Memory to page Adam optimizer states smoothly between GPU HBM and host CPU RAM during long-context activation spikes.
* **DoRA (Weight-Decomposed LoRA)**:
  Reparameterizes $\mathbf{W}' = \mathbf{m} \odot \frac{\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}}{\|\mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\|_c}$ into a trainable column-wise magnitude vector $\mathbf{m}$ and directional low-rank adapter, matching full fine-tuning's magnitude-vs-direction learning trajectory even at $r = 8$.

---

## 3. Preference Alignment & Reinforcement Learning for LLMs

Maximum-likelihood SFT suffers from exposure bias and cannot learn *negative* constraints (what *not* to hallucinate or emit) from demonstrations alone.
Post-SFT alignment shifts from imitation to **preference optimization** and **reinforcement learning**.

```mermaid
flowchart TD
    SFT["Frozen SFT Reference Policy pi_ref"] --> PPO["1. RLHF + PPO: 4 Models in VRAM (Actor, Ref, Reward r_phi, Critic V_psi)"]
    SFT --> DPO["2. Direct Preference Optimization (DPO): 2 Models (Actor + Ref; Closed-Form Implicit Reward)"]
    SFT --> GRPO["3. GRPO + RLVR: 2 Models (Actor + Ref) + Group Rollouts G + Exact Code/Math Verifier"]
    PPO -->|"High Complexity; Reward Hacking Risk"| FINAL["Aligned & Reasoning Policy pi_theta"]
    DPO -->|"Stable Offline/Iterative Preference Alignment"| FINAL
    GRPO -->|"Critic-Free Emergent Reasoning & Self-Repair"| FINAL
```

### Bradley-Terry Reward Modeling & RLHF with PPO

Given prompt $x$ and human/AI preference pair $(y_w \succ y_l)$ ($y_w$ chosen over $y_l$), a scalar **Reward Model** $r_\phi(x, y) \in \mathbb{R}$ is trained under the **Bradley-Terry** pairwise preference likelihood:

$$
\mathcal{L}_{\mathrm{RM}}(\phi) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left(\log \sigma\!\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)\right)
$$

**RLHF with PPO** subsequently optimizes policy $\pi_\theta$ on online sampled completions $y \sim \pi_\theta(\cdot \mid x)$ to maximize expected reward regularized by a token-level reverse KL penalty to $\pi_{\mathrm{ref}}$:

$$
\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left(r_\phi(x, y)\right) - \beta \, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\mathrm{ref}}(\cdot \mid x)\right)
$$

* **Systems Cost & Reward Hacking**: PPO requires **four models resident in cluster VRAM** (trainable Actor $\pi_\theta$, trainable Value Critic $V_\psi$, frozen Reference $\pi_{\mathrm{ref}}$, and frozen Reward Model $r_\phi$). Furthermore, $r_\phi$ is an imperfect neural proxy: pushing optimization too far (small $\beta$) triggers **reward hacking** (Goodhart's Law), where $\pi_\theta$ exploits superficial formatting, sycophantic flattery, or excessive length that fool $r_\phi$.

### Direct Preference Optimization (DPO): Exact Closed-Form Derivation

Rafailov et al. proved that the KL-regularized RL objective above admits a closed-form optimal Gibbs policy $\pi^*(y \mid x)$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\mathrm{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right), \qquad Z(x) = \sum_{y'} \pi_{\mathrm{ref}}(y' \mid x) \exp\!\left(\frac{1}{\beta} r(x, y')\right)
$$

Solving algebraically for $r(x, y)$ expresses any reward function directly via its optimal policy $\pi^*$ and prompt-only partition function $Z(x)$:

$$
r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} + \beta \log Z(x)
$$

Substituting this implicit reward into the Bradley-Terry difference $r(x, y_w) - r(x, y_l)$ **cancels the intractable partition term $\beta \log Z(x)$ identically**!
Replacing $\pi^*$ with trainable policy $\pi_\theta$ yields the **Direct Preference Optimization (DPO)** loss:

$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}\!\left(\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\mathrm{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\mathrm{ref}}(y_l \mid x)}\right)\right)
$$

DPO eliminates both separate reward-model training and online value critics, requiring only **two models** ($\pi_\theta$ and $\pi_{\mathrm{ref}}$—or **one** base model in VRAM when $\pi_\theta$ is a toggleable LoRA adapter!).

### GRPO (Group Relative Policy Optimization) & RLVR (Verifiable Rewards)

For complex multi-step deduction (mathematics, code synthesis, formal logic, software engineering), **RL with Verifiable Rewards (RLVR, `DeepSeek-R1`)** replaces learned neural reward models with **deterministic programmatic verifiers** (unit-test execution sandboxes, compiler typecheckers, exact symbolic answer parsers returning $r_i \in \{0, 1\}$ plus structural format checks), eliminating neural reward hacking on correctness!

**Group Relative Policy Optimization (GRPO)** removes PPO's massive Value Critic $V_\psi$ ($\sim 50\%$ RL trainable-memory reduction) by estimating the baseline empirically across a group of $G$ parallel rollouts $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot \mid x)$ ($G \in [8, 64]$) sampled for the same prompt $x$:

$$
A_i = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \epsilon}
$$

Every token $t$ in completion $y_i$ receives group-normalized advantage $A_i$ inside a clipped importance-sampled surrogate objective with direct per-token Schulman $k_3$ KL regularization against $\pi_{\mathrm{ref}}$:

$$
\mathcal{J}_{\mathrm{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \left(\min\!\left(\rho_{i,t}(\theta) A_i,\, \mathrm{clip}\!\left(\rho_{i,t}(\theta), 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta D_{\mathrm{KL}, i, t}\!\left(\pi_\theta \| \pi_{\mathrm{ref}}\right)\right)
$$

where $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t} \mid x, y_{i,<t})}$.

---

## 4. Test-Time Compute Scaling

Rather than spending an identical fixed FLOP budget on `"2 + 2"` and an Olympiad proof, **test-time compute scaling** trades dynamic inference FLOPs for substantially higher reasoning accuracy along two axes:

1. **Parallel Sampling & Step-Level Search**:
   * **Chain-of-Thought (`CoT`) & Self-Consistency**: Samples $N$ diverse reasoning paths and selects the modal final answer via majority vote.
   * **Best-of-$N$ with ORM vs. PRM**: An **Outcome Reward Model (ORM)** scores only complete trajectories, whereas a **Process Reward Model (PRM)** scores the validity of *each intermediate reasoning step* $s_k$. PRMs enable **step-level Beam Search and Monte Carlo Tree Search (MCTS)** to prune invalid algebraic/logical branches early, unlocking steep log-linear accuracy gains up to $N = 64\text{--}256$.
2. **Sequential Revision, Thinking Tokens & Budget Forcing**:
   * RLVR policies autonomously allocate thousands of internal `<think> ... </think>` tokens to hypothesis testing, counterexample search, and self-correction before emitting a concise user-facing response.
   * **Budget Forcing**: At serving time, intercepting premature `</think>` tokens and appending `"Wait, let me verify this step"` forces extended reasoning compute, whereas injecting `</think>` enforces deterministic latency ceilings.

---

## 5. Reference Implementation: Mergeable LoRA Layer + DPO & GRPO Losses

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class LoRALinear(nn.Module):
    """Frozen base linear layer with zero-initialized rank-r LoRA bypass and zero-latency weight merge."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))  # B = 0 ensures exact W' == W_0 at Step 0

    def forward(self, x: Tensor) -> Tensor:
        adapter_out = (self.dropout(x) @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + self.scale * adapter_out

    @torch.no_grad()
    def merge_into_base_(self) -> nn.Linear:
        self.base.weight.add_(self.lora_b @ self.lora_a, alpha=self.scale)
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
    beta_kl: float = 0.01,
) -> Tensor:
    """Critic-free GRPO loss for one prompt group of G rollouts; logps_* and mask have shape (G, T)."""
    advantages = (verifier_rewards - verifier_rewards.mean()) / (verifier_rewards.std(unbiased=False) + 1e-6)
    adv_t = advantages.unsqueeze(-1)

    ratios = torch.exp(logps_new - logps_old)
    unclipped = ratios * adv_t
    clipped = torch.clamp(ratios, 1.0 - eps_clip, 1.0 + eps_clip) * adv_t

    # Non-negative unbiased k3 KL divergence estimator: exp(r) - r - 1 >= 0 where r = log(pi_ref / pi_new)
    log_ratio_ref = logps_ref - logps_new
    kl_penalty = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

    per_token_obj = torch.minimum(unclipped, clipped) - beta_kl * kl_penalty
    valid_counts = completion_mask.sum(dim=-1).clamp(min=1.0)
    return -((per_token_obj * completion_mask).sum(dim=-1) / valid_counts).mean()
```

---

## 6. Failure Modes & Production Pitfalls

* **Verbosity / Length Bias Inflation**: Both human/LLM judges and summed log-ratios $\sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t)}{\pi_{\mathrm{ref}}(y_t)}$ bias DPO and PPO policies toward $2\times\text{--}3\times$ longer responses stuffed with redundant bullet headers. Control via length-matched preference pairs, length-normalized margins (`SimPO`), or explicit token-length penalties during RLVR.
* **DPO Likelihood Displacement on Near-Identical Pairs**: When $y_w$ and $y_l$ differ by only a few tokens (e.g., one sign flip in a math derivation), minimizing $\mathcal{L}_{\mathrm{DPO}}$ often **drives down $\log \pi_\theta(y_w \mid x)$ alongside $\log \pi_\theta(y_l \mid x)$**, shifting probability mass onto out-of-distribution tokens! Add a small SFT anchor $+\lambda_{\mathrm{SFT}} \mathcal{L}_{\mathrm{SFT}}(y_w)$ (`RPO`) on reasoning datasets.
* **Mode / Entropy Collapse Destroying Test-Time Scaling**: Aggressive alignment with tiny $\beta$ collapses sampling diversity so $N = 64$ rollouts converge to near-identical text—erasing Best-of-$N$ and Self-Consistency gains (`Pass@64` collapses down to `Pass@1`). Track `Pass@k` scaling slopes alongside `Pass@1` throughout RL checkpoints.
* **Verifier Gaming in RLVR**: Even programmatic verifiers can be hacked if unit-test harnesses share process memory with generated code (monkey-patching `assert`), omit edge-case randomized inputs, or fail to penalize degenerate language mixing inside `<think>` blocks.

---

**Navigation**: Previous: [4.3 RAG, Embeddings & Hybrid Retrieval](./03-rag-embeddings-and-hybrid-retrieval.md) | Part Index: [Transformers & LLMs](../04-transformers-and-llms/README.md) | Next: [Part V — Agentic AI Systems](../05-agentic-ai-systems/README.md)
