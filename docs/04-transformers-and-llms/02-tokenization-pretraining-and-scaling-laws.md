# Chapter 4.2: Tokenization, Pretraining & Neural Scaling Laws

An autoregressive foundation model's upper bound is governed by four tightly coupled systems choices: the discrete subword vocabulary mapping UTF-8 bytes into token IDs, the statistical curation of its multi-trillion-token pretraining mixture, the compute-allocation law balancing model parameters $N$ against training tokens $D$, and the IO-aware distributed `FP8` kernels executing across a 5D accelerator mesh.
This chapter derives each component from first principles through production `FlashAttention-2/3`, native `FP8` pretraining, and 5D cluster parallelism.

---

## 1. Subword Tokenization Internals

Language models map discrete symbol IDs $x_t \in \{0, \dots, V-1\}$ into $\mathbb{R}^{d_{\mathrm{model}}}$ via embedding lookup $\mathbf{E} \in \mathbb{R}^{V \times d_{\mathrm{model}}}$.
Raw byte-level modeling ($V = 256$) eliminates out-of-vocabulary failures altogether, but stretches sequence lengths $L$ by $4\times\text{--}5\times$, multiplying quadratic attention prefill FLOPs by $16\times\text{--}25\times$ and exhausting KV-cache memory.
Conversely, closed word-level vocabularies cannot represent inflectional morphology, source code identifiers, or typographical variants.
Modern LLMs rely on **lossless subword tokenization**:

* **Byte-Level Byte-Pair Encoding (BBPE, `GPT-4`, `Llama-3`, `Qwen`, `DeepSeek`)**:
  Starts from the $256$ single-byte UTF-8 primitives so *every* arbitrary byte string is representable without `<UNK>`.
  A regex pre-tokenizer splits raw text across whitespace, punctuation, and Unicode script boundaries (preventing destructive cross-word merges like `"dog."` or `" and\n"`), after which greedy BPE iteratively merges the highest-frequency adjacent pair $(u, v) \to w$ until reaching vocabulary size $V$.
* **Unigram Language Model (`SentencePiece` Unigram)**:
  Initializes an overcomplete seed vocabulary ($\sim 10^6$ candidate substrings), estimates unigram token probabilities $P(w)$ via Expectation-Maximization over all valid lattice segmentations, and iteratively prunes the tokens whose removal incurs the smallest drop in corpus log-likelihood—natively supporting stochastic **subword regularization** during training.

### Vocabulary Sizing ($32\text{k}$ vs. $128\text{k}\text{--}262\text{k}$) & Tokenization Pathologies

| Vocabulary Size $V$ | Representative Families | Emb + LM Head Params ($d = 4096$) | English Compression (Bytes / Token) | Core Engineering Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| **$32\text{k}\text{--}50\text{k}$** | `Llama-2` ($32\text{k}$), `Mistral-v0.1` | $0.26\text{B}\text{--}0.41\text{B}$ (untied) | $\sim 3.6\text{--}3.9$ | Small output softmax memory; poor code indentation & non-Latin fertility |
| **$128\text{k}\text{--}152\text{k}$** | `Llama-3` ($128\text{k}$), `Qwen-2.5/3` ($152\text{k}$) | $1.05\text{B}\text{--}1.25\text{B}$ (untied) | $\sim 4.4\text{--}4.8$ | **$15\%\text{--}25\%$ fewer tokens per document** (faster pretraining & decoding) |
| **$256\text{k}\text{--}262\text{k}$** | `Gemma-2` ($256\text{k}$), `Gemma-3` ($262\text{k}$) | **$1.05\text{B}\text{--}1.07\text{B}$ tied** ($2.10\text{B}+$ if untied) | $\sim 4.7+$ (broad multilingual) | `Gemma-2/3` **ties** input/output embeddings ($\mathbf{W}_{\mathrm{LM}} = \mathbf{E}^\top$) to avoid the $2.10\text{B}$ untied tax; requires `ColumnParallel` vocab-sharded softmax |

1. **Compression Fertility & Multilingual Tokenization Tax**:
   *Fertility* measures the average number of tokens required to encode one word.
   English-skewed BPE vocabularies impose a $2\times\text{--}4\times$ **multilingual tokenization tax** on non-Latin scripts (Devanagari, Arabic, Telugu, Korean), fragmenting words into UTF-8 byte fallbacks—simultaneously quartering effective context length and tripling user-facing generation latency.
2. **Digit Splitting & Arithmetic Alignment**:
   Unconstrained BPE merges arbitrary digit runs (`"1000"`, `"24"`, `"389"`), forcing models to re-learn arithmetic across thousands of inconsistent token boundaries (`"12" + "345"` vs. `"123" + "45"`).
   Modern tokenizers split digits individually (`0`–`9`) or enforce consistent $1\text{--}3$-digit chunks so decimal place values align deterministically.
3. **Glitch Tokens**:
   When a tokenizer is trained on raw scrapes containing high-frequency artifact strings (e.g., automated forum usernames or log hashes) that are later scrubbed from the **pretraining** dataset, those vocabulary rows receive zero gradient updates—remaining frozen at Step-0 random initialization and provoking erratic completions if triggered at inference.

---

## 2. Autoregressive Objectives: Cross-Entropy, Bits-Per-Byte (BPB) & Multi-Token Prediction (MTP)

Given token sequence $\mathbf{x}_{1:L} = (x_1, \dots, x_L)$, causal pretraining factors the joint distribution via the exact chain rule and minimizes teacher-forced **next-token cross-entropy** (in nats):

$$
\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\theta}) = -\frac{1}{L}\sum_{t=1}^{L} \ln p_{\boldsymbol{\theta}}\!\left(x_t \mid x_1, \dots, x_{t-1}\right), \qquad \mathrm{PPL} = \exp\!\left(\mathcal{L}_{\mathrm{CE}}\right)
$$

* **Bits-Per-Byte (BPB) for Vocabulary-Agnostic Evaluation**:
  Token-level perplexity $\mathrm{PPL}$ **cannot** compare models with different tokenizers: expanding $V$ from $32\text{k}$ to $128\text{k}$ makes each token span longer substrings with higher per-step uncertainty (raising $\mathcal{L}_{\mathrm{CE}}$) even while compressing the document into far fewer tokens!
  **Bits-Per-Byte (BPB)** normalizes total base-$2$ negative log-likelihood by the invariant raw UTF-8 byte length $N_{\mathrm{bytes}}$ of the evaluation corpus:

$$
\mathrm{BPB} = \frac{1}{N_{\mathrm{bytes}} \ln 2} \sum_{t=1}^{N_{\mathrm{tokens}}} -\ln p_{\boldsymbol{\theta}}\!\left(x_t \mid \mathbf{x}_{<t}\right) = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}} \cdot \frac{\mathcal{L}_{\mathrm{CE}}}{\ln 2}
$$

* **Multi-Token Prediction (`MTP`, `DeepSeek-V3`)**:
  Standard next-token loss supervises only $x_{t+1}$ at step $t$. **Multi-Token Prediction (`MTP`)** attaches $K$ lightweight sequential causal prediction modules ($K = 1$ or $2$ extra depths, each combining normalized depth-$(k-1)$ hidden states with shifted ground-truth token embeddings $[\mathrm{RMSNorm}(\mathbf{h}_t^{(k-1)});\, \mathrm{RMSNorm}(\mathbf{e}(x_{t+k}))] \to \mathbb{R}^{d_{\mathrm{model}}}$ through one Transformer block sharing the main embedding and LM head) to predict $K$ future tokens along the causal chain:

$$
\mathcal{L}_{\mathrm{total}}(\boldsymbol{\theta}) = \mathcal{L}_{\mathrm{CE}}^{(0)}(\boldsymbol{\theta}) + \frac{\lambda_{\mathrm{MTP}}}{K}\sum_{k=1}^{K} \left(-\frac{1}{L - 1 - k}\sum_{t=1}^{L - 1 - k} \ln p_{\boldsymbol{\theta}}^{(k)}\!\left(x_{t+1+k} \mid \mathbf{x}_{\le t+k}\right)\right)
$$

  `MTP` densifies training supervision per token—forcing backbone representations to plan multi-step lookahead structure—and **doubles at serving time as a zero-extra-checkpoint self-speculative decoding drafter** ($\sim 85\%\text{--}90\%$ acceptance rate, [Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)), or can be stripped completely for zero baseline inference overhead.
* **Document Packing with Block-Diagonal Attention Masks**:
  Padding variable-length web pages to $L = 8192$ wastes over half of cluster FLOPs on `<PAD>` tokens.
  Production data loaders pack multiple documents contiguously into full length-$L$ buffers separated by `<EOS>`, passing cumulative sequence offsets (`cu_seqlens`) into `FlashAttention` along with per-document reset `RoPE` position indices ($0 \dots L_d - 1$) so packed documents never attend across `<EOS>` boundaries.

---

## 3. Web-Scale Pretraining Data Curation Pipeline

At fixed FLOP budgets, corpus quality and domain composition dominate raw crawl volume (`FineWeb-Edu`, `DCLM`).
A $15\text{T}$-token pretraining pipeline filters petabytes of CommonCrawl dumps through five sequential stages:

1. **URL Filtering & Structure-Preserving HTML Extraction**: Strips spam/adult/malware domains and extracts clean main-body text (`Trafilatura` / `Resiliparse`) while carefully preserving code indentation and LaTeX formulas.
2. **Heuristic & Line-Level Deduplication**: Drops documents with degenerate symbol-to-word ratios, missing function words, repetitive boilerplate menus, and raw PII patterns.
3. **Global Fuzzy Deduplication (`MinHash + LSH`)**: Computes $K$ permutation min-hashes over $5$-gram or $13$-gram shingles per document to estimate pairwise Jaccard overlap $J(A, B) = |A \cap B| / |A \cup B|$, clustering near-duplicates in $O(N)$ linear time via **Locality-Sensitive Hashing** bands to eliminate syndicated SEO spam and memorization loops.
4. **Model-Based Quality & Domain Classifiers**: Distills LLM educational/reasoning quality judgements into lightweight `fastText` or small bi-encoder scorers to retain only the highest-utility $10\%\text{--}20\%$ of web prose.
5. **Domain Mixture Optimization & `WSD` Cooldown Annealing**: Upweights code, math, and scientific literature (tuned on small proxy models via `RegMix` / `DoReMi`) under a **`WSD` (Warmup-Stable-Decay)** learning-rate schedule ([Chapter 3.1](../03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md))—which holds peak LR constant across $80\%\text{--}90\%$ of tokens (allowing continual checkpoint branching without pre-committing to a fixed horizon $D$, unlike cosine decay) before rapidly decaying LR over the final $10\%\text{--}20\%$ cooldown window while annealing onto curated textbooks and verified synthetic STEM/code traces (after strict $13$-gram + embedding decontamination against evaluation suites).

---

## 4. Neural Scaling Laws: Chinchilla Optimal vs. Inference-Optimal Over-Training

Hoffmann et al. (**Chinchilla**) demonstrated that validation cross-entropy loss $\mathcal{L}(N, D)$ over non-embedding parameters $N$ and training tokens $D$ obeys an additive power law (with empirical prefactors $A, B > 0$, distinct from batch size):

$$
\mathcal{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

where $E$ is irreducible natural-text entropy and exponents satisfy $\alpha \approx \beta \approx 0.35$.

### Reconciling Hoffmann vs. Besiroglu Chinchilla Compute-Optimal Scaling ($C_{\mathrm{train}} \approx 6 N D$)

Dense Transformer training across $N_{\mathrm{layers}}$ blocks requires $\approx 6 N D$ FLOPs ($2N$ forward MACs + $4N$ backward activation/weight VJP MACs per token).
Minimizing $\mathcal{L}(N, D)$ subject to $6 N D = C$ via substitution $D = C / (6N)$ and $\frac{\partial \mathcal{L}}{\partial N} = 0$ yields $\alpha A N^{-\alpha} = \beta B D^{-\beta}$, hence:

$$
N_{\mathrm{opt}}(C) = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\mathrm{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

* **Reconciling Hoffmann Approaches 1–3 with Besiroglu et al. (2024, `arXiv:2404.10102`)**:
  Hoffmann et al.'s empirical IsoFLOP curves (Approaches 1 & 2) established balanced scaling $N_{\mathrm{opt}} \propto C^{0.5}, D_{\mathrm{opt}} \propto C^{0.5}$ with the famous **$D_{\mathrm{opt}} \approx 20 N_{\mathrm{opt}}$** rule of thumb (e.g., at Chinchilla's $C \approx 5.88 \times 10^{23}$ FLOPs, a $\sim 70\text{B}$ model trained on $\sim 1.4\text{T}$ tokens outperforms a $175\text{B}$ model on $300\text{B}$ tokens).
  However, Hoffmann's raw Approach 3 parametric table ($\alpha = 0.34, \beta = 0.28, A = 406.4, B = 410.7$) suffered an optimizer/confidence-interval discrepancy that skewed $\frac{\beta}{\alpha + \beta} \approx 0.45$.
  **Besiroglu et al. (2024)** re-fitted the Chinchilla loss curve properly ($E = 1.8172, A = 482.01, B = 2085.43, \alpha = 0.3478, \beta = 0.3658$), yielding scaling exponents $(0.513, 0.487) \approx (0.50, 0.50)$ and reproducing $N_{\mathrm{opt}} \approx 72.9\text{B}, D_{\mathrm{opt}} \approx 1.34\text{T}$ ($D_{\mathrm{opt}} / N_{\mathrm{opt}} \approx 18.4 \approx 20$) directly at $C = 5.88 \times 10^{23}$ FLOPs.

### Inference-Optimal Over-Training

Chinchilla minimizes $\mathcal{L}(N, D)$ at fixed **training** compute $C_{\mathrm{train}}$, completely ignoring **deployment serving compute** $C_{\mathrm{infer}} = 2 N D_{\mathrm{infer}}$.
When a checkpoint will serve hundreds of trillions of production tokens ($D_{\mathrm{infer}} \gg D_{\mathrm{train}}$), minimizing total lifecycle FLOPs $C_{\mathrm{total}} = 6 N D_{\mathrm{train}} + 2 N D_{\mathrm{infer}}$ subject to target quality $\mathcal{L}(N, D_{\mathrm{train}}) = \mathcal{L}_{\mathrm{target}}$ dictates **deliberate over-training**:
* Training a compact **$7\text{B}\text{--}8\text{B}$ model on $10\text{T}\text{--}15\text{T}+$ tokens** ($1250\text{--}2000$ tokens/parameter—$60\times\text{--}100\times$ the Chinchilla ratio, as in `Llama-3-8B` and `Qwen-2.5/3`) invests extra one-time pretraining FLOPs to permanently slash serving VRAM, KV-cache bandwidth, and user latency ([Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)).

---

## 5. `FlashAttention-2/3`, Native `FP8` Pretraining & 5D Distributed Parallelism

### `FlashAttention-2/3`, Online Softmax & `FlashDecoding`

Standard attention materializes $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k} \in \mathbb{R}^{L \times L}$ and $\mathbf{P} = \mathrm{softmax}(\mathbf{S}) \in \mathbb{R}^{L \times L}$ in off-chip GPU HBM ($\sim 3.35\text{ TB/s}$ on H100), stalling Tensor Cores on $O(L^2)$ memory traffic.
**FlashAttention** streams small tiles $(\mathbf{Q}_i, \mathbf{K}_j, \mathbf{V}_j)$ through fast on-chip SRAM ($\sim 20+\text{ TB/s}$) and maintains running row statistics $(m_i^{(j)}, \ell_i^{(j)}, \widetilde{\mathbf{O}}_i^{(j)})$ updated via the exact **online softmax recurrence**:

$$
m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \mathrm{rowmax}(\mathbf{S}_{ij})\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \mathrm{rowsum}\!\left(e^{\mathbf{S}_{ij} - m_i^{(j)}}\right)
$$

$$
\widetilde{\mathbf{O}}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \widetilde{\mathbf{O}}_i^{(j-1)} + e^{\mathbf{S}_{ij} - m_i^{(j)}} \mathbf{V}_j, \qquad \mathbf{O}_i = \frac{\widetilde{\mathbf{O}}_i^{(T_c)}}{\ell_i^{(T_c)}}
$$

Neither $\mathbf{S}$ nor $\mathbf{P}$ ever touches HBM—reducing attention memory from **$O(L^2)$ to $O(L)$** with zero approximation (recomputing tiles during backward VJP from saved $O(L)$ log-sum-exp statistics $m_i + \ln \ell_i$).
* **`FlashAttention-2` vs. `FlashAttention-3`**: `FlashAttention-2` parallelizes outer loops over sequence query blocks $\mathbf{Q}_i$ and strips redundant non-matmul ops. **`FlashAttention-3`** targets Hopper/Blackwell hardware asynchrony via **warp-group specialization**: producer warps issue asynchronous **TMA (Tensor Memory Accelerator)** HBM-to-SRAM bulk transfers while consumer warps overlap asynchronous **`WGMMA`** Tensor Core GEMMs on tile $j+1$ directly with `FP32` special-function (`exp`) softmax rescaling on tile $j$—reaching $\sim 75\%$ of peak hardware `BF16`/`FP8` TFLOP/s.
* **`FlashDecoding` (Split-KV for $L_q = 1$)**: During autoregressive decoding ($L_q = 1$), parallelizing only over batch and heads leaves most GPU Streaming Multiprocessors (SMs) idle at small batch sizes $B$. **`FlashDecoding`** partitions the historical KV sequence ($L_k \gg 1$) into parallel KV chunks across SMs, computes partial outputs plus local $(m_i^{(s)}, \ell_i^{(s)})$ statistics independently, and merges them in one tiny final log-sum-exp reduction kernel.

### Native `FP8` & `MXFP8` Pretraining

Frontier pretraining (`DeepSeek-V3`, Blackwell `MXFP8` stacks) executes forward and backward linear GEMMs directly in 8-bit floating point (`E4M3`)—doubling Tensor Core TFLOP/s and halving activation communication bytes relative to `BF16`—while matching `BF16` loss curves via three numerical invariants:
1. **Fine-Grained Tile & Block Scaling**: Dynamic **$1 \times 128$ per-token activation tile scaling** paired with **$128 \times 128$ per-block weight scaling** (or hardware microscaling **`MXFP8`** $32$-element shared `E8M0` block scales on Blackwell) confines emergent outlier channels locally so normal channels retain full mantissa precision.
2. **`FP32` Tensor-Core Accumulation**: Promoting partial `FP8` WGMMA dot products into full `FP32` register accumulators every $N_C = 128$ inner-dimension elements eliminates Hopper's reduced-precision internal accumulator drift.
3. **High-Precision Master State & Sensitive Subgraphs**: Master weights, optimizer moments, embeddings, LM output heads, `RMSNorm`, attention softmax, and **MoE router gating logits** remain in `BF16`/`FP32`.

```mermaid
flowchart TD
    MESH["5D Cluster Device Mesh: N_GPUs = N_DP x N_PP x N_CP x N_EP x N_TP"] --> OUTER["Outer Inter-Pod Fabric (InfiniBand / RoCE): Data Parallel (ZeRO / FSDP) x Pipeline Parallel (1F1B / DualPipe)"]
    OUTER --> MID["Mid Intra-Pod Fabric (Rail-Optimized IB / Multi-Node NVLink): Context Parallel (Ring KV) x Expert Parallel (DeepEP All-to-All)"]
    MID --> INNER["Inner Intra-Node Domain (NVLink / NVSwitch, TP <= 8): Tensor + Sequence Parallel Column/Row GEMMs"]
    INNER --> SM["Per-GPU Execution: 1x128 / 128x128 FP8 or MXFP8 Tensor Cores + FlashAttention-3 Async TMA/WGMMA"]
```

### 5D Distributed Parallelism Mesh ($\Psi$ Parameters, $16\Psi$ Bytes Mixed-Precision State)

| Parallelism Axis | Partitioned Dimension | Collective Primitives | Hardware Fabric | Memory & Throughput Profile |
| :--- | :--- | :--- | :--- | :--- |
| **DDP / ZeRO-1,2** | Global batch $B$ + Opt states (`Z1`) + Grads (`Z2`) | `ReduceScatter` (grads) + `AllGather` (weights) | Inter-pod RoCE / InfiniBand | Minimal comm overhead; requires full $2\Psi$ `BF16` (or $1\Psi$ `FP8`) weights to fit per subgroup |
| **ZeRO-3 / FSDP** | Weights + Grads + Opt states ($16\Psi / N_{\mathrm{DP}}$) | Per-layer `AllGather` (fwd/bwd) + `ReduceScatter` (bwd) | High-speed inter-node fabric (overlapped) | Linear memory scaling; sensitive to latency if per-GPU micro-batch is small |
| **Pipeline Parallel (PP)** | Contiguous layer subsets of $N_{\mathrm{layers}}$ across $p$ stages | Point-to-point boundary activation `Send`/`Recv` | Cross-rack / inter-pod links | Tiny bandwidth footprint; `Zero-Bubble` / `DualPipe` schedules hide $\frac{p - 1}{m + p - 1}$ bubble |
| **Context / Ring (CP)** | Sequence axis $L$ into $L / N_{\mathrm{CP}}$ token slices | Ring P2P async $(\mathbf{K}_j, \mathbf{V}_j)$ rotation overlapped with local FlashAttention | Fast intra-pod ring | Mandatory for $128\text{k}\text{--}1\text{M}+$ context training where single-sequence activations overflow HBM |
| **Expert Parallel (EP)** | Routed MoE experts $E$ ($E / N_{\mathrm{EP}}$ experts per rank) | Pre-FFN dispatch `All-to-All` + post-FFN combine `All-to-All` | Multi-node NVLink + rail IB (`DeepEP` RDMA) | Scales MoE capacity at constant FLOPs; pairs **`DP-Attention` + `EP-FFN`** with dual-batch comm-compute overlap |
| **Tensor Parallel (TP)** | Intra-layer weight columns ($\mathbf{W}_{QKV}, \mathbf{W}_{g,u}$) & rows ($\mathbf{W}_O, \mathbf{W}_d$) | $2\times$ `AllReduce` (or `AllGather`+`ReduceScatter` w/ Seq Parallel) per layer | **Intra-node NVLink / NVSwitch strictly** ($TP \le 8$) | Shards both weights and activations; blocking per-layer sync cannot cross high-latency inter-node links |

---

## 6. Reference Implementation: Tiled Online-Softmax Attention, Reconciled Chinchilla Solver & BPB

```python
import math
import torch
from torch import Tensor


def flash_attention_online_softmax(q: Tensor, k: Tensor, v: Tensor, block_size: int = 64) -> Tensor:
    """Exact causal O(L)-memory SRAM-tiled attention via online log-sum-exp rescaling on (L, d) tensors."""
    seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros((seq_len, v.size(-1)), device=q.device, dtype=torch.float32)

    for i0 in range(0, seq_len, block_size):
        i1 = min(i0 + block_size, seq_len)
        q_tile = q[i0:i1].float()  # Resident in fast SRAM: (B_r, d)
        b_r = q_tile.size(0)

        m_i = torch.full((b_r, 1), -torch.inf, device=q.device, dtype=torch.float32)
        l_i = torch.zeros((b_r, 1), device=q.device, dtype=torch.float32)
        o_i = torch.zeros((b_r, v.size(-1)), device=q.device, dtype=torch.float32)

        # Causal upper bound j0 < i1 skips strictly future key blocks completely!
        for j0 in range(0, i1, block_size):
            j1 = min(j0 + block_size, seq_len)
            k_tile = k[j0:j1].float()
            v_tile = v[j0:j1].float()

            scores = (q_tile @ k_tile.T) * scale
            q_pos = torch.arange(i0, i1, device=q.device).unsqueeze(1)
            k_pos = torch.arange(j0, j1, device=q.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, -torch.inf)

            # Online softmax update: rescale prior denominator l_i and output o_i by exp(m_old - m_new)
            m_new = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
            rescale = torch.exp(m_i - m_new)
            p_tile = torch.exp(scores - m_new)

            l_i = rescale * l_i + p_tile.sum(dim=-1, keepdim=True)
            o_i = rescale * o_i + (p_tile @ v_tile)
            m_i = m_new

        out[i0:i1] = o_i / l_i
    return out.to(v.dtype)


def chinchilla_optimal_allocation(
    compute_flops: float,
    a_coeff: float = 482.01,
    b_coeff: float = 2085.43,
    alpha: float = 0.3478,
    beta: float = 0.3658,
) -> tuple[float, float]:
    """Return (N_opt_params, D_opt_tokens) minimizing L(N, D) = E + A/N^alpha + B/D^beta under C = 6*N*D.

    Defaults use Besiroglu et al. (2024, arXiv:2404.10102) re-fitted Chinchilla parameters,
    reproducing ~72.9B params and ~1.34T tokens (D/N ~ 18.4-20) at C = 5.88e23 FLOPs.
    """
    if compute_flops <= 0.0:
        raise ValueError("compute_flops must be positive")
    g = ((alpha * a_coeff) / (beta * b_coeff)) ** (1.0 / (alpha + beta))
    budget = compute_flops / 6.0
    n_opt = g * (budget ** (beta / (alpha + beta)))
    d_opt = (1.0 / g) * (budget ** (alpha / (alpha + beta)))
    return n_opt, d_opt


def compute_bits_per_byte(mean_token_ce_nats: float, num_tokens: int, utf8_byte_len: int) -> float:
    """Convert per-token cross-entropy loss (in nats) to vocabulary-agnostic Bits-Per-Byte (BPB)."""
    if utf8_byte_len <= 0:
        raise ValueError("utf8_byte_len must be positive")
    return (num_tokens / utf8_byte_len) * (mean_token_ce_nats / math.log(2.0))
```

---

## 7. Failure Modes & Production Pitfalls

* **Mid-Pretraining Loss Spikes & `z-loss` Stabilization**: At $30\text{B}+$ scale, output LM-head logits drift upward in norm until $\ln Z = \ln \sum_{v=1}^V e^{z_v}$ approaches `BF16` precision cliffs, triggering abrupt vertical loss spikes. Adding **`z-loss`** regularization $\mathcal{L}_z = 10^{-4} (\ln Z)^2$ keeps $\ln Z$ anchored near zero while pairing cleanly with `QK-Norm` ([Chapter 3.2](../03-deep-learning/02-normalization-regularization-and-training-stability.md)) and skipping anomalous high-gradient-norm batches.
* **Cross-Document Attention Pollution in Unmasked Packing**: Packing documents with `<EOS>` separators *without* block-diagonal `cu_seqlens` masks trains attention heads to leak context across unrelated articles, severely degrading long-context needle-in-a-haystack accuracy.
* **Tokenizer Whitespace / Double-`<BOS>` Serving Bugs**: Prepending `<BOS>` twice (once in chat-template formatting, once inside `tokenizer.encode(..., add_special_tokens=True)`) or leaving trailing whitespace (`"Prompt: "` vs. `"Prompt:"`) shifts subword segmentation at the generation boundary and silently drops benchmark accuracy by $10\%\text{--}30\%$.

---

**Navigation**: Previous: [Chapter 4.1: Attention & Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md) | Part Index: [Part IV: Transformers & LLMs](./README.md) | Next: [Chapter 4.3: Post-Training, PEFT, RLHF/DPO & Test-Time Compute](./03-post-training-peft-rlhf-dpo-and-test-time-compute.md)
