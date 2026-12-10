# Chapter 4.2: Tokenization, Pretraining & Neural Scaling Laws

An autoregressive foundation model's upper bound is governed by four tightly coupled systems choices: the discrete subword vocabulary mapping UTF-8 bytes into token IDs, the statistical curation of its multi-trillion-token pretraining mixture, the compute-allocation law balancing model parameters $N$ against training tokens $D$, and the IO-aware distributed kernels executing across thousands of accelerators.
This chapter derives each component from first principles through production `FlashAttention` and 4D cluster parallelism.

---

## 1. Subword Tokenization Internals

Language models map discrete symbol IDs $x_t \in \{0, \dots, V-1\}$ into $\mathbb{R}^{d_{\mathrm{model}}}$ via embedding lookup $\mathbf{E} \in \mathbb{R}^{V \times d_{\mathrm{model}}}$.
Raw byte-level modeling ($V = 256$) eliminates out-of-vocabulary failures altogether, but stretches sequence lengths by $4\times\text{--}5\times$, multiplying quadratic attention prefill FLOPs by $16\times\text{--}25\times$ and exhausting KV-cache memory.
Conversely, closed word-level vocabularies cannot represent inflectional morphology, source code identifiers, or typographical variants.
Modern LLMs rely on **lossless subword tokenization**:

* **Byte-Level Byte-Pair Encoding (BBPE, `GPT-4`, `Llama-3`, `Qwen`, `DeepSeek`)**:
  Starts from the $256$ single-byte UTF-8 primitives so *every* arbitrary byte string is representable without `<UNK>`.
  A regex pre-tokenizer splits raw text across whitespace, punctuation, and Unicode script boundaries (preventing destructive cross-word merges like `"dog."` or `" and\n"`), after which greedy BPE iteratively merges the highest-frequency adjacent pair $(u, v) \to w$ until reaching vocabulary size $V$.
* **Unigram Language Model (`SentencePiece` Unigram)**:
  Initializes an overcomplete seed vocabulary ($\sim 10^6$ candidate substrings), estimates unigram token probabilities $P(w)$ via Expectation-Maximization over all valid lattice segmentations, and iteratively prunes the tokens whose removal incurs the smallest drop in corpus log-likelihood—natively supporting stochastic **subword regularization** during training.

### Vocabulary Sizing ($32\text{k}$ vs. $128\text{k}\text{--}256\text{k}$) & Tokenization Pathologies

| Vocabulary Size $V$ | Representative Families | Untied Emb + LM Head ($d = 4096$) | English Compression (Bytes / Token) | Core Engineering Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| **$32\text{k}\text{--}50\text{k}$** | `Llama-2` ($32\text{k}$), `Mistral-v0.1` | $0.26\text{B}\text{--}0.41\text{B}$ params | $\sim 3.6\text{--}3.9$ | Small output softmax memory; poor code indentation & non-Latin fertility |
| **$128\text{k}\text{--}152\text{k}$** | `Llama-3` ($128\text{k}$), `Qwen-2.5` ($152\text{k}$) | $1.05\text{B}\text{--}1.25\text{B}$ params | $\sim 4.4\text{--}4.8$ | **$15\%\text{--}25\%$ fewer tokens per document** (faster pretraining & decoding) |
| **$256\text{k}$** | `Gemma-2/3` ($256\text{k}$) | $2.10\text{B}$ params | $\sim 4.7+$ (broad multilingual) | Low multilingual tax; requires vocabulary-sharded `ColumnParallel` LM head |

1. **Compression Fertility & Multilingual Tokenization Tax**:
   *Fertility* measures the average number of tokens required to encode one word.
   English-skewed BPE vocabularies impose a $2\times\text{--}4\times$ **multilingual tokenization tax** on non-Latin scripts (Devanagari, Arabic, Telugu, Korean), fragmenting words into UTF-8 byte fallbacks—simultaneously quartering effective context length and tripling user-facing generation latency.
2. **Digit Splitting & Arithmetic Alignment**:
   Unconstrained BPE merges arbitrary digit runs (`"1000"`, `"24"`, `"389"`), forcing models to re-learn arithmetic across thousands of inconsistent token boundaries (`"12" + "345"` vs. `"123" + "45"`).
   Modern tokenizers split digits individually (`0`–`9`) or enforce consistent $1\text{--}3$-digit chunks so decimal place values align deterministically.
3. **Glitch Tokens**:
   When a tokenizer is trained on raw scrapes containing high-frequency artifact strings (e.g., automated forum usernames or log hashes) that are later scrubbed from the **pretraining** dataset, those vocabulary rows receive zero gradient updates—remaining frozen at Step-0 random initialization and provoking erratic completions if triggered at inference.

---

## 2. Autoregressive Pretraining Objective, Perplexity & Bits-Per-Byte (BPB)

Given token sequence $\mathbf{x}_{1:L} = (x_1, \dots, x_L)$, causal pretraining factors the joint distribution via the exact chain rule and minimizes teacher-forced **next-token cross-entropy**:

$$
\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\theta}) = -\frac{1}{L}\sum_{t=1}^{L} \log p_{\boldsymbol{\theta}}\!\left(x_t \mid x_1, \dots, x_{t-1}\right), \qquad \mathrm{PPL} = \exp\!\left(\mathcal{L}_{\mathrm{CE}}\right)
$$

* **Bits-Per-Byte (BPB) for Vocabulary-Agnostic Evaluation**:
  Token-level perplexity $\mathrm{PPL}$ **cannot** compare models with different tokenizers: expanding $V$ from $32\text{k}$ to $128\text{k}$ makes each token span longer substrings with higher per-step uncertainty (raising $\mathcal{L}_{\mathrm{CE}}$) even while compressing the document into far fewer tokens!
  **Bits-Per-Byte (BPB)** normalizes total base-$2$ negative log-likelihood by the invariant raw UTF-8 byte length $N_{\mathrm{bytes}}$ of the evaluation corpus:

$$
\mathrm{BPB} = \frac{1}{N_{\mathrm{bytes}} \ln 2} \sum_{t=1}^{N_{\mathrm{tokens}}} -\log p_{\boldsymbol{\theta}}\!\left(x_t \mid \mathbf{x}_{<t}\right) = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}} \cdot \frac{\mathcal{L}_{\mathrm{CE}}}{\ln 2}
$$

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
5. **Domain Mixture Optimization & Synthetic Annealing**: Upweights code, math, and scientific literature (often tuned on small proxy models via `RegMix` / `DoReMi`), then anneals onto curated textbooks and verified synthetic problem-solution traces during the final $10\%\text{--}20\%$ WSD learning-rate cooldown (after strict $13$-gram + embedding decontamination against evaluation suites).

---

## 4. Neural Scaling Laws: Chinchilla Optimal vs. Inference-Optimal Over-Training

Hoffmann et al. (**Chinchilla**) demonstrated that validation loss $L(N, D)$ over non-embedding parameters $N$ and training tokens $D$ obeys an additive power law:

$$
L(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

where $E \approx 1.69$ nats is irreducible natural-text entropy and empirical exponents satisfy $\alpha \approx 0.34, \beta \approx 0.28$ (close to balanced $\alpha \approx \beta$).

### Chinchilla Compute-Optimal Pretraining ($C_{\mathrm{train}} \approx 6 N D$)

Dense Transformer training requires $\approx 6 N D$ FLOPs ($2N$ forward MACs + $4N$ backward activation/weight VJP MACs per token).
Minimizing $L(N, D)$ subject to $6 N D = C$ via substitution $D = C / (6N)$ and $\frac{\partial L}{\partial N} = 0$ yields $\alpha A N^{-\alpha} = \beta B D^{-\beta}$, hence:

$$
N_{\mathrm{opt}}(C) = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}} \propto C^{0.5}, \qquad D_{\mathrm{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}} \propto C^{0.5}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

Compute-optimal pretraining scales parameters $N$ and tokens $D$ **in equal proportion** ($D_{\mathrm{opt}} \approx 20 N$: e.g., a $70\text{B}$ model trained on $1.4\text{T}$ tokens outperforms a $175\text{B}$ model trained on $300\text{B}$ tokens at identical pretraining FLOPs).

### Inference-Optimal Over-Training

Chinchilla minimizes loss at fixed **training** compute $C_{\mathrm{train}}$, completely ignoring **deployment serving compute** $C_{\mathrm{infer}} = 2 N D_{\mathrm{infer}}$.
When a model will serve hundreds of trillions of production tokens ($D_{\mathrm{infer}} \gg D_{\mathrm{train}}$), minimizing total lifecycle cost $C_{\mathrm{total}} = 6 N D_{\mathrm{train}} + 2 N D_{\mathrm{infer}}$ subject to target quality $L(N, D_{\mathrm{train}}) = L_{\mathrm{target}}$ dictates **deliberate over-training**:
* Training a compact **$7\text{B}\text{--}8\text{B}$ model on $10\text{T}\text{--}15\text{T}+$ tokens** ($1250\text{--}2000$ tokens/parameter—$100\times$ the Chinchilla ratio, as in `Llama-3-8B` and `Qwen-2.5-7B`) spends extra one-time pretraining FLOPs to permanently slash serving VRAM, KV-cache bandwidth, and user latency!

---

## 5. IO-Aware Attention (FlashAttention) & 4D Distributed Parallelism

### FlashAttention: SRAM Tiling & Online Softmax Recurrence

Standard attention materializes $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / \sqrt{d_k} \in \mathbb{R}^{L \times L}$ and $\mathbf{P} = \mathrm{softmax}(\mathbf{S}) \in \mathbb{R}^{L \times L}$ in off-chip GPU HBM ($\sim 3\text{ TB/s}$), stalling Tensor Cores on $O(L^2)$ memory traffic.
**FlashAttention** streams small tiles $(\mathbf{Q}_i, \mathbf{K}_j, \mathbf{V}_j)$ through fast on-chip SRAM ($\sim 19+\text{ TB/s}$) and maintains three running row statistics $(m_i^{(j)}, \ell_i^{(j)}, \widetilde{\mathbf{O}}_i^{(j)})$ updated via the exact **online softmax recurrence**:

$$
m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \mathrm{rowmax}(\mathbf{S}_{ij})\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \mathrm{rowsum}\!\left(e^{\mathbf{S}_{ij} - m_i^{(j)}}\right)
$$

$$
\widetilde{\mathbf{O}}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \widetilde{\mathbf{O}}_i^{(j-1)} + e^{\mathbf{S}_{ij} - m_i^{(j)}} \mathbf{V}_j, \qquad \mathbf{O}_i = \frac{\widetilde{\mathbf{O}}_i^{(T_c)}}{\ell_i^{(T_c)}}
$$

Neither $\mathbf{S}$ nor $\mathbf{P}$ is ever written to HBM—reducing attention memory from **$O(L^2)$ to $O(L)$** with zero approximation (during backward VJP, tiles are recomputed on-chip using the saved $O(L)$ log-sum-exp statistics $m_i + \log \ell_i$).

```mermaid
flowchart TD
    CORPUS["15T Curated & Packed Token Stream (BPB Monitored)"] --> CP["1. Context / Ring Parallelism (Shards Sequence L via Async P2P KV Ring)"]
    CP --> PP["2. Pipeline Parallelism (Inter-Node 1F1B / Zero-Bubble Layer Stages)"]
    PP --> DP["3. Data Parallel / ZeRO-3 / FSDP (Shards 16-Byte/Param State via AllGather + ReduceScatter)"]
    DP --> TP["4. Tensor Parallelism (Intra-Node NVLink Column/Row Matmul Split, TP <= 8)"]
    TP --> KERNEL["GPU Execution: BF16/FP8 Tensor Cores + O(L)-HBM SRAM-Tiled FlashAttention"]
```

### 4D Distributed Parallelism Comparison ($\Psi$ Parameters, $16\Psi$ Bytes Mixed-Precision State)

| Parallelism Axis | Partitioned Dimension | Collective Primitives | Hardware Fabric | Memory & Throughput Profile |
| :--- | :--- | :--- | :--- | :--- |
| **DDP / ZeRO-1,2** | Global batch $B$ + Opt states (`Z1`) + Grads (`Z2`) | `ReduceScatter` (grads) + `AllGather` (weights) | Inter-node RoCE / InfiniBand | Minimal comm overhead; requires full $2\Psi$ `BF16` weights to fit per GPU |
| **ZeRO-3 / FSDP** | Weights + Grads + Opt states ($16\Psi / N_{\mathrm{DP}}$) | Per-layer `AllGather` (fwd/bwd) + `ReduceScatter` (bwd) | High-speed inter-node fabric (overlapped) | Linear memory scaling; sensitive to network latency if micro-batch is small |
| **Tensor Parallel (TP)** | Intra-layer weight columns ($\mathbf{W}_{QKV}, \mathbf{W}_{g,u}$) & rows ($\mathbf{W}_O, \mathbf{W}_d$) | $2\times$ `AllReduce` (or `AllGather`+`ReduceScatter` w/ Seq Parallel) per layer | **Intra-node NVLink / NVSwitch strictly** ($TP \le 8$) | Shards both weights and activations; blocking per-layer sync cannot cross slow inter-node links |
| **Pipeline Parallel (PP)** | Contiguous layer blocks across $p$ stages | Point-to-point boundary activation `Send`/`Recv` | Cross-rack / inter-node links | Tiny bandwidth footprint; incurs pipeline bubble $\frac{p - 1}{m + p - 1}$ across $m$ micro-batches |
| **Context / Ring (CP)** | Sequence axis $L$ into $L / N_{\mathrm{CP}}$ token slices | Ring P2P async $(\mathbf{K}_j, \mathbf{V}_j)$ rotation overlapped with local FlashAttention | Fast intra/inter-node ring | Mandatory for $128\text{k}\text{--}1\text{M}$ context training where single-sequence activations overflow HBM |

---

## 6. Reference Implementation: Tiled Online-Softmax Attention, Chinchilla Solver & BPB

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
    a_coeff: float = 406.4,
    b_coeff: float = 410.7,
    alpha: float = 0.34,
    beta: float = 0.28,
) -> tuple[float, float]:
    """Return (N_opt_params, D_opt_tokens) minimizing L(N, D) = E + A/N^alpha + B/D^beta under C = 6*N*D."""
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

* **Mid-Pretraining Loss Spikes & `z-loss` Stabilization**: At $30\text{B}+$ scale, output LM-head logits drift upward in norm until $\log Z = \log \sum_{v=1}^V e^{z_v}$ approaches `BF16` precision cliffs, triggering abrupt vertical loss spikes. Adding **`z-loss`** regularization $\mathcal{L}_z = 10^{-4} (\log Z)^2$ keeps $\log Z$ anchored near zero while pairing cleanly with `QK-Norm` and skipping anomalous high-gradient-norm batches.
* **Cross-Document Attention Pollution in Unmasked Packing**: Packing documents with `<EOS>` separators *without* block-diagonal `cu_seqlens` masks trains attention heads to leak context across unrelated articles, severely degrading long-context needle-in-a-haystack accuracy.
* **Tokenizer Whitespace / Double-`<BOS>` Serving Bugs**: Prepending `<BOS>` twice (once in chat-template formatting, once inside `tokenizer.encode(..., add_special_tokens=True)`) or leaving trailing whitespace (`"Prompt: "` vs. `"Prompt:"`) shifts subword segmentation at the generation boundary and silently drops benchmark accuracy by $10\%\text{--}30\%$.

---

**Navigation**: Previous: [4.1 Attention & Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md) | Part Index: [Transformers & LLMs](../04-transformers-and-llms/README.md) | Next: [4.3 RAG, Embeddings & Hybrid Retrieval](./03-rag-embeddings-and-hybrid-retrieval.md)
