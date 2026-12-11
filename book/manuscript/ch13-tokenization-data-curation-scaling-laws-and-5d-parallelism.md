# Chapter 13: Tokenization, Pretraining Data Engines, Scaling Laws, and 5D Parallelism

Suppose your infrastructure leadership reserves $1{,}024$ Hopper H100 GPUs for thirty consecutive days—delivering roughly $1.20 \times 10^{24}$ sustained floating-point operations—and tasks your team with pretraining a flagship foundation model.
Before launching a single collective kernel, you must lock in two irreversible decisions: how many non-embedding parameters $N$ to instantiate versus how many curated tokens $D$ to stream through them, and how to partition model state, sequence length, and expert routing across $128$ eight-GPU nodes without stalling Tensor Cores on off-chip HBM or cross-rack network latency.
Optimize purely for lowest validation loss at the end of day thirty, and **Chinchilla compute-optimal scaling** tells you to train a $\sim 105\text{B}$-parameter model on $\sim 1.9\text{T}$ tokens.
Factor in twelve months of high-concurrency production traffic totaling $100\text{T}$ served tokens, however, and that $105\text{B}$ checkpoint becomes economically ruinous—explaining why modern production families deliberately over-train compact $7\text{B}\text{--}8\text{B}$ models on $15\text{T}+$ tokens instead.

Pretraining engineering sits at the intersection of information theory, web-scale data curation, and hardware-conscious distributed systems.
An autoregressive model's ceiling is set jointly by its discrete subword vocabulary, the deduplicated composition of its multi-trillion-token corpus, its Multi-Token Prediction (`MTP`) objective and `WSD` learning-rate cooldown schedule, and the IO-aware **`FlashAttention-2/3`**, native **`FP8` / `MXFP8`**, and **5D Parallelism** kernels that keep thousands of accelerators saturated.
This chapter derives each layer of that pretraining factory from first principles.

## 13.1 Subword Tokenization Internals and Tied High-Vocabulary Trade-Offs

Language models map discrete integer IDs $x_t \in \{0, \dots, V - 1\}$ into continuous vectors via an embedding matrix $\mathbf{E} \in \mathbb{R}^{V \times d_{\mathrm{model}}}$.
Operating directly on raw UTF-8 bytes ($V = 256$) eliminates out-of-vocabulary failures completely, yet stretches sequence length $L$ by $4\times\text{--}5\times$—inflating quadratic attention prefill FLOPs by $16\times\text{--}25\times$ and exhausting KV-cache capacity.
Conversely, closed word-level dictionaries fail on inflectional morphology, compound source-code identifiers, and arbitrary Unicode symbols.
Production foundation models resolve this trade-off through **lossless subword tokenization**:

- **Byte-Level Byte-Pair Encoding (`BBPE`, `GPT-4`, `Llama-3/4`, `Qwen-2.5/3`, `DeepSeek-V3`):** Initializes its base alphabet with all $256$ single-byte UTF-8 values so every arbitrary byte stream encodes without `<UNK>`. A regular-expression pre-tokenizer first splits raw text across whitespace, punctuation, and script boundaries—preventing pathological cross-word merges such as `"dog."` or `" return\n"`—after which greedy BPE iteratively merges the highest-frequency adjacent token pair $(u, v) \to w$ until reaching vocabulary size $V$.
- **Unigram Language Model (`SentencePiece` Unigram):** Starts from an overcomplete seed dictionary ($\sim 10^6$ substrings), estimates token unigram probabilities $P(w)$ via Expectation-Maximization over the dynamic-programming segmentation lattice, and iteratively prunes substrings whose removal degrades corpus log-likelihood least, natively enabling stochastic subword regularization.

| Vocabulary Size $V$ | Representative Families | Emb + LM Head Params ($d = 4096$) | English Bytes / Token | Core Systems & Multilingual Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **$32\text{k}\text{--}50\text{k}$** | `Llama-2` ($32\text{k}$), `Mistral-v0.1` | $0.26\text{B}\text{--}0.41\text{B}$ (untied) | $\sim 3.6\text{--}3.9$ | Low output-softmax VRAM; poor code whitespace & non-Latin fertility |
| **$128\text{k}\text{--}152\text{k}$** | `Llama-3` ($128\text{k}$), `Qwen-2.5/3` ($152\text{k}$) | $1.05\text{B}\text{--}1.25\text{B}$ (untied) | $\sim 4.4\text{--}4.8$ | $15\%\text{--}25\%$ fewer tokens per document (faster prefill & decode) |
| **$256\text{k}\text{--}262\text{k}$** | `Gemma-2` ($256\text{k}$), `Gemma-3` ($262\text{k}$) | **$1.05\text{B}\text{--}1.07\text{B}$ tied** ($2.1\text{B}+$ untied) | $\sim 4.7+$ (broad multilingual) | Ties $\mathbf{W}_{\mathrm{LM}} = \mathbf{E}^\top$ to avoid $2.1\text{B}$ untied parameter tax; requires vocab-sharded softmax |

Expanding $V$ from $32\text{k}$ to $128\text{k}\text{--}262\text{k}$ compresses source code and non-Latin scripts substantially, mitigating the **multilingual tokenization tax** where English-centric vocabularies fragment Devanagari, Arabic, Telugu, or Korean words into $2\times\text{--}4\times$ more byte-fallback tokens (simultaneously quartering effective context length and tripling decode latency).
Three subtle tokenizer failure modes demand proactive auditing.
First, unconstrained BPE merges arbitrary numeric runs (`"1024"`, `"39"`), forcing arithmetic circuits to relearn addition across inconsistent place-value splits; modern tokenizers split digits individually (`0`–`9`) or enforce uniform $1\text{--}3$-digit chunks.
Second, **glitch tokens** arise whenever high-frequency scraper artifacts present during tokenizer training are later filtered out of pretraining corpora—leaving their embedding rows frozen at Step-0 random noise.
Third, prepending `<BOS>` twice at serving time (once in chat templating, once inside `encode(add_special_tokens=True)`) or leaving trailing prompt spaces (`"Answer: "` vs. `"Answer:"`) shifts boundary subword merges and degrades benchmark accuracy by $10\%\text{--}30\%$.

## 13.2 Autoregressive Objectives: Bits-Per-Byte, Multi-Token Prediction, and Packing

Given token sequence $\mathbf{x}_{1:L} = (x_1, \dots, x_L)$, causal pretraining factors the joint distribution via the chain rule and minimizes teacher-forced **next-token cross-entropy** in natural units (nats):

$$
\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\theta}) = -\frac{1}{L}\sum_{t=1}^{L} \ln p_{\boldsymbol{\theta}}\!\left(x_t \mid x_1, \dots, x_{t-1}\right), \qquad \mathrm{PPL} = \exp\!\left(\mathcal{L}_{\mathrm{CE}}\right)
$$

At $30\text{B}+$ scale, output LM-head logits can drift upward in norm until $\ln Z = \ln \sum_{v=1}^V e^{z_v}$ hits `BF16` precision cliffs; adding auxiliary **`z-loss`** regularization $\mathcal{L}_z = 10^{-4}(\ln Z)^2$ anchors the log-partition function near zero.
Crucially, raw token perplexity $\mathrm{PPL}$ **cannot** compare checkpoints across different tokenizers: enlarging $V$ from $32\text{k}$ to $256\text{k}$ makes each token represent a longer, harder-to-predict span (raising $\mathcal{L}_{\mathrm{CE}}$) even while reducing total document uncertainty!
**Bits-Per-Byte (`BPB`)** eliminates vocabulary bias by normalizing total base-$2$ negative log-likelihood against the invariant UTF-8 byte length $N_{\mathrm{bytes}}$ of the held-out corpus:

$$
\mathrm{BPB} = \frac{1}{N_{\mathrm{bytes}} \ln 2} \sum_{t=1}^{N_{\mathrm{tokens}}} -\ln p_{\boldsymbol{\theta}}\!\left(x_t \mid \mathbf{x}_{<t}\right) = \frac{N_{\mathrm{tokens}}}{N_{\mathrm{bytes}}} \cdot \frac{\mathcal{L}_{\mathrm{CE}}}{\ln 2}
$$

Standard next-token loss supervises only immediate continuation $x_{t+1}$ at step $t$.
**Multi-Token Prediction (`MTP`, `DeepSeek-V3`)** attaches $K$ sequential causal prediction modules ($K = 1$ or $2$ extra lookahead depths), where module $k$ projects normalized depth-$(k-1)$ state concatenated with the shifted ground-truth token embedding $[\mathrm{RMSNorm}(\mathbf{h}_t^{(k-1)});\, \mathrm{RMSNorm}(\mathbf{e}(x_{t+k}))]$ through a lightweight Transformer block sharing the main embedding and LM head:

$$
\mathcal{L}_{\mathrm{total}}(\boldsymbol{\theta}) = \mathcal{L}_{\mathrm{CE}}^{(0)}(\boldsymbol{\theta}) + \frac{\lambda_{\mathrm{MTP}}}{K}\sum_{k=1}^{K} \left(-\frac{1}{L - 1 - k}\sum_{t=1}^{L - 1 - k} \ln p_{\boldsymbol{\theta}}^{(k)}\!\left(x_{t+1+k} \mid \mathbf{x}_{\le t+k}\right)\right)
$$

`MTP` densifies gradient supervision per token—forcing internal representations to plan multi-step syntactic and algorithmic lookahead—and doubles at deployment as a zero-extra-checkpoint **self-speculative decoding drafter** with $85\%\text{--}90\%$ token acceptance (Chapter 16).
To avoid wasting half of cluster FLOPs on `<PAD>` tokens across variable-length web articles, production loaders concatenate documents end-to-end into full length-$L$ buffers separated by `<EOS>`, passing cumulative sequence boundaries (`cu_seqlens`) into `FlashAttention` alongside per-document reset `RoPE` offsets ($0 \dots L_d - 1$) so block-diagonal causal masks strictly isolate unrelated documents.

## 13.3 Web-Scale Data Engines and WSD Cooldown Annealing

At fixed compute, corpus curation dominates raw crawl volume (`FineWeb-Edu`, `DCLM`).
Modern $15\text{T}$-token pretraining engines filter petabytes of CommonCrawl archives through five stages:
1. **URL Filtering and Structure-Preserving Extraction:** Drops spam/malware domains and extracts main-body prose (`Trafilatura` / `Resiliparse`) while preserving code indentation and mathematical LaTeX markup.
2. **Heuristic and Line-Level Hygiene:** Eliminates documents with degenerate symbol-to-word ratios, missing function words, boilerplate navigation menus, and PII patterns.
3. **Global Fuzzy Deduplication (`MinHash` + `LSH`):** Exact pairwise Jaccard comparison $J(A, B) = \lvert A \cap B \rvert / \lvert A \cup B \rvert$ across $N_{\mathrm{docs}} = 10^{10}$ web pages would require $O(N_{\mathrm{docs}}^2)$ operations. `MinHash` hashes $5$-gram or $13$-gram document shingles under $K$ independent universal permutations so collision probability equals $J(A, B)$ with standard error $O(1 / \sqrt{K})$; partitioning those $K = b \cdot r$ signature rows into $b$ **Locality-Sensitive Hashing (`LSH`)** bands of $r$ rows induces an S-curve candidate threshold $\tau \approx (1 / b)^{1 / r}$, clustering syndicated SEO spam and near-duplicate boilerplate in linear $O(N_{\mathrm{docs}})$ time.
4. **Distilled Model-Based Quality Classifiers:** Trains fast `fastText` or compact bi-encoder scorers on LLM-judged educational and reasoning rubrics to keep only the top $10\%\text{--}20\%$ highest-utility web prose.
5. **Domain Mixture Tuning and `WSD` Cooldown:** Optimizes code, math, and multilingual weights on proxy models (`RegMix` / `DoReMi`) under a **Warmup-Stable-Decay (`WSD`)** schedule (Chapter 8)—holding peak learning rate constant across $80\%\text{--}90\%$ of tokens before rapidly annealing over the final $10\%\text{--}20\%$ onto curated textbooks and verified synthetic STEM/code traces (following strict $13$-gram + embedding decontamination against evaluation benchmarks).

## 13.4 Neural Scaling Laws: Chinchilla Optimal vs. Inference-Optimal Over-Training

Hoffmann et al. (**Chinchilla**) showed that pretraining validation loss $\mathcal{L}(N, D)$ over non-embedding parameters $N$ and training tokens $D$ follows an additive power law above irreducible text entropy $E$:

$$
\mathcal{L}(N, D) = E + \frac{A}{N^\alpha} + \frac{B}{D^\beta}
$$

Minimizing $\mathcal{L}(N, D)$ subject to fixed dense training compute $C_{\mathrm{train}} = 6 N D$ ($2N$ forward + $4N$ backward VJP FLOPs/token) proceeds by substituting $D = C_{\mathrm{train}} / (6N)$ and setting the unconstrained derivative with respect to $N$ to zero:

$$
\frac{d}{dN}\!\left(E + A N^{-\alpha} + B \left(\frac{C_{\mathrm{train}}}{6N}\right)^{-\beta}\right) = -\alpha A N^{-\alpha - 1} + \beta B \left(\frac{C_{\mathrm{train}}}{6}\right)^{-\beta} N^{\beta - 1} = 0
$$

Equating $\alpha A N^{-\alpha} = \beta B D^{-\beta}$ solves in closed form to the **Chinchilla compute-optimal** allocation laws:

$$
N_{\mathrm{opt}}(C) = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\mathrm{opt}}(C) = G^{-1}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}, \qquad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

While Hoffmann et al.'s empirical IsoFLOP fits established balanced scaling ($N_{\mathrm{opt}} \propto C^{0.5}, D_{\mathrm{opt}} \propto C^{0.5}$) and the canonical **$D_{\mathrm{opt}} \approx 20 N_{\mathrm{opt}}$** rule, their published Approach-3 parametric table contained an optimizer-fit discrepancy ($\beta = 0.28$ vs. $\alpha = 0.34$).
**Besiroglu et al. (2024)** re-estimated the parametric surface accurately ($E = 1.8172, A = 482.01, B = 2085.43, \alpha = 0.3478, \beta = 0.3658$), giving scaling exponents $(0.513, 0.487) \approx (0.50, 0.50)$ and reproducing $D_{\mathrm{opt}} / N_{\mathrm{opt}} \approx 18\text{--}20$ across frontier budgets.

### Worked Numerical Example 13.1 — Chinchilla Compute-Optimal vs. 100T-Token Lifecycle Over-Training

Crucially, Chinchilla ignores **lifetime deployment compute** $C_{\mathrm{infer}} = 2 N D_{\mathrm{infer}}$.
Returning to our opening $1{,}024$-H100 thirty-day budget ($C_{\mathrm{train}} = 1.20 \times 10^{24}\text{ FLOPs}$ at $\sim 452\text{ TFLOP/s}$ sustained/GPU), Besiroglu's Chinchilla solver prescribes **$N_{\mathrm{opt}} = 105.25\text{B}$ parameters** trained on **$D_{\mathrm{opt}} = 1.90\text{T}$ tokens** ($D_{\mathrm{opt}} / N_{\mathrm{opt}} = 18.05$, reaching $\mathcal{L} = 1.9552\text{ nats}$).
Now suppose instead we target a high-traffic production tier serving $D_{\mathrm{infer}} = 100\text{T}$ lifetime tokens and over-train a compact **$8\text{B}$ model on $15\text{T}$ tokens** ($1{,}875\text{ tokens/param}$—over $100\times$ the Chinchilla ratio!).
Pretraining the $8\text{B}$ checkpoint consumes $C_{\mathrm{train}} = 6(8 \times 10^9)(15 \times 10^{12}) = 7.20 \times 10^{23}\text{ FLOPs}$ ($18$ days on the cluster) and achieves $\mathcal{L}(8\text{B}, 15\text{T}) = 2.0221\text{ nats}$.
Matching that exact $\mathcal{L} = 2.0221\text{ nats}$ quality along the Chinchilla curve requires a **$33.77\text{B}$-parameter model** trained on $644.7\text{B}$ tokens—costing just $1.31 \times 10^{23}\text{ FLOPs}$ to pretrain ($5.5\times$ cheaper upfront).
Across $D_{\mathrm{infer}} = 100\text{T}$ served tokens, however, total lifecycle compute $C_{\mathrm{total}} = 6 N D_{\mathrm{train}} + 2 N D_{\mathrm{infer}}$ reaches $1.31 \times 10^{23} + 6.75 \times 10^{24} = \mathbf{6.88 \times 10^{24}}\text{ FLOPs}$ (plus $67.5\text{ GB}$ `BF16` weights) for the $33.77\text{B}$ Chinchilla model versus $7.20 \times 10^{23} + 1.60 \times 10^{24} = \mathbf{2.32 \times 10^{24}}\text{ FLOPs}$ (and $16\text{ GB}$ `BF16` weights) for the over-trained $8\text{B}$ model—a **$2.97\times$ net lifecycle compute savings** and $4.2\times$ smaller serving footprint!

## 13.5 FlashAttention-3, Native FP8 Pretraining, and 5D Parallelism

Unfused attention materializes $L \times L$ score and probability matrices $(\mathbf{S}, \mathbf{P})$ in off-chip GPU HBM ($\sim 3.35\text{ TB/s}$ on H100), stalling Tensor Cores on $O(L^2)$ memory traffic.
**`FlashAttention`** streams tiles $(\mathbf{Q}_i, \mathbf{K}_j, \mathbf{V}_j)$ through on-chip SRAM ($\sim 20+\text{ TB/s}$) and updates running row statistics $(m_i^{(j)}, \ell_i^{(j)}, \widetilde{\mathbf{O}}_i^{(j)})$ via the exact **online softmax recurrence**:

$$
m_i^{(j)} = \max\!\left(m_i^{(j-1)},\, \mathrm{rowmax}(\mathbf{S}_{ij})\right), \qquad \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \mathrm{rowsum}\!\left(e^{\mathbf{S}_{ij} - m_i^{(j)}}\right)
$$

$$
\widetilde{\mathbf{O}}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \widetilde{\mathbf{O}}_i^{(j-1)} + e^{\mathbf{S}_{ij} - m_i^{(j)}} \mathbf{V}_j, \qquad \mathbf{O}_i = \frac{\widetilde{\mathbf{O}}_i^{(T_c)}}{\ell_i^{(T_c)}}
$$

Neither $\mathbf{S}$ nor $\mathbf{P}$ ever touches HBM, slashing attention memory from **$O(L^2)$ to $O(L)$** with zero numerical approximation (and recomputing tiles during backward VJP from the saved $O(L)$ log-sum-exp vector $m_i + \ln \ell_i$).
While `FlashAttention-2` parallelizes outer loops across query blocks and minimizes non-matmul instructions, **`FlashAttention-3`** exploits Hopper and Blackwell hardware asynchrony via warp-group specialization: producer warps issue asynchronous **TMA (Tensor Memory Accelerator)** HBM-to-SRAM bulk transfers while consumer warps overlap asynchronous **`WGMMA`** Tensor Core `GEMM`s on tile $j + 1$ directly with `FP32` special-function (`exp`) rescaling on tile $j$—reaching $\sim 75\%$ of peak hardware TFLOP/s.
During single-token autoregressive decoding ($L_q = 1$), parallelizing solely over batch and heads leaves most GPU Streaming Multiprocessors idle at moderate concurrency; **`FlashDecoding`** splits the historical KV cache ($L_k \gg 1$) across $S$ parallel SM chunks, returning partial tuples $(m^{(s)}, \ell^{(s)}, \widetilde{\mathbf{o}}^{(s)})$ merged via one associative reduction $m = \max_s m^{(s)}$, $\ell = \sum_s e^{m^{(s)} - m}\ell^{(s)}$, and $\mathbf{o} = \frac{1}{\ell}\sum_s e^{m^{(s)} - m}\widetilde{\mathbf{o}}^{(s)}$.

Frontier pretraining (`DeepSeek-V3`, Blackwell `MXFP8` stacks) executes forward and backward linear `GEMM`s directly in 8-bit `E4M3` floating point—doubling Tensor Core throughput and halving activation collective bandwidth relative to `BF16`—while matching `BF16` convergence through three numerical safeguards:
1. **Fine-Grained Tile and Microscaling Blocks:** Dynamic **$1 \times 128$ per-token activation tile scales** paired with **$128 \times 128$ per-block weight scales** (or hardware **`MXFP8`** $32$-element shared `E8M0` exponent scales on Blackwell) isolate emergent outlier channels locally so normal features retain full 3-bit mantissa precision.
2. **Periodic `FP32` Register Accumulation:** Promoting partial WGMMA dot products into full `FP32` CUDA or Tensor Core accumulators every $N_C = 128$ inner elements eliminates low-precision internal accumulator drift.
3. **High-Precision Master State and Sensitive Subgraphs:** Master weights, AdamW first and second moments, token embeddings, output LM heads, `RMSNorm`, attention softmax, and `MoE` router projections remain in `BF16` or `FP32`.

```mermaid
flowchart TD
    MESH["5D Cluster Device Mesh: N_GPUs = N_DP x N_PP x N_CP x N_EP x N_TP"] --> OUTER["Outer Inter-Pod Fabric (IB / RoCE): Data Parallel (ZeRO / FSDP) x Pipeline Parallel (1F1B / DualPipe)"]
    OUTER --> MID["Mid Intra-Pod Fabric (Rail IB / Multi-Node NVLink): Context Parallel (Ring KV) x Expert Parallel (DeepEP All-to-All)"]
    MID --> INNER["Inner Intra-Node Domain (NVLink / NVSwitch, TP <= 8): Tensor + Sequence Parallel Column/Row GEMMs"]
    INNER --> SM["Per-GPU Execution: 1x128 / 128x128 FP8 or MXFP8 Tensor Cores + FlashAttention-3 Async TMA/WGMMA"]
```

Scaling $16\Psi$ bytes of mixed-precision training state across thousands of GPUs maps five orthogonal parallelism axes onto the physical network hierarchy:

| Parallelism Axis | Partitioned Tensor Axis | Collective Primitives | Physical Interconnect | Memory & Latency Profile |
| :--- | :--- | :--- | :--- | :--- |
| **`DDP` / `ZeRO-1,2`** | Batch $B$ + Opt (`Z1`) + Grads (`Z2`) | `ReduceScatter` + `AllGather` | Inter-pod RoCE / InfiniBand | Minimal comm; full $2\Psi$ `BF16` ($1\Psi$ `FP8`) weights per subgroup |
| **`ZeRO-3` / `FSDP`** | Full $16\Psi / N_{\mathrm{DP}}$ model state | Per-layer `AllGather` + `ReduceScatter` | Overlapped high-speed fabric | Linear VRAM scaling; stalls if micro-batch compute cannot hide latency |
| **Pipeline (`PP`)** | Contiguous layer stages ($p$ stages) | P2P boundary `Send` / `Recv` | Cross-rack / inter-pod links | Tiny message volume; `Zero-Bubble` / `DualPipe` hides $\frac{p-1}{m+p-1}$ bubble |
| **Context (`CP`)** | Sequence $L$ into $L / N_{\mathrm{CP}}$ slices | Async Ring P2P $(\mathbf{K}_j, \mathbf{V}_j)$ rotation | Fast intra-pod ring | Mandatory at $L \ge 128\text{k}$ where single-sequence activations overflow HBM |
| **Expert (`EP`)** | Routed `MoE` experts ($E / N_{\mathrm{EP}}$/rank) | Dispatch & combine `All-to-All` | Multi-node NVLink + RDMA (`DeepEP`) | Scales `MoE` weights at fixed FLOPs; overlaps comm via dual micro-batches |
| **Tensor (`TP`)** | Intra-layer columns & rows (+ `SP`) | $2\times$ `AllGather` + `ReduceScatter`/layer | **Intra-node NVSwitch strictly ($TP \le 8$)** | Blocking per-layer sync; crossing node boundaries destroys `MFU` |

Coordinating all five dimensions simultaneously requires matching each collective's latency sensitivity to the physical switch hierarchy.
Inside an $8$-GPU server, **Tensor Parallelism (`TP`)** pairs column-sharded projections ($\mathbf{W}_{QKV}, \mathbf{W}_{g,u}$) with row-sharded output projections ($\mathbf{W}_O, \mathbf{W}_d$) and **Sequence Parallelism (`SP`)** (sharding `RMSNorm` and residual dropout activations $1 / N_{\mathrm{TP}}$ along sequence length $L$, exchanging `AllReduce` for equal-volume `AllGather` + `ReduceScatter` over $900\text{ GB/s}$ NVSwitch).
Across racks, **Pipeline Parallelism (`PP`)** divides $N_{\mathrm{layers}}$ into $p$ contiguous stages executing $m$ micro-batches under **`1F1B` (One-Forward-One-Backward)** scheduling, incurring baseline startup/drain idle bubble fraction $\frac{p - 1}{m + p - 1}$.
Modern frontier schedulers eliminate even that residual bubble: **`Zero-Bubble` PP** splits the backward VJP into activation gradient $B_x$ (needed immediately by stage $s - 1$) and deferred weight gradient $B_W$ (scheduled into pipeline idle slots), while **`DualPipe`** (`DeepSeek-V3`) interleaves bidirectional forward/backward micro-batch streams so cross-node `EP` `All-to-All` RDMA dispatches hide completely behind local `FP8` Tensor Core `GEMM`s.
When `ZeRO-1` shards the $12\Psi$-byte `FP32` master-weight and AdamW moment state across $N_{\mathrm{DP}}$ data-parallel replicas while `BF16` weights ($2\Psi$) and `BF16` gradients ($2\Psi$) shard across $N_{\mathrm{TP}} N_{\mathrm{PP}}$ model-parallel ranks, per-GPU static state reduces cleanly to:

$$
\mathrm{Bytes}_{\mathrm{static}}^{\mathrm{GPU}} = \frac{4\Psi}{N_{\mathrm{TP}} N_{\mathrm{PP}}} + \frac{12\Psi}{N_{\mathrm{TP}} N_{\mathrm{PP}} N_{\mathrm{DP}}}
$$

leaving predictable HBM headroom for `CP`-sharded sequence activations and collective communication buffers.

Beyond static parameters, per-GPU activation memory governs maximum micro-batch size and sequence length $L$ before HBM exhaustion. Without checkpointing, caching all intermediate `BF16` linear, `SwiGLU`, and normalization tensors across $N_{\mathrm{layers}}$ blocks consumes roughly $(12\text{--}18) L B d N_{\mathrm{layers}} / (N_{\mathrm{TP}} N_{\mathrm{CP}})$ bytes even when `FlashAttention-3` avoids $O(L^2)$ score matrices. **Selective activation checkpointing** recomputes only memory-heavy attention and `SwiGLU` gate intermediates while retaining `GEMM` inputs, whereas **full block checkpointing** saves solely the `SP`- and `CP`-sharded boundary hidden states—shrinking total activation HBM to $\approx 2 L B d N_{\mathrm{layers}} / (N_{\mathrm{TP}} N_{\mathrm{CP}})$ bytes at a $\sim 33\%$ recomputation FLOP tax ($6ND \to 8ND$). Notice also that while baseline `ZeRO-1` above shards optimizer states strictly across $N_{\mathrm{DP}}$, production engines (`Megatron-Core`) flatten the joint `DP` $\times$ `CP` axes—since `CP` ranks hold distinct sequence slices of identical weights—dividing the $12\Psi$ master/AdamW state by an extra factor of $N_{\mathrm{CP}}$. Finally, because attention compute grows as $O(L^2)$ while over $95\%$ of web documents span fewer than $8\text{k}$ tokens, frontier runs execute **staged long-context annealing**: training $85\%+$ of all tokens at $L = 4{,}096\text{--}8{,}192$ ($N_{\mathrm{CP}} = 1$) to maximize Tensor-Core token throughput. Only during the final `WSD` cooldown stage does the cluster enable Ring/Ulysses Context Parallelism ($N_{\mathrm{CP}} = 4\text{--}16$), extend `RoPE` $\theta_{\mathrm{base}}$ (or apply `YaRN`), and anneal on long-form repositories, textbooks, and multi-document reasoning traces across $32\text{k}\text{--}128\text{k}+$ windows.

Listing 13.1 provides an exact SRAM-tiled causal online-softmax reference kernel, Besiroglu-calibrated Chinchilla compute solver, and vocabulary-agnostic `BPB` evaluator.

### Listing 13.1 — Tiled Online-Softmax Causal Attention, Calibrated Chinchilla Solver, and Bits-Per-Byte

```python
# Listing 13.1: Tiled Online-Softmax Causal Attention, Calibrated Chinchilla Solver, and BPB
import math
import torch
from torch import Tensor


def flash_attention_online_softmax(q: Tensor, k: Tensor, v: Tensor, block_size: int = 64) -> Tensor:
    """Exact causal O(L)-memory tiled attention via online log-sum-exp rescaling on (L, d) tensors."""
    seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.zeros((seq_len, v.size(-1)), device=q.device, dtype=torch.float32)

    for i0 in range(0, seq_len, block_size):
        i1 = min(i0 + block_size, seq_len)
        q_tile = q[i0:i1].float()
        b_r = q_tile.size(0)

        m_i = torch.full((b_r, 1), -torch.inf, device=q.device, dtype=torch.float32)
        l_i = torch.zeros((b_r, 1), device=q.device, dtype=torch.float32)
        o_i = torch.zeros((b_r, v.size(-1)), device=q.device, dtype=torch.float32)

        for j0 in range(0, i1, block_size):  # Causal bound j0 < i1 skips strictly future key blocks
            j1 = min(j0 + block_size, seq_len)
            k_tile = k[j0:j1].float()
            v_tile = v[j0:j1].float()

            scores = (q_tile @ k_tile.T) * scale
            q_pos = torch.arange(i0, i1, device=q.device).unsqueeze(1)
            k_pos = torch.arange(j0, j1, device=q.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, -torch.inf)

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
    """Return (N_opt_params, D_opt_tokens) minimizing L(N, D) = E + A/N^alpha + B/D^beta under C = 6*N*D."""
    if compute_flops <= 0.0:
        raise ValueError("compute_flops must be positive")
    g = ((alpha * a_coeff) / (beta * b_coeff)) ** (1.0 / (alpha + beta))
    budget = compute_flops / 6.0
    return g * (budget ** (beta / (alpha + beta))), (1.0 / g) * (budget ** (alpha / (alpha + beta)))


def compute_bits_per_byte(mean_token_ce_nats: float, num_tokens: int, utf8_byte_len: int) -> float:
    """Convert per-token cross-entropy (in nats) into vocabulary-agnostic Bits-Per-Byte (BPB)."""
    if utf8_byte_len <= 0:
        raise ValueError("utf8_byte_len must be positive")
    return (num_tokens / utf8_byte_len) * (mean_token_ce_nats / math.log(2.0))


def flash_decoding_merge_chunks(chunk_max: Tensor, chunk_sum: Tensor, chunk_unnorm_out: Tensor) -> Tensor:
    """Merge S parallel split-KV FlashDecoding partial outputs of shapes (S, 1), (S, 1), (S, d)."""
    m_global = chunk_max.max(dim=0, keepdim=True).values
    scales = torch.exp(chunk_max - m_global)
    l_global = (scales * chunk_sum).sum(dim=0, keepdim=True)
    return ((scales * chunk_unnorm_out).sum(dim=0, keepdim=True) / l_global).squeeze(0)


if __name__ == "__main__":
    torch.manual_seed(42)
    q_t, k_t, v_t = torch.randn(96, 32), torch.randn(96, 32), torch.randn(96, 32)
    out_tiled = flash_attention_online_softmax(q_t, k_t, v_t, block_size=32)
    out_ref = torch.nn.functional.scaled_dot_product_attention(
        q_t.unsqueeze(0), k_t.unsqueeze(0), v_t.unsqueeze(0), is_causal=True
    ).squeeze(0)
    assert torch.allclose(out_tiled, out_ref, atol=1e-5)

    n_opt, d_opt = chinchilla_optimal_allocation(1.20e24)
    assert 104e9 < n_opt < 106e9 and 1.88e12 < d_opt < 1.92e12
    assert compute_bits_per_byte(2.58, 2_150_000, 10_000_000) < compute_bits_per_byte(2.10, 2_800_000, 10_000_000)
```

> **Production Postmortem — Document-Boundary Bleed in Packed Sequences and Cross-Node TP Stalls:** During pretraining of a multi-trillion-token model family across an InfiniBand-linked H100 cluster, back-to-back packing and mesh-topology oversights silently burned thousands of GPU-hours before telemetry caught them. In the $14\text{B}$ run at $L = 8{,}192$, short articles separated by `<EOS>` were concatenated under a monolithic lower-triangular causal mask rather than passing `cu_seqlens` document boundaries and reset `RoPE` indices into `FlashAttention`; short-context perplexity looked completely normal, yet `YaRN` extension to $128\text{k}$ plunged multi-document needle-in-a-haystack recall below $38\%$ because heads had spent $3\text{T}$ tokens learning spurious cross-article correlations across `<EOS>` without ever seeing reset local `RoPE` phases at mid-buffer offsets—requiring `flash_attn_varlen_func` with per-document `position_ids` across a $50\text{B}$-token `WSD` cooldown to restore $99.4\%$ recall. Weeks later, scaling the $70\text{B}$ job with `TP = 16` across two $8$-GPU nodes over $400\text{ Gb/s}$ InfiniBand—rather than confining `TP = 8` inside $900\text{ GB/s}$ NVSwitch and spanning nodes via `PP = 2`—forced blocking per-sublayer `TP` activation collectives over inter-node PCIe/IB links $160$ times per step, collapsing cluster `MFU` from $48\%$ to $14\%$ overnight.

## Key Engineering Takeaways

1. **Evaluate across tokenizers exclusively in Bits-Per-Byte (`BPB`):** High-compression $128\text{k}\text{--}262\text{k}$ `BBPE` vocabularies (with tied embeddings at $V \ge 256\text{k}$) cut document token counts by $\sim 20\%$ and accelerate inference even when per-token $\mathcal{L}_{\mathrm{CE}}$ rises numerically.
2. **Size $N$ and $D$ for total lifecycle compute, not training-end loss alone:** Over-training compact $7\text{B}\text{--}8\text{B}$ models to $1{,}000\text{--}2{,}000$ tokens/parameter (`WSD` schedule + `MTP` lookahead heads) saves $3\times+$ in combined training-plus-serving FLOPs once lifetime traffic exceeds tens of trillions of tokens.
3. **Keep attention inside SRAM, `FP8` scales fine-grained, and long context staged:** Use `FlashAttention-3` online softmax with strict `cu_seqlens` document isolation, pair `E4M3` `FP8` Tensor Core `GEMM`s with $1 \times 128$ / $128 \times 128$ tile scaling plus `FP32` accumulation, and train $85\%+$ of tokens at $4\text{k}\text{--}8\text{k}$ before enabling `CP` long-context annealing during `WSD` cooldown.
4. **Align 5D parallelism axes strictly with interconnect bandwidth:** Confine `TP` ($\le 8$) inside intra-node NVSwitch domains, route `CP` and `EP` over low-latency intra-pod fabrics, and span inter-pod links via `PP` (`Zero-Bubble`/`DualPipe`) and overlapped `ZeRO`/`FSDP`.

A pretrained checkpoint emerging from this 5D cluster knows world syntax, code structure, and broad factual associations, yet possesses no concept of user intent, refusal boundaries, or multi-step self-verification.
Chapter 14 transforms that raw sequence predictor into an aligned, tool-using reasoning system via `LoRA`/`QLoRA`, closed-form `DPO`, verifiable-reward RL (`GRPO`/`DAPO`), and test-time compute search.

## Exercises

**Exercise 13.1 (Vocabulary Compression vs. Bits-Per-Byte Parity):** Suppose a held-out multilingual source-code benchmark occupies exactly $N_{\mathrm{bytes}} = 10{,}000{,}000$ raw UTF-8 bytes. Model A uses a $32\text{k}$ tokenizer compressing the corpus into $N_{\mathrm{tok}, A} = 2{,}800{,}000$ tokens and achieves validation cross-entropy $\mathcal{L}_{\mathrm{CE}, A} = 2.10\text{ nats/token}$. Model B uses a $128\text{k}$ `BBPE` tokenizer compressing the exact same corpus into $N_{\mathrm{tok}, B} = 2{,}150{,}000$ tokens and achieves higher per-token cross-entropy $\mathcal{L}_{\mathrm{CE}, B} = 2.58\text{ nats/token}$. (a) Compute token-level perplexities $\mathrm{PPL}_A$ and $\mathrm{PPL}_B$ alongside exact `BPB` scores $\mathrm{BPB}_A$ and $\mathrm{BPB}_B$, identifying which model assigns higher probability to the underlying UTF-8 corpus. (b) Calculate the relative reduction in autoregressive decoding steps and KV-cache HBM footprint achieved by Model B on this corpus at matched decoder architecture.

**Exercise 13.2 (Online Softmax Algebraic Equivalence Proof):** Let a row of pre-softmax attention scores $\mathbf{s} \in \mathbb{R}^L$ and values $\mathbf{V} \in \mathbb{R}^{L \times d}$ be partitioned into two arbitrary contiguous tiles $\mathbf{s} = [\mathbf{s}^{(1)}; \mathbf{s}^{(2)}]$ and $\mathbf{V} = [\mathbf{V}^{(1)}; \mathbf{V}^{(2)}]$. Given Tile-1 statistics $m^{(1)} = \max(\mathbf{s}^{(1)})$, $\ell^{(1)} = \sum_r e^{s_r^{(1)} - m^{(1)}}$, and $\widetilde{\mathbf{o}}^{(1)} = e^{\mathbf{s}^{(1)} - m^{(1)}} \mathbf{V}^{(1)}$, prove algebraically that applying a single `FlashAttention` online-softmax step on Tile 2 with $m^{(2)} = \max(m^{(1)}, \max(\mathbf{s}^{(2)}))$ produces $\mathbf{o} = \widetilde{\mathbf{o}}^{(2)} / \ell^{(2)}$ identically equal to full-row $\mathrm{softmax}(\mathbf{s})\mathbf{V}$, and confirm that every exponentiated term in the update is bounded inside $(0, 1]$.

**Exercise 13.3 (5D Parallelism Memory Sizing and Pipeline Bubble Arithmetic):** Consider dense `BF16`/mixed-precision pretraining ($16\Psi$ bytes static model + gradient + `FP32` master/AdamW state) of a $\Psi = 70 \times 10^9$ parameter model across a $512$-GPU cluster ($64$ nodes $\times 8$ `$80\text{ GiB}$` H100 GPUs) arranged as $N_{\mathrm{TP}} = 8$ (intra-node), $N_{\mathrm{PP}} = 4$ (inter-node), $N_{\mathrm{CP}} = 2$, and $N_{\mathrm{DP}} = 8$ (`ZeRO-1` optimizer-state sharding across the `DP` axis only, while weights and gradients are sharded across `TP` $\times$ `PP`). (a) Verify $N_{\mathrm{TP}} N_{\mathrm{PP}} N_{\mathrm{CP}} N_{\mathrm{DP}} = 512$ and compute the exact static bytes (and GiB, $1\text{ GiB} = 2^{30}\text{ B}$) consumed per GPU by `BF16` weights, `BF16` gradients, and `ZeRO-1`-sharded `FP32` master weights + AdamW moments, calculating how many GiB per GPU remain for activations and communication buffers. (b) Under standard `1F1B` pipeline scheduling across $p = N_{\mathrm{PP}} = 4$ stages, compute the minimum number of micro-batches $m$ per pipeline flush required to hold the pipeline bubble fraction $\frac{p - 1}{m + p - 1} \le 0.10$.
