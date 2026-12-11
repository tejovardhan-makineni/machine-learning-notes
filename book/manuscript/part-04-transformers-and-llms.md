# Part IV: Transformers and Large Language Models

Deep learning's classical era (Part III) fragmented perception and sequence modeling across modality-specific geometric priors: translation-equivariant convolutions for spatial lattices, gated recurrences for ordered streams, and sparse message passing for relational topologies.
The **Transformer** unified modern artificial intelligence around a single hardware-aligned primitive: differentiable, content-addressable self-attention over tokenized sequences.
Because self-attention resolves arbitrary long-range dependencies in $O(1)$ sequential graph hops while mapping every projection and contextual interaction onto dense Tensor Core matrix multiplications, model capacity began scaling predictably across five orders of magnitude in floating-point compute.
What had previously been an artisanal search over domain-specific wiring diagrams became a unified discipline governed by data curation, numerical conditioning, and memory-hierarchy physics.

Scaling autoregressive next-token prediction across trillions of web, source-code, and scientific tokens uncovered smooth power-law improvements in validation cross-entropy alongside emergent in-context synthesis.
Yet a raw pretrained language model remains purely a conditional distribution over internet document continuations—equally willing to complete a rigorous mathematical proof, echo a subtle security vulnerability, or exhaust cluster HBM before serving its tenth concurrent request.
Turning a pretrained checkpoint into a reliable, high-throughput reasoning engine requires engineering an end-to-end stack that spans discrete subword compression, 5D distributed `FP8` pretraining, verifiable-reward alignment, non-parametric hybrid retrieval, and Roofline-bounded GPU serving.
Across every stage of that lifecycle, systems engineers operate against rigid physical ceilings in off-chip memory bandwidth, collective interconnect latency, and numerical precision.

Chapters 12 and 13 establish the internal architecture and distributed pretraining factory of modern base models.
Chapter 12 dissects the contemporary decoder block from scaled dot-product Jacobian conditioning through **Grouped-Query Attention (`GQA`)**, **Multi-Head Latent Attention (`MLA`)**, interleaved **Hybrid Linear-Attention and State-Space (`Gated DeltaNet`, `Mamba-2`)** stacks, **Rotary Position Embeddings (`RoPE`, `YaRN`)**, `SwiGLU`, and auxiliary-loss-free **Sparse Mixture-of-Experts (`MoE`)** routing—demonstrating why off-chip KV-cache bandwidth rather than raw FLOPs now dictates decoder topology.
Chapter 13 scales outward to pretraining systems: lossless byte-level BPE tokenization, vocabulary-agnostic bits-per-byte evaluation, **Multi-Token Prediction (`MTP`)**, `MinHash` + `LSH` web curation, reconciled **Chinchilla** versus inference-optimal over-training laws, IO-aware **`FlashAttention-2/3`** online-softmax kernels, native **`FP8` / `MXFP8`** Tensor Core arithmetic, and **5D cluster parallelism** (`DP`, `PP`, `CP`, `EP`, `TP`).

Chapters 14 through 16 transform that foundation model into an aligned, grounded, and latency-predictable production service.
Chapter 14 develops post-training alignment: assistant-turn loss masking, `FP32`-master **`LoRA` / `QLoRA` / `DoRA`** adapters, closed-form **Direct Preference Optimization (`DPO`)**, critic-free **Verifiable-Reward RL (`GRPO`, `Dr. GRPO`, `DAPO`, `GSPO`)**, multi-turn tool-integrated POMDP training, and test-time compute scaling (`PRM` tree search and thinking budgets).
Chapter 15 couples parametric weights to live external evidence via Matryoshka embeddings, `HNSW` and `IVF-PQ` vector indexes, **`BM25` + Dense Reciprocal Rank Fusion (`RRF`)**, end-to-end visual patch retrieval (**`ColPali`**), `GraphRAG`, and ACL-safe iterative search.
Finally, Chapter 16 grounds deployment in hardware Roofline bounds, deriving compute-bound prefill (`TTFT`) versus HBM-bandwidth-bound decode (`TPOT`), **`PagedAttention`**, **`RadixAttention`**, **Disaggregated Prefill-Decode (`P/D`)** serving pools, **`EAGLE-3` / `MTP`** speculative decoding, and **`FP8` / `AWQ` / `NVFP4`** quantization—forging the inference substrate for autonomous multi-agent systems in Part V.

```mermaid
flowchart LR
    A["1. Data & Tokenization (Ch 13)"] -->|"MinHash + 128k-262k BBPE"| B["2. 5D FP8 Pretraining (Ch 12-13)"]
    B -->|"MLA/GQA + FlashAttn-3 + MTP"| C["3. PEFT & RLVR Alignment (Ch 14)"]
    C -->|"LoRA/QLoRA + DPO + GRPO/DAPO"| D["4. Hybrid & Visual RAG (Ch 15)"]
    D -->|"BM25+Dense RRF + ColPali"| E["5. Roofline Serving (Ch 16)"]
```

## First-Principles Capacity and Throughput Envelope

Four physical equations govern architectural sizing across Chapters 12–16 over active non-embedding parameters $N$, total parameters $\Psi$, training tokens $D$, depth $N_{\mathrm{layers}}$, batch size $B$, and sequence length $L$:

1. **Training vs. Decode Arithmetic Envelope:** Dense forward-plus-backward training consumes $C_{\mathrm{train}} \approx 6 N D$ FLOPs ($2 N D$ forward + $4 N D$ reverse-mode VJP), whereas autoregressive token generation executes $2N$ active linear-weight FLOPs per emitted token (plus $4 N_{\mathrm{layers}} n_h d_h L$ causal attention FLOPs, which rival $2N$ past $L \gtrsim 64\text{k}$).
2. **Mixed-Precision Optimizer Footprint:** Unsharded `BF16` weights ($2\Psi$), `BF16` gradients ($2\Psi$), `FP32` master weights ($4\Psi$), and `FP32` AdamW first and second moments ($8\Psi$) require **$16\Psi$ bytes** before activations—mandating `ZeRO-3` / `FSDP` sharding in pretraining and 4-bit `QLoRA` in post-training.
3. **Autoregressive `BF16` KV-Cache Footprint:** Caching $2$ bytes per key and value element across $N_{\mathrm{layers}}$ layers consumes:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 4 \cdot B \cdot L \cdot N_{\mathrm{layers}} \cdot n_{kv} \cdot d_h
$$

4. **Prefill vs. Decode Roofline Asymmetry:** Prompt prefill operates above the hardware ridge point $\mathcal{I}_{\mathrm{ridge}} = P_{\mathrm{peak}} / \mathrm{BW}_{\mathrm{HBM}}$ (compute-bound), whereas low-batch token decoding streams active weights and $\mathrm{Bytes}_{\mathrm{KV}}$ from HBM on every step (memory-bandwidth bound).

## End-to-End LLM Engineering Stack Across Chapters 12–16

| Chapter & Lifecycle Stage | Optimization Objective | Dominant Hardware Bottleneck | Core Capability Unlocked |
| :--- | :--- | :--- | :--- |
| **Ch 12: Decoder & KV Architecture** | Maximize quality per active FLOP & cached KV byte | Off-chip HBM KV capacity & `All-to-All` `MoE` skew | $128\text{k}\text{--}1\text{M}$ context representation & sparse parameter scaling |
| **Ch 13: Pretraining & 5D Systems** | Minimize next-token & `MTP` bits-per-byte | $10^{23}\text{--}10^{25}$ `FP8` FLOPs; `SRAM` vs. `HBM` & fabric latency | Broad world knowledge, code synthesis, & in-context learning |
| **Ch 14: Post-Training & RLVR** | KL-regularized preference (`DPO`) & group verifier reward | Asynchronous sandboxed rollout KV generation & policy VRAM | Instruction fidelity, tool use, & `<think>` self-repair |
| **Ch 15: Hybrid & Agentic RAG** | Grounded synthesis over lexical, dense, visual & graph indexes | `HNSW`/`DiskANN` RAM/NVMe & cross-encoder rerank latency | Real-time factual freshness, provenance citations, & ACL isolation |
| **Ch 16: Inference Physics & Quant** | Minimize `TTFT` & `TPOT` under near-lossless precision | Prefill Tensor Core TFLOP/s vs. decode HBM bandwidth | `P/D` SLO isolation, prefix reuse, & $2\times\text{--}4\times$ lower serving cost |

## How Part IV Connects Upstream and Downstream

Every module derived across Chapters 12–16 builds directly upon the reverse-mode automatic differentiation, adaptive preconditioners (`AdamW`, `Muon`, $\mu\text{P}$), `RMSNorm` conditioning, and low-precision floating-point invariants established in Part III (Chapters 8–9).
In turn, the multi-turn tool-integrated RL policies (Chapter 14), hybrid/visual retrieval pipelines (Chapter 15), and `RadixAttention` prefix-cached disaggregated serving engines (Chapter 16) form the runtime foundation for constrained decoding, `MCP`/`A2A` multi-agent orchestration, and fail-closed agentic evaluation in Part V (Chapters 17–19).
