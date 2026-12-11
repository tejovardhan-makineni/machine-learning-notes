# Part IV: Transformers & Large Language Models

Deep learning's early architectural era ([Part III](../03-deep-learning/README.md)) partitioned modalities across specialized geometric priors: translation-equivariant convolutions for vision grids, sequential gated recurrences for 1D streams, and task-specific output heads.
The **Transformer** unified modern AI by replacing recurrence and fixed locality with **content-based self-attention** over tokenized sequences.
Because self-attention resolves arbitrary long-range dependencies in $O(1)$ sequential graph operations while mapping directly onto dense Tensor Core matrix multiplications, model capacity scales predictably across five orders of magnitude in compute.

Scaling autoregressive next-token prediction over trillions of curated web, code, and scientific tokens uncovered smooth **neural scaling laws** and emergent in-context reasoning.
Yet a raw pretrained language model is purely a conditional distribution over text continuations.
Engineering a reliable, high-throughput production LLM system requires mastering an end-to-end stack spanning **lossless subword tokenization**, **IO-aware 5D distributed `FP8` pretraining**, **RoPE long-context extension & hybrid linear/global attention**, **parameter-efficient instruction tuning (`LoRA` / `QLoRA`)**, **preference and verifiable reinforcement learning (`RLHF`, `DPO`, `GRPO`/`RLVR`) with test-time compute scaling**, **non-parametric hybrid and agentic retrieval (`RAG`)**, and **hardware-roofline inference optimization (`PagedAttention`, disaggregated `P/D`, speculative decoding & `FP8`/`NVFP4` quantization)**.

---

## End-to-End Modern LLM Lifecycle

```mermaid
flowchart LR
    A["1. Data Curation & Tokenization"] -->|"MinHash Dedup + 128k-262k BBPE"| B["2. 5D Distributed Pretraining"]
    B -->|"FP8 + FlashAttention-3 + MTP"| C["3. Long-Context Extension"]
    C -->|"NTK / YaRN RoPE -> 128k-1M"| D["4. SFT & PEFT Adapters"]
    D -->|"Assistant Masking + LoRA / QLoRA"| E["5. Alignment, RLVR & Test-Time Search"]
    E -->|"DPO / GRPO / DAPO + Verifiers"| F["6. Hybrid & Agentic RAG"]
    F -->|"BM25 + Dense RRF + ColPali"| G["7. Roofline Serving & Quantization"]
```

---

## Lifecycle Stages & Systems Trade-offs

| Lifecycle Stage | Optimization Objective | Hardware & Memory Bottleneck | Data Regime | Core Capability Unlocked |
| :--- | :--- | :--- | :--- | :--- |
| **Pretraining** | Minimize next-token & `MTP` cross-entropy (bits-per-byte) | $10^{23}\text{--}10^{25}$ FLOPs; 5D Parallelism (`DP`/`TP`/`PP`/`CP`/`EP`) + `BF16`/`FP8` Tensor Cores | $2\text{T}\text{--}15\text{T}+$ filtered web, code, STEM & synthetic tokens | World knowledge, syntax, code representations, in-context few-shot learning |
| **Context Extension** | Adapt `RoPE` spectrum ($\theta_{\mathrm{base}}$ `NTK` / `YaRN`) & hybrid stacks | Context Parallelism across $O(L)$ sequence shards | $10\text{B}\text{--}100\text{B}$ repository, book & multi-doc mixtures | Coherent synthesis & needle recall across $128\text{k}\text{--}1\text{M}+$ token windows |
| **SFT & PEFT** | Masked cross-entropy $\mathcal{L}_{\mathrm{SFT}}$ on assistant completions | Activation HBM; static weight VRAM cut $4\times$ via `QLoRA` (`NF4` + paged opt) | $10\text{k}\text{--}1\text{M}$ curated instruction, tool & schema traces | Instruction following, structured JSON/tool output, persona alignment |
| **Alignment, RLVR & Test-Time Compute** | KL-regularized preference (`PPO`/`DPO`) or group verifier advantage (`GRPO`/`DAPO`) | Asynchronous sandboxed rollout KV generation + multi-policy memory | $50\text{k}\text{--}500\text{k}$ preference pairs or unit-tested math/code/tool tasks | Safety boundaries, calibration, emergent `<think>` backtracking & self-repair |
| **Hybrid & Agentic RAG** | Grounded synthesis over reranked lexical, dense, visual & graph evidence | `HNSW`/`DiskANN` RAM/NVMe, Cross-Encoder FLOPs, and multi-hop search latency | Live ACL-filtered enterprise text, PDF patch & entity-graph corpora | Real-time freshness, span-level provenance citations, multi-tenant ACL isolation |
| **Inference & Quantization** | Minimize `TTFT` & `TPOT` subject to exact or near-lossless model fidelity | Prefill Tensor-Core TFLOP/s vs. decode HBM bandwidth & paged KV capacity | Production prompt streams + domain-matched PTQ/QAT calibration traces | Disaggregated `P/D` SLO isolation, prefix reuse, $2\text{--}4\times$ lower serving cost |

---

## First-Principles Capacity & Throughput Envelope Equations

Every architectural optimization in Part IV targets one of four fundamental hardware bottlenecks governing LLM training and serving over non-embedding parameter count $N$, total parameters $\Psi$, training tokens $D$, Transformer depth $N_{\mathrm{layers}}$, and sequence length $L$:

1. **Pretraining Compute Envelope**: Dense forward-plus-backward training requires $C_{\mathrm{train}} \approx 6 N D$ FLOPs ($2 N D$ forward + $4 N D$ reverse-mode VJP), whereas autoregressive decoding costs $2 N$ active FLOPs per generated token.
2. **Mixed-Precision Static Optimizer Footprint**: Unsharded `BF16` weights ($2\Psi$) + `BF16` gradients ($2\Psi$) + `FP32` master weights ($4\Psi$) + `FP32` AdamW first/second moments ($8\Psi$) consume **$16\Psi$ bytes** before activations—motivating `ZeRO-3`/`FSDP` sharding in pretraining and 4-bit `QLoRA` in post-training.
3. **Autoregressive KV-Cache Footprint**: At `BF16` ($2$ bytes/element), batch size $B$, sequence length $L$, and depth $N_{\mathrm{layers}}$, KV cache memory equals:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 4 \cdot B \cdot L \cdot N_{\mathrm{layers}} \cdot n_{kv} \cdot d_h
$$

explaining why **GQA** ($n_{kv} \ll n_h$), **MLA** (low-rank latent $d_c + d_R$), and **hybrid linear-attention / SSM stacks** (retaining full KV caches on only $1/4$ to $1/8$ of $N_{\mathrm{layers}}$) are mandatory for long-context concurrency.
4. **Prefill vs. Decode Roofline Asymmetry**: Prompt prefill processes $L$ tokens in parallel (compute-bound above the hardware ridge point $\mathcal{I}_{\mathrm{ridge}} = P_{\mathrm{peak}} / \mathrm{BW}_{\mathrm{HBM}}$), whereas low-batch token-by-token decoding streams active weights and $\mathrm{Bytes}_{\mathrm{KV}}$ from HBM for every step (memory-bandwidth bound)—directly governing how serving engines ([Chapter 4.5](./05-inference-optimization-kv-cache-and-quantization.md)) and multi-turn agentic orchestration loops ([Part V](../05-agentic-ai-systems/README.md)) budget prefix caching, disaggregated `P/D` pools, and parallel test-time rollouts.

---

## Chapter Roadmap

Part IV systematically develops the complete five-chapter single-model and retrieval-grounded LLM engineering stack prior to autonomous multi-agent systems:

### [Chapter 4.1 — Attention Mechanisms & Modern Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md)
* Scaled Dot-Product Attention, the exact $\mathrm{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$ variance proof against softmax Jacobian collapse, and causal autoregressive masking.
* KV-cache HBM bandwidth bottlenecks and attention evolution: **MHA**, **MQA**, **GQA**, and **MLA** (uncompressed prefill vs. decode-only matrix-absorbed MQA in `FlashMLA`, decoupled RoPE projections, and exact parameter/KV footprint formulas).
* Positional encodings: Sinusoidal, `ALiBi`, and **RoPE** (2D complex plane rotations with rotary base $\theta_{\mathrm{base}}$, relative-distance invariance, and long-context extension via **NTK-aware scaling** and **YaRN**).
* Modern Decoder-Only Block & **2025–2026 Hybrid Stacks**: Pre-`RMSNorm`, `QK-Norm`, **SwiGLU** ($\frac{8}{3}d_{\mathrm{model}}$), **Sparse MoE** (top-$k$ normalized load balancing & auxiliary-loss-free bias routing), and interleaved **Linear-Attention / SSM + Global Attention hybrids** (`Gated DeltaNet`, `Mamba-2`, local-global sliding window, and `iRoPE`/`NoPE`).

### [Chapter 4.2 — Tokenization, Pretraining & Neural Scaling Laws](./02-tokenization-pretraining-and-scaling-laws.md)
* Subword tokenization internals: Byte-level **BPE**, **Unigram LM**, vocabulary sizing ($32\text{k}$ vs. $128\text{k}\text{--}262\text{k}$, tied `Gemma-2/3` vs. untied LM heads), fertility, multilingual tokenization tax, digit splitting, and glitch tokens.
* Autoregressive objectives: next-token cross-entropy ($\ln$), perplexity ($\exp(\mathcal{L}_{\mathrm{CE}})$), vocabulary-agnostic **bits-per-byte (BPB)**, **Multi-Token Prediction (`MTP`)**, and block-diagonal packed `cu_seqlens` masking.
* Web-scale pretraining pipelines: boilerplate extraction, **MinHash + LSH** fuzzy deduplication, quality classifiers, and **WSD (Warmup-Stable-Decay)** synthetic cooldown annealing.
* **Scaling Laws & 5D Pretraining Systems**: Reconciling Hoffmann vs. Besiroglu **Chinchilla compute-optimal** scaling ($D_{\mathrm{opt}} \approx 20 N_{\mathrm{opt}}$) against **inference-optimal over-training**, **`FlashAttention-2/3`** (`TMA`/`WGMMA` warp specialization) & **`FlashDecoding`**, **native `FP8`/`MXFP8` pretraining**, and the **5D Distributed Parallelism** device mesh (`DP`, `PP`, `CP`, `EP`, `TP`).

### [Chapter 4.3 — Post-Training: PEFT, RLHF, DPO, GRPO & Test-Time Compute](./03-post-training-peft-rlhf-dpo-and-test-time-compute.md)
* Supervised Fine-Tuning (SFT), assistant-turn target loss masking, catastrophic forgetting mitigation, and PEFT adapters (**LoRA** exact row-stacked adjoint math & `FP32` master adapters, **QLoRA** `NF4` + double quantization + paged optimizers, and **DoRA**).
* Preference & Verifiable RL: **Bradley-Terry** reward models, **RLHF with PPO**, exact closed-form **Direct Preference Optimization (DPO)** derivation, **GRPO / RLVR** critic-free group policy optimization, and post-GRPO stabilization (**`Dr. GRPO`**, **`DAPO`** asymmetric `Clip-Higher` & token normalization, and **`GSPO`** sequence-level MoE ratios).
* **Test-Time Compute & Multi-Turn Agentic RL**: Best-of-$N$, **ORM** vs. **PRM** tree search, thinking-token budget forcing, and **multi-turn tool-integrated POMDP RL** with observation-masked trajectories (`veRL`/`SLIME`) bridging directly into [Part V](../05-agentic-ai-systems/README.md).

### [Chapter 4.4 — RAG, Dense Embeddings & Hybrid Retrieval Systems](./04-rag-embeddings-and-hybrid-retrieval.md)
* Parametric vs. non-parametric memory: architectural decision matrix contrasting **Hybrid RAG**, **Long-Context Stuffing**, and **Fine-Tuning (`SFT` / `LoRA`)**.
* Dense & late-interaction representations: contrastive **Bi-Encoders** (hard negatives, **Matryoshka Representation Learning**), **Cross-Encoders**, and **ColBERT** `MaxSim`.
* ANN indexing (**Flat**, **HNSW**, **IVF-PQ**, **DiskANN**), **Hybrid `BM25` + Dense `RRF` ($k=60$)**, Contextual Retrieval, and **Beyond Flat Vector RAG**: learned sparse **`SPLADE`**, end-to-end visual page-patch **`ColPali`**, entity-community **`GraphRAG`**, iterative agentic search, quantitative evaluation (`Recall@k`, `MRR`, `NDCG@k`, faithfulness), and ACL leakage defenses.

### [Chapter 4.5 — Inference Optimization, KV-Cache Systems & Quantization](./05-inference-optimization-kv-cache-and-quantization.md)
* Hardware **Roofline analysis** of compute-bound prefill (`TTFT`) vs. HBM-bandwidth-bound decode (`TPOT`), and exact **KV-cache sizing** across `MHA`, `GQA`, and `MLA`.
* Serving systems breakthroughs: **PagedAttention**, continuous batching, chunked prefill, **Disaggregated Prefill-Decode (`P/D`)** with RDMA KV transfer and wide-`EP` decode pools, **RadixAttention** prefix caching, and lossless **Speculative Decoding** (standalone drafters vs. **`EAGLE-3`** & **`MTP`** heads).
* Low-precision quantization & runtimes: emergent activation outliers, **`FP8` (`W8A8KV8`)**, **SmoothQuant**, **GPTQ**, **AWQ**, Blackwell microscaling **`MXFP4` / `NVFP4` (`W4A4`)**, **`GGUF`**, and production trade-offs across `vLLM`, `SGLang`, `TensorRT-LLM`, and `llama.cpp`.

---

## Companion Hands-On Notebooks

Run and modify the interactive PyTorch notebooks paired with Part IV (**Notebooks `24`–`30`, `39`–`41`, `45`, and `50`**) in the companion repository:

* **Companion Notebook Suite**: [Notebooks `24`–`30`, `39`–`41`, `45` & `50` on GitHub](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks)
  * **Notebooks `24`–`26`**: Scaled dot-product & `GQA` attention, `RoPE` rotations, modern Pre-`RMSNorm` + `SwiGLU` decoder blocks, and Byte-level BPE tokenizer training.
  * **Notebooks `27`–`28`**: Packed autoregressive pretraining, `FlashAttention` online-softmax benchmarking, and empirical Chinchilla scaling-law estimation.
  * **Notebooks `39`–`41`**: `LoRA`/`QLoRA` fine-tuning, `DPO` preference alignment, `GRPO` verifiable reinforcement learning, and Best-of-$N$ / PRM test-time compute scaling.
  * **Notebooks `29`–`30`**: Contrastive bi-encoder embeddings, `HNSW` ANN search, hybrid `BM25` + dense `RRF` retrieval, Cross-Encoder reranking, and `NDCG@k` evaluation.
  * **Notebooks `45` & `50`**: GPU Roofline & paged KV-cache capacity planning, continuous batching, speculative decoding (`EAGLE`/`MTP`), and `FP8`/`INT4` (`AWQ`/`GPTQ`) LLM quantization & serving benchmarks.

---

**Navigation**: Previous: [Part III — Deep Learning](../03-deep-learning/README.md) | Book Index: [Field Guide Home](../index.md) | Next Chapter: [Chapter 4.1: Attention & Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md) | Next Part: [Part V: Agentic AI & Autonomous Systems](../05-agentic-ai-systems/README.md)
