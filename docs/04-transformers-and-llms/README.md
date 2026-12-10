# Part IV: Transformers & Large Language Models

Deep learning's early architectural era ([Part III](../03-deep-learning/README.md)) partitioned modalities across specialized geometric priors: translation-equivariant convolutions for vision grids, sequential gated recurrences for 1D streams, and task-specific output heads.
The **Transformer** unified modern AI by replacing recurrence and fixed locality with **content-based self-attention** over tokenized sequences.
Because self-attention resolves arbitrary long-range dependencies in $O(1)$ sequential graph operations while mapping directly onto dense Tensor Core matrix multiplications, model capacity scales predictably across five orders of magnitude in compute.

Scaling autoregressive next-token prediction over trillions of curated web, code, and scientific tokens uncovered smooth **neural scaling laws** and emergent in-context reasoning.
Yet a raw pretrained language model is purely a conditional distribution over text continuations.
Engineering a reliable, grounded production LLM system requires mastering an end-to-end lifecycle spanning **lossless subword tokenization**, **IO-aware 4D distributed pretraining**, **RoPE long-context extension**, **non-parametric hybrid retrieval (RAG)**, **parameter-efficient instruction tuning (`LoRA` / `QLoRA`)**, **preference and verifiable reinforcement learning (`RLHF`, `DPO`, `GRPO`)**, and **test-time compute scaling**.

---

## End-to-End Modern LLM Lifecycle

```mermaid
flowchart LR
    A["1. Data Curation & Tokenization"] -->|"MinHash Dedup + 128k BBPE"| B["2. Distributed Pretraining"]
    B -->|"4D Parallel + FlashAttention"| C["3. Context Extension"]
    C -->|"NTK / YaRN RoPE -> 128k+"| D["4. Supervised Fine-Tuning"]
    D -->|"Chat Masking + LoRA / QLoRA"| E["5. RLHF / DPO / Verifiable RL"]
    E -->|"PPO / DPO / GRPO + Verifiers"| F["6. RAG & Test-Time Compute"]
```

---

## Lifecycle Stages & Systems Trade-offs

| Lifecycle Stage | Optimization Objective | Hardware & Memory Bottleneck | Data Regime | Core Capability Unlocked |
| :--- | :--- | :--- | :--- | :--- |
| **Pretraining** | Minimize next-token cross-entropy (bits-per-byte) | $10^{23}\text{--}10^{25}$ FLOPs; 4D Parallelism + `BF16`/`FP8` Tensor Cores | $2\text{T}\text{--}15\text{T}+$ filtered web, code, STEM & synthetic tokens | World knowledge, syntax, code representations, in-context few-shot learning |
| **Context Extension** | Adapt `RoPE` frequency spectrum (`NTK` / `YaRN`) | Ring / Context Parallelism across $O(L)$ sequence shards | $10\text{B}\text{--}100\text{B}$ repository, book & multi-doc mixtures | Coherent synthesis across $128\text{k}\text{--}1\text{M}$ token windows |
| **SFT & PEFT** | Masked cross-entropy on assistant completions | Activation HBM; reduced $4\times$ via `QLoRA` (`NF4` + paged opt) | $10\text{k}\text{--}1\text{M}$ curated instruction, tool & schema traces | Instruction following, structured JSON/tool output, persona alignment |
| **Alignment & RLVR** | KL-constrained reward (`PPO`/`DPO`) or group verifier advantage (`GRPO`) | Online rollout KV generation + multi-policy memory | $50\text{k}\text{--}500\text{k}$ preference pairs or unit-tested math/code tasks | Safety boundaries, calibration, emergent `<think>` backtracking & self-repair |
| **Hybrid RAG & Test-Time Search** | Grounded synthesis over reranked evidence & verified reasoning trees | KV-cache HBM bandwidth, `HNSW` RAM, and rollout budget $N$ | Live ACL-filtered enterprise corpora + PRM/verifier scoring | Real-time freshness, provenance citations, high `Pass@1` on complex reasoning |

---

## First-Principles Capacity & Throughput Envelope Equations

Every architectural optimization in Part IV targets one of four fundamental hardware bottlenecks governing LLM training and serving over non-embedding parameter count $N$, total parameters $\Psi$, training tokens $D$, layer count $L_{\mathrm{layers}}$, and sequence length $S$:

1. **Pretraining Compute Envelope**: Dense forward-plus-backward training requires $C_{\mathrm{train}} \approx 6 N D$ FLOPs ($2 N D$ forward + $4 N D$ reverse-mode VJP), whereas autoregressive decoding costs $2 N$ FLOPs per generated token.
2. **Mixed-Precision Static Optimizer Footprint**: Unsharded `BF16` weights ($2\Psi$) + `BF16` gradients ($2\Psi$) + `FP32` master weights ($4\Psi$) + `FP32` AdamW first/second moments ($8\Psi$) consume **$16\Psi$ bytes** before activations—motivating `ZeRO-3`/`FSDP` sharding in pretraining and 4-bit `QLoRA` in post-training.
3. **Autoregressive KV-Cache Footprint**: At `BF16` ($2$ bytes/element), batch size $B$, and context length $S$, KV cache memory equals:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 4 \cdot B \cdot S \cdot L_{\mathrm{layers}} \cdot n_{kv} \cdot d_h
$$

explaining why **GQA** ($n_{kv} \ll n_h$) and **MLA** (low-rank latent $d_c + d_R$) are mandatory for long-context concurrency.
4. **Prefill vs. Decode Arithmetic Intensity**: Prompt prefill processes $S$ tokens in parallel (compute-bound on Tensor Core TFLOP/s), whereas token-by-token decoding streams weights and $\mathrm{Bytes}_{\mathrm{KV}}$ from HBM for every single step (memory-bandwidth bound on HBM TB/s)—directly shaping how agentic orchestration loops ([Part V](../05-agentic-ai-systems/README.md)) budget prefix caching and parallel test-time rollouts.

---

## Chapter Roadmap

Part IV systematically develops every layer of modern foundation model architecture, pretraining infrastructure, retrieval grounding, and post-training alignment:

### [Chapter 4.1 — Attention Mechanisms & Modern Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md)
* Scaled Dot-Product Attention, the exact $\mathrm{Var}(\mathbf{q}^\top \mathbf{k}) = d_k$ variance proof against softmax Jacobian collapse, and causal autoregressive masking.
* KV-cache HBM bandwidth bottlenecks and attention evolution: **MHA**, **MQA**, **GQA** (Grouped-Query Attention), and **MLA** (Multi-Head Latent Attention low-rank KV compression)—with an exact parameter and KV-cache footprint comparison table.
* Positional encodings: Sinusoidal, `ALiBi`, and **RoPE** (2D complex plane rotations, relative-distance invariance, and long-context extension via **NTK-aware scaling** and **YaRN**).
* Modern Decoder-Only Block internals: Pre-`RMSNorm`, **SwiGLU** ($\frac{8}{3}d_{\mathrm{model}}$ sizing), tied vs. untied embeddings, and **Sparse Mixture-of-Experts (MoE)** top-$k$ routing, shared experts, capacity factors, and auxiliary-loss-free load balancing.

### [Chapter 4.2 — Tokenization, Pretraining & Neural Scaling Laws](./02-tokenization-pretraining-and-scaling-laws.md)
* Subword tokenization internals: Byte-level **BPE**, **Unigram LM**, vocabulary sizing ($32\text{k}$ vs. $128\text{k}\text{--}256\text{k}$), fertility, multilingual tokenization tax, digit splitting, and glitch tokens.
* Autoregressive objectives: cross-entropy, perplexity ($\exp(\mathcal{L})$), vocabulary-agnostic **bits-per-byte (BPB)**, and intra-sequence document packing with block-diagonal causal masks.
* Web-scale pretraining data pipelines: boilerplate extraction, **MinHash + LSH** fuzzy deduplication, quality classifiers, and synthetic cooldown annealing.
* **Neural Scaling Laws**: Hoffmann power-law decomposition, **Chinchilla compute-optimal** scaling ($C \approx 6ND$) versus **inference-optimal over-training** ($7\text{B}\text{--}8\text{B}$ models on $15\text{T}+$ tokens), **FlashAttention** SRAM tiling with online softmax, and **4D Distributed Parallelism** (`ZeRO`/`FSDP`, Tensor, Pipeline, and Ring/Context Parallelism).

### [Chapter 4.3 — RAG, Dense Embeddings & Hybrid Retrieval Systems](./03-rag-embeddings-and-hybrid-retrieval.md)
* Parametric versus non-parametric memory: architectural decision table contrasting **RAG**, **Long Context**, and **Fine-Tuning**.
* Dense representation & interaction models: contrastive **Bi-Encoders** (hard negatives, **Matryoshka Representation Learning**), **Cross-Encoders**, and **ColBERT** late-interaction `MaxSim`.
* ANN indexing internals (**Flat**, **HNSW**, **IVF-PQ**, **DiskANN**) and the production **Hybrid Retrieval Pipeline**: lexical **BM25** + dense retrieval fused via **Reciprocal Rank Fusion (RRF, $k=60$)**, cross-encoder reranking, contextual retrieval headers, `HyDE`, quantitative RAG metrics (`Recall@k`, `MRR`, `NDCG@k`, faithfulness), and ACL leakage defenses.

### [Chapter 4.4 — Post-Training: PEFT, RLHF, DPO, GRPO & Test-Time Compute](./04-post-training-peft-rlhf-dpo-and-test-time-compute.md)
* Supervised Fine-Tuning (SFT), chat-template assistant-turn loss masking, catastrophic forgetting, and PEFT adapters (**LoRA**, **QLoRA** `NF4` + double quantization + paged optimizers, and **DoRA**).
* Alignment & RL for LLMs: **Bradley-Terry** reward models, **RLHF with PPO** (4-model memory tax & reward hacking), exact closed-form **Direct Preference Optimization (DPO)** derivation, and **GRPO / RLVR** critic-free group-normalized policy optimization on verifiable math/code tasks.
* **Test-Time Compute Scaling**: Chain-of-Thought, Self-Consistency, Best-of-$N$, Outcome vs. Process Reward Models (**ORM** vs. **PRM**), MCTS / beam step search, and thinking-token budget forcing.

---

## Companion Hands-On Notebooks

Run and modify the interactive PyTorch notebooks paired with Part IV (**Notebooks `24`–`30` and `39`–`41`**) in the companion repository:

* **Companion Notebook Suite**: [Notebooks `24`–`30` & `39`–`41` on GitHub](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks)
  * **Notebooks `24`–`26`**: Scaled dot-product & `GQA` attention, `RoPE` rotations, modern Pre-`RMSNorm` + `SwiGLU` decoder blocks, and Byte-level BPE tokenizer training.
  * **Notebooks `27`–`28`**: Packed autoregressive pretraining, `FlashAttention` online-softmax benchmarking, and empirical Chinchilla scaling-law estimation.
  * **Notebooks `29`–`30`**: Contrastive bi-encoder embeddings, `HNSW` ANN search, hybrid `BM25` + dense `RRF` retrieval, Cross-Encoder reranking, and `NDCG@k` evaluation.
  * **Notebooks `39`–`41`**: `LoRA`/`QLoRA` fine-tuning, `DPO` preference alignment, `GRPO` verifiable reinforcement learning, and Best-of-$N$ / PRM test-time compute scaling.

---

**Navigation**: Previous: [Part III — Deep Learning](../03-deep-learning/README.md) | Book Index: [Field Guide Home](../index.md) | Next Chapter: [4.1 Attention & Transformer Architectures](./01-attention-mechanisms-and-transformer-architectures.md) | Next Part: [Part V — Agentic AI Systems](../05-agentic-ai-systems/README.md)
