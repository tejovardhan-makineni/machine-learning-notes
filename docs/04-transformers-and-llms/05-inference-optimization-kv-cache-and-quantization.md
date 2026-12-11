# Chapter 4.5: Inference Optimization, KV-Cache Systems & Quantization

Serving autoregressive Transformers efficiently requires analyzing the LLM as a physical memory-hierarchy workload executing across GPU High-Bandwidth Memory (HBM), on-chip SRAM, RDMA fabrics, and Tensor Cores.
Almost every modern serving innovation derives directly from two hardware realities:
the **Roofline Arithmetic-Intensity Asymmetry** between prefill and decode, and **KV-Cache Memory Scaling** across context length $L$ and depth $N_{\mathrm{layers}}$.

---

## 1. The Hardware Roofline Model for LLMs

For any GPU kernel performing $F$ floating-point operations while moving $D$ bytes between off-chip HBM and on-chip SRAM,
**Arithmetic Intensity** is defined as $\mathcal{I} = F / D$ ($\mathrm{FLOPs}/\mathrm{Byte}$).
Given peak Tensor-Core compute throughput $P_{\mathrm{peak}}$ ($\mathrm{FLOP/s}$) and peak HBM bandwidth $\mathrm{BW}_{\mathrm{HBM}}$ ($\mathrm{Bytes/s}$), attainable throughput obeys:

$$
P_{\mathrm{attainable}}(\mathcal{I}) = \min\!\left(P_{\mathrm{peak}},\; \mathcal{I} \times \mathrm{BW}_{\mathrm{HBM}}\right), \qquad \mathcal{I}_{\mathrm{ridge}} = \frac{P_{\mathrm{peak}}}{\mathrm{BW}_{\mathrm{HBM}}}
$$

On an **NVIDIA H100 SXM** in `BF16` ($P_{\mathrm{peak}} = 989\text{ TFLOP/s}$, $\mathrm{BW}_{\mathrm{HBM}} = 3.35\text{ TB/s}$),
the hardware ridge point is $\mathcal{I}_{\mathrm{ridge}} \approx \mathbf{295\text{ FLOPs/Byte}}$
($\approx 156\text{ FLOPs/Byte}$ on A100 80GB; $\approx \mathbf{590\text{ FLOPs/Byte}}$ on H100 `FP8` at $1978\text{ TFLOP/s}$).
Consider a `BF16` linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}$ multiplying $M$ active tokens ($\mathbf{X} \in \mathbb{R}^{M \times d}$, $2Md$ bytes read) by weight matrix $\mathbf{W} \in \mathbb{R}^{d \times d}$ ($2d^2$ bytes read) and writing $\mathbf{Y}$ ($2Md$ bytes written):

$$
\mathcal{I}(M) = \frac{2 M d^2\text{ FLOPs}}{(2 d^2 + 4 M d)\text{ Bytes}} = \frac{M d}{d + 2 M}\text{ FLOPs/Byte} \;\xrightarrow{M \ll d}\; M\text{ FLOPs/Byte}
$$

* **Prefill Phase is Compute-Bound ($M = B \cdot L_{\mathrm{prompt}} \implies \mathcal{I}(M) \gg \mathcal{I}_{\mathrm{ridge}}$)**:
  Ingesting a $4096$-token prompt at hidden dimension $d = 4096$ ($M = d = 4096$) loads weight matrix $\mathbf{W}$ from HBM *once* and amortizes it across $4096$ parallel token rows. Evaluating the exact Roofline equation above (since $M = d$ is outside the $M \ll d$ small-batch regime) yields $\frac{2 \cdot 4096^3}{6 \cdot 4096^2} = \frac{4096}{3} \approx \mathbf{1365\text{ FLOPs/Byte}} \gg 295\text{ FLOPs/Byte}$.
  Consequently, **Time To First Token (`TTFT`)** sits squarely in the compute-bound Roofline plateau, governed by peak Tensor-Core `FLOP/s` and causal `FlashAttention-2/3` compute ([Chapter 4.2](./02-tokenization-pretraining-and-scaling-laws.md)).
* **Autoregressive Decode is Memory-Bandwidth-Bound ($M = B \ll d \implies \mathcal{I}(B) \approx B \ll \mathcal{I}_{\mathrm{ridge}}$)**:
  Generating one next token per request yields $M = B \ll d$, where the asymptotic $\mathcal{I}(B) \approx B\text{ FLOPs/Byte}$ (in `BF16`, or $\frac{2B}{w_{\mathrm{bytes}}}\text{ FLOPs/Byte}$ for $w_{\mathrm{bytes}}$-byte weights) holds tightly.
  At single-stream batch size $B = 1$ in `BF16`, $\mathcal{I}(1) \approx \mathbf{1\text{ FLOP/Byte}} \ll 295$:
  every emitted token must stream **100% of active model weights plus the historical KV cache** out of HBM while Tensor Cores sit $> 99\%$ idle!
  Low-batch **Time Per Output Token (`TPOT`)** scales directly with `(Active Weight Bytes + KV Bytes) / HBM Bandwidth`.

---

## 2. Exact KV-Cache Sizing Formula & Worked Examples

Caching historical Key and Value projections across all $N_{\mathrm{layers}}$ blocks avoids $O(L^2)$ attention recomputation on every decode step.
Across batch size $B$ and sequence length $L$, exact KV-cache memory consumption is:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 2 \cdot B \cdot L \cdot N_{\mathrm{layers}} \cdot n_{kv} \cdot d_h \cdot \mathrm{bytes\_per\_elem}
$$

where the leading factor $2$ accounts for both $\mathbf{K}$ and $\mathbf{V}$ tensors,
and $\mathrm{bytes\_per\_elem}$ equals $2$ for `BF16`/`FP16` (recovering $4 \cdot B \cdot L \cdot N_{\mathrm{layers}} \cdot n_{kv} \cdot d_h$) or $1$ for `FP8` KV quantization.
*(Note: under Tensor Parallelism across $N_{\mathrm{TP}} > n_{kv}$ GPUs, GQA KV heads must be replicated by $r_{\mathrm{KV}} = N_{\mathrm{TP}} / n_{kv}$, multiplying cluster-wide KV VRAM by $r_{\mathrm{KV}}$!)*

### Worked Numerical Examples: Llama-3-8B vs. 70B MHA vs. 70B GQA ($B = 1$, `BF16`)

| Architecture Variant | $N_{\mathrm{layers}}$ | $n_{kv}$ | $d_h$ | `BF16` KV / Token | $L = 32{,}768$ ($32\text{k}$) | $L = 131{,}072$ ($128\text{k}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B (GQA-8)** | $32$ | $8$ | $128$ | $128\text{ KiB}$ | **$4.0\text{ GiB}$** | **$16.0\text{ GiB}$** (matches 8B weights!) |
| **70B Hypothetical MHA-64** | $80$ | $64$ | $128$ | $2.50\text{ MiB}$ | **$80.0\text{ GiB}$** ($1\times$ H100 full!) | **$320.0\text{ GiB}$** ($4\times$ H100 exhausted!) |
| **Llama-3-70B (GQA-8)** | $80$ | $8$ | $128$ | $320\text{ KiB}$ | **$10.0\text{ GiB}$** ($8\times$ savings) | **$40.0\text{ GiB}$** ($20.0\text{ GiB}$ in `FP8` KV) |

* **Grouped-Query Attention (`GQA`)** ([Chapter 4.1](./01-attention-mechanisms-and-transformer-architectures.md)) shares each KV head across $G = n_h / n_{kv} = 8$ query heads, slashing both KV capacity and per-step HBM read bandwidth by $8\times$.
* **Multi-Head Latent Attention (`MLA`)** (`DeepSeek-V2/V3`) caches only the compressed joint latent plus shared rotary key $(d_c + d_R = 576\text{ elements/layer})$, while **hybrid linear-attention / SSM + global-attention stacks** (`Qwen3-Next`, `Nemotron-H`, `Gemma-3`) omit full KV caches on $75\%\text{--}87.5\%$ of $N_{\mathrm{layers}}$.

---

## 3. Systems Breakthroughs in Modern Serving Engines

```mermaid
flowchart LR
    In["KV-Aware Global Router"] -->|"Prompt Prefill"| Prefill["Prefill Pool (High-TP Compute Nodes + Radix Prefix Cache)"]
    Prefill -->|"Async Layer-Pipelined RDMA KV Transfer"| Decode["Decode Pool (Wide-EP + DP-Attention + PagedAttention)"]
    Decode --> Spec["EAGLE-3 / MTP Hidden-State Draft + Target Parallel Verify"]
    Spec -->|"Exact Rejection Sample"| Stream["Token Stream & Immediate EOS Block Release"]
```

1. **PagedAttention**:
   Pre-allocating contiguous `max_seq_len` KV slabs wastes $60\%\text{--}80\%$ of VRAM on internal and external fragmentation.
   Inspired by OS virtual memory paging, **PagedAttention** partitions HBM KV storage into fixed-size physical blocks (typically $16$ tokens/block) indexed via per-sequence logical-to-physical block tables.
   Fragmentation drops below $4\%$, enabling zero-copy Copy-on-Write parallel sampling and multiplying concurrent batch capacity $B$ by $2\times\text{--}4\times$.
2. **Continuous Iteration-Level Batching & Chunked Prefill**:
   Iteration-level scheduling frees physical KV pages on the exact step `<EOS>` is emitted and injects queued work on the very next forward pass.
   In co-located deployments, **chunked prefill** slices long incoming prompts into $512\text{--}2048$ token chunks piggybacked alongside memory-bound decode tokens in one mixed batch—bounding `TPOT` spikes while lifting batch arithmetic intensity toward $\mathcal{I}_{\mathrm{ridge}}$.
3. **Disaggregated Prefill-Decode (`P/D`, `DistServe`, `Mooncake`, `Dynamo`, `vLLM` / `SGLang` P/D)**:
   Even with chunked prefill, co-locating $64\text{k}+$ prefills with streaming decodes creates fundamental resource contention: prefill bursts stall `p99 TPOT` SLOs, and compute-optimal prefill parallelism conflicts with bandwidth-optimal decode parallelism.
   **Disaggregated `P/D`** splits serving across two independently scaled GPU pools coordinated by a cache-aware router:
   * **Prefill Pool (Compute-Optimized, High-`TP` / `CP`)**: Saturates Tensor Cores on dense prompt batches to meet strict `TTFT` SLOs without decode interference.
   * **Decode Pool (Bandwidth- & Batch-Optimized, Wide-`EP` + `DP-Attention`)**: Essential for large Sparse MoE models (`DeepSeek-V3`), where Data-Parallel Attention paired with wide Expert Parallelism ($EP = 32\text{--}144$) aggregates massive global decode batches so each routed expert crosses $\mathcal{I}_{\mathrm{ridge}}$ while satisfying interactive `TPOT` targets.
   * **Layer-Pipelined RDMA KV Streaming**: Asynchronous transport libraries (`Mooncake` Transfer Engine, NVIDIA `NIXL`) stream newly computed KV blocks layer-by-layer from Prefill HBM (or a distributed DRAM/NVMe KV pool) directly into Decode HBM over GPUDirect RDMA (`InfiniBand` / `RoCEv2`), hiding transfer latency behind forward computation.
4. **RadixAttention / Automatic Prefix Caching**:
   Retains evicted KV blocks inside a content-addressed LRU **Radix Tree** keyed by token ID prefixes.
   Shared system prompts, MCP tool schemas, RAG passages, and multi-turn agent trajectories ([Part V](../05-agentic-ai-systems/README.md)) reuse cached KV prefixes in $O(L_{\mathrm{prefix}})$ lookup, cutting `TTFT` and prefill FLOPs by up to $90\%$.
5. **Speculative Decoding (`EAGLE-3` & `MTP` vs. Standalone Drafters)**:
   A fast drafter $q(x)$ proposes $\gamma$ candidate tokens $(\tilde{x}_1, \dots, \tilde{x}_\gamma)$, and the target model $p(x)$ verifies all $\gamma + 1$ positions in **one parallel forward pass** (raising effective arithmetic intensity by $(\gamma + 1)\times$ on idle Tensor Cores).
   Sequential rejection sampling accepts $\tilde{x}_i$ with probability $\min\!\left(1, \frac{p(\tilde{x}_i \mid \mathbf{x}_{<i})}{q(\tilde{x}_i \mid \mathbf{x}_{<i})}\right)$
   and resamples the first rejected slot from $\mathrm{norm}\!\left(\max(0, p - q)\right)$—provably preserving the **exact target distribution $p(x)$**:
   * *Standalone Draft Checkpoints* suffer operational dual-model serving complexity, KV-cache duplication, and lower token acceptance ($\alpha \approx 0.60\text{--}0.70$).
   * **Hidden-State Feature Drafters (`EAGLE-3` & `MTP`)**: **`EAGLE-3`** attaches a tiny ($1\text{--}2$ layer) autoregressive head directly to fused multi-layer target hidden states and token embeddings (trained via multi-step test-time simulation), drafting dynamic candidate trees at $\alpha > 0.80$ ($2.5\times\text{--}3.5\times$ low-batch speedup). **`MTP` (Multi-Token Prediction)** heads pretrained natively inside the backbone ([Chapter 4.2](./02-tokenization-pretraining-and-scaling-laws.md)) provide **zero-extra-checkpoint self-speculative drafting** out of the box.

---

## 4. Post-Training Quantization (PTQ), Microscaling 4-Bit & QAT Internals

Uniform affine quantization maps floating-point tensor $x$ to $b$-bit integers using scale $s$ and zero-point $z$ (*symmetric* quantization fixes $z = 0$):

$$
x_q = \mathrm{clip}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s (x_q - z)
$$

### Overcoming Activation Outliers: From `FP8` & `W4A16` to Blackwell `MXFP4` / `NVFP4`

Above $\sim 6.7\text{B}$ parameters, Transformer hidden states exhibit persistent **emergent outlier channels** whose magnitudes exceed normal features by $100\times$, destroying naive per-tensor `INT8` dynamic range:

* **`FP8` (`E4M3` / `E5M2`, Hardware `W8A8KV8`)**:
  Non-uniform floating-point exponent range absorbs moderate outliers natively on Hopper/Blackwell Tensor Cores—delivering near-lossless $2\times$ matmul TFLOP/s and $2\times$ weight + KV HBM compression.
* **SmoothQuant (`W8A8` `INT8`)**:
  Applies an algebraically invariant per-channel scaling $\mathbf{Y} = (\mathbf{X}\mathrm{diag}(\mathbf{s})^{-1})(\mathrm{diag}(\mathbf{s})\mathbf{W}) = \hat{\mathbf{X}}\hat{\mathbf{W}}$
  with migration factor $s_j = \max(|\mathbf{X}_{:,j}|)^\alpha / \max(|\mathbf{W}_{j,:}|)^{1-\alpha}$ ($\alpha \approx 0.5$),
  migrating quantization difficulty from jagged activations into offline-folded smooth weights.
* **GPTQ & AWQ (`W4A16` Weight-Only Quantization for Bandwidth-Bound Decode)**:
  Store weights in `INT4` (`group_size = 128`, cutting weight HBM traffic by $4\times$) and dequantize on-the-fly to `BF16`/`FP16` inside registers (`Marlin` kernels). **GPTQ** minimizes $\| \mathbf{X}\mathbf{W} - \mathbf{X}\hat{\mathbf{W}} \|_F^2$ via inverse-Hessian Cholesky error compensation $\mathbf{H}^{-1} = (2\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}$, while **AWQ** protects the $0.1\%\text{--}1\%$ of weight channels aligned with large activation magnitudes via optimal per-channel pre-scaling without calibration overfitting. *(Compare `NF4` quantile quantization for QLoRA fine-tuning in [Chapter 4.3](./03-post-training-peft-rlhf-dpo-and-test-time-compute.md).)*
* **Microscaling 4-Bit Tensor-Core Formats (`MXFP4` & `NVFP4`, Hardware `W4A4`)**:
  Unlike `W4A16` (which still executes `BF16` matmuls), NVIDIA Blackwell Tensor Cores execute **native 4-bit weights *and* 4-bit activations (`W4A4`)** via hardware block microscaling over `FP4` (`E2M1`: $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$):
  * **OCP `MXFP4`**: Shares one power-of-two `E8M0` ($8$-bit exponent) block scale across every **$32$ contiguous elements** ($4.25$ effective bits/element).
  * **NVIDIA `NVFP4`**: Tightens granularity to **$16$-element micro-blocks** scaled by fractional **`FP8` (`E4M3`) block scales** plus a per-tensor `FP32` global scale ($\approx 4.5$ effective bits/element)—halving outlier block blast radius relative to `MXFP4`, unlocking **$2\times$ `FP8` ($4\times$ `BF16`) Tensor-Core TFLOP/s** for both prefill and decode, and preserving $< 1\%$ accuracy delta when paired with light recovery QAT.
* **`GGUF` K-Quants (`Q4_K_M`, `Q5_K_M`) & QAT**:
  `GGUF` packs $256$-weight super-blocks with quantized `6-bit` sub-scales for CPU and Apple Silicon unified memory; **Quantization-Aware Training (QAT)** inserts Straight-Through Estimator fake-quant nodes during continued training for sub-4-bit (`NVFP4` recovery, `INT2`, ternary) deployment.

---

## 5. Production Serving Stack Comparison

| Serving Stack | Core Systems Strengths | Native Quantization Formats | Ideal Production Target |
| :--- | :--- | :--- | :--- |
| **`vLLM`** | PagedAttention, chunked prefill, disaggregated `P/D`, broadest model & multi-vendor GPU support | `FP8`, `NVFP4`, `AWQ`, `GPTQ`, `Marlin`, `FP8` KV | Default cloud multi-tenant GPU serving fleets |
| **`SGLang`** | **RadixAttention** prefix tree, disaggregated `P/D` + wide-`EP`, fast `XGrammar` structured JSON/CFG | `FP8`, `NVFP4`, `AWQ`, `GPTQ`, `TorchAO` | Multi-turn agents, RLVR rollout workers, tree search & structured outputs |
| **`TensorRT-LLM` (+ `Dynamo`)** | Ahead-of-time CUDA graphs, custom Hopper/Blackwell `FP8`/`NVFP4` kernels, `NIXL` RDMA `P/D` | `FP8`, `NVFP4`, `MXFP4`, `AWQ`, `SmoothQuant` | Minimum `p99` latency & peak `tok/s/GPU` on NVIDIA clusters |
| **`llama.cpp`** | Zero-dependency C/C++ runtime, Metal/AVX/Vulkan kernels, instant `mmap` load | `GGUF` (`Q4_K_M`, `Q5_K_M`, `IQ4_XS`, `Q8_0`) | Edge hardware, local workstations, Apple Silicon unified memory |

---

## 6. Reference Implementation: Precision- & TP-Aware Roofline & KV-Cache Capacity Planner

```python
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMArch:
    name: str
    params_b: float
    n_layers: int
    n_kv_heads: int
    d_head: int


@dataclass(frozen=True)
class Accelerator:
    name: str
    vram_gib: float
    tflops_bf16: float
    hbm_bw_gbs: float


def calculate_serving_envelope(
    arch: LLMArch,
    gpu: Accelerator,
    tp_gpus: int,
    seq_len: int,
    weight_bytes: float = 1.0,
    kv_bytes: float = 1.0,
    compute_tflops: float | None = None,
    vram_cap: float = 0.90,
    workspace_gib_per_gpu: float = 2.0,
) -> dict[str, float]:
    """Compute precision-scaled Roofline ridge point, TP-aware KV GiB, max concurrency, and B=1 max tok/s."""
    if tp_gpus <= 0:
        raise ValueError("tp_gpus must be positive")
    if tp_gpus <= arch.n_kv_heads and arch.n_kv_heads % tp_gpus != 0:
        raise ValueError("tp_gpus must divide n_kv_heads when tp_gpus <= n_kv_heads")
    if tp_gpus > arch.n_kv_heads and tp_gpus % arch.n_kv_heads != 0:
        raise ValueError("n_kv_heads must divide tp_gpus when tp_gpus > n_kv_heads")

    # Use explicit compute_tflops (e.g., Blackwell NVFP4 or W8A16) or default native FP8 2x scaling
    effective_tflops = (
        compute_tflops
        if compute_tflops is not None
        else gpu.tflops_bf16 * (2.0 if weight_bytes == 1.0 else 1.0)
    )
    ridge_point = (effective_tflops * 1e12) / (gpu.hbm_bw_gbs * 1e9)
    # Linear GEMM intensity I(M) ~ (2 * M) / weight_bytes FLOPs/Byte crosses ridge_point at M* tokens:
    ridge_batch_tokens = 0.5 * weight_bytes * ridge_point

    # Apply vram_cap once to physical VRAM, then subtract static weights and runtime activation/graph workspace
    allocatable_bytes = gpu.vram_gib * (1024**3) * tp_gpus * vram_cap
    weight_footprint = arch.params_b * 1e9 * weight_bytes
    workspace_bytes = workspace_gib_per_gpu * (1024**3) * tp_gpus
    kv_budget_bytes = max(0.0, allocatable_bytes - weight_footprint - workspace_bytes)

    # Replicate GQA KV heads across TP ranks whenever tp_gpus > arch.n_kv_heads
    kv_rep = max(1, tp_gpus // arch.n_kv_heads)
    kv_per_token = 2 * arch.n_layers * (arch.n_kv_heads * kv_rep) * arch.d_head * kv_bytes
    kv_per_sequence = kv_per_token * seq_len
    max_concurrency = int(kv_budget_bytes // kv_per_sequence) if kv_per_sequence > 0 else 0

    total_bw_bytes_s = gpu.hbm_bw_gbs * 1e9 * tp_gpus
    b1_max_tok_s = total_bw_bytes_s / (weight_footprint + kv_per_sequence)

    return {
        "ridge_flops_per_byte": round(ridge_point, 1),
        "ridge_batch_tokens": round(ridge_batch_tokens, 1),
        "kv_tp_replication": float(kv_rep),
        "weights_gib": round(weight_footprint / (1024**3), 2),
        "kv_per_seq_gib": round(kv_per_sequence / (1024**3), 2),
        "max_concurrent_seqs": float(max_concurrency),
        "theoretical_b1_tok_s": round(b1_max_tok_s, 1),
    }


if __name__ == "__main__":
    llama70b = LLMArch("Llama-3-70B-GQA", params_b=70.6, n_layers=80, n_kv_heads=8, d_head=128)
    h100 = Accelerator("H100-80GB-SXM", vram_gib=80.0, tflops_bf16=989.0, hbm_bw_gbs=3350.0)
    env = calculate_serving_envelope(llama70b, h100, tp_gpus=2, seq_len=32768, weight_bytes=1.0, kv_bytes=1.0)
    assert env["ridge_flops_per_byte"] > 580.0 and env["max_concurrent_seqs"] >= 12
```

---

## 7. Production Failure Modes & Mitigations

* **KV Block Preemption Thrashing**:
  Over-admitting concurrent long-output reasoning sequences (`<think>` rollouts) exhausts physical KV pages mid-decode, triggering sequence recomputation or PCIe host-RAM swapping that inflates `p99 TPOT` by $20\times$. Enforce admission control using conservative output-length quantiles or disaggregated KV overflow pools.
* **Unintended GQA KV Replication Under Wide `TP`**:
  Deploying an $n_{kv} = 8$ model at `TP = 16` silently duplicates every KV head $2\times$ across HBM (`kv_rep = 2`), halving expected per-GPU KV concurrency gains while adding inter-node `AllReduce` latency; switch decode nodes past `TP = 8` to `DP-Attention` + `EP`.
* **Speculative Decoding Regression at High Batch Sizes**:
  Once live batch size $B(\gamma + 1)$ pushes verification past `ridge_batch_tokens` into the compute-bound Roofline plateau, draft generation and tree verification overhead become slower than standard decoding; dynamically disable or shrink $\gamma$ above a configured active-batch threshold.
* **PTQ Calibration Domain Mismatch**:
  Calibrating `GPTQ` or `NVFP4` scales on generic English prose and serving dense JSON, code, or multilingual traffic degrades rare-channel scale estimates; always calibrate on production-matched mixed traces.

---

**Navigation**: Previous: [Chapter 4.4: RAG, Dense Embeddings & Hybrid Retrieval](./04-rag-embeddings-and-hybrid-retrieval.md) | Part Index: [Part IV: Transformers & LLMs](./README.md) | Next: [Part V: Agentic AI & Autonomous Systems](../05-agentic-ai-systems/README.md)
