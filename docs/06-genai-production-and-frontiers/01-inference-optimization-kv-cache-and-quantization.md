# Inference Optimization, KV-Cache Systems & Quantization

Serving autoregressive Transformers efficiently requires analyzing the LLM as a physical memory-hierarchy workload executing across GPU High-Bandwidth Memory (HBM), on-chip SRAM, and Tensor Cores.
Almost every modern serving innovation derives directly from two hardware realities:
the **Roofline Arithmetic-Intensity Asymmetry** between prefill and decode, and **KV-Cache Memory Scaling**.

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
($\approx 156\text{ FLOPs/Byte}$ on A100 80GB; $\approx 590\text{ FLOPs/Byte}$ on H100 `FP8`).
Consider a `BF16` linear projection $Y = XW$ multiplying $M$ active tokens ($X \in \mathbb{R}^{M \times d}$) by weight matrix $W \in \mathbb{R}^{d \times d}$ ($2d^2$ bytes):

$$
\mathcal{I}(M) = \frac{2 M d^2\text{ FLOPs}}{(2 d^2 + 4 M d)\text{ Bytes}} \;\xrightarrow{d \gg M}\; M\text{ FLOPs/Byte}
$$

- **Prefill Phase is Compute-Bound ($M = B \cdot L_{\mathrm{prompt}} \gg \mathcal{I}_{\mathrm{ridge}}$)**:
  Ingesting a $4096$-token prompt loads weight matrix $W$ from HBM *once* and amortizes that transfer across $4096$ parallel token rows ($\mathcal{I} \approx 4096 \gg 295$).
  Consequently, **Time To First Token (`TTFT`)** is governed by peak Tensor-Core `FLOP/s` and causal FlashAttention compute.
- **Autoregressive Decode is Memory-Bandwidth-Bound ($M = B \ll \mathcal{I}_{\mathrm{ridge}}$)**:
  Generating one next token per request yields $M = B$.
  At single-stream batch size $B = 1$, $\mathcal{I} \approx \mathbf{1\text{ FLOP/Byte}} \ll 295$:
  every single emitted token must stream **100% of active model weights plus the entire historical KV cache** out of HBM while Tensor Cores sit $>99\%$ idle!
  Low-batch **Time Per Output Token (`TPOT`)** scales linearly with `(Weight Bytes + KV Bytes) / HBM Bandwidth`.

---

## 2. Exact KV-Cache Sizing Formula & Worked Examples

Caching historical Key and Value projections across layers avoids $O(L_{\mathrm{seq}}^2)$ attention recomputation on every decode step.
Across batch size $B$ and sequence length $L_{\mathrm{seq}}$, exact KV-cache memory consumption is:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 2 \times n_{\mathrm{layers}} \times n_{\mathrm{kv\_heads}} \times d_{\mathrm{head}} \times L_{\mathrm{seq}} \times B \times \mathrm{bytes\_per\_elem}
$$

where the leading factor $2$ accounts for both $K$ and $V$ tensors,
and $\mathrm{bytes\_per\_elem}$ equals $2$ for `BF16`/`FP16` or $1$ for `FP8` KV quantization.

### Worked Numerical Examples: Llama-3-8B vs. 70B MHA vs. 70B GQA ($B = 1$, `BF16`)

| Architecture Variant | $n_{\mathrm{layers}}$ | $n_{\mathrm{kv\_heads}}$ | $d_{\mathrm{head}}$ | `BF16` KV / Token | $L_{\mathrm{seq}} = 32{,}768$ ($32\text{k}$) | $L_{\mathrm{seq}} = 131{,}072$ ($128\text{k}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B (GQA-8)** | $32$ | $8$ | $128$ | $128\text{ KiB}$ | **$4.0\text{ GiB}$** | **$16.0\text{ GiB}$** (matches 8B weights!) |
| **70B Hypothetical MHA-64** | $80$ | $64$ | $128$ | $2.50\text{ MiB}$ | **$80.0\text{ GiB}$** ($1\times$ H100 full!) | **$320.0\text{ GiB}$** ($4\times$ H100 exhausted!) |
| **Llama-3-70B (GQA-8)** | $80$ | $8$ | $128$ | $320\text{ KiB}$ | **$10.0\text{ GiB}$** ($8\times$ savings) | **$40.0\text{ GiB}$** ($20.0\text{ GiB}$ in `FP8` KV) |

- **Group-Query Attention (GQA)** shares each KV head across $g = n_{\mathrm{q\_heads}} / n_{\mathrm{kv\_heads}} = 8$ query heads,
  slashing both KV VRAM capacity and per-step HBM read bandwidth by $8\times$ with negligible accuracy delta.
- **Multi-head Latent Attention (MLA)** (used in DeepSeek-V2/V3) compresses joint keys and values further into a low-rank latent vector $c_t^{KV} \in \mathbb{R}^{d_c}$ ($d_c \ll n_{\mathrm{kv\_heads}} d_{\mathrm{head}}$),
  while hybrid architectures interleave **sliding-window local KV layers** ($W = 4096$) with periodic full global-attention layers.

---

## 3. Systems Breakthroughs in Modern Serving Engines

```mermaid
flowchart LR
    In["Request Queue"] --> Iter["Continuous Iteration Scheduler"]
    Iter -->|"Slice Long Prompts"| Mix["Chunked Prefill + Active Decode Batch"]
    Mix <-->|"LRU Radix Tree & Block Tables"| Paged["PagedAttention Physical KV Blocks"]
    Mix --> Spec["Draft Propose + Target Parallel Verify"]
    Spec -->|"Exact Rejection Sample"| Stream["Token Stream & Immediate EOS Eviction"]
```

1. **PagedAttention**:
   Pre-allocating contiguous `max_seq_len` KV slabs wastes $60\text{–}80\%$ of VRAM on internal and external fragmentation.
   Inspired by OS virtual memory paging, **PagedAttention** divides HBM KV storage into fixed-size physical blocks (typically $16$ tokens/block) indexed via per-sequence logical-to-physical block tables.
   Fragmentation waste drops below $4\%$, enabling zero-copy Copy-on-Write parallel sampling and multiplying concurrent batch capacity $B$ by $2\text{–}4\times$.
2. **Continuous Iteration-Level Batching**:
   Static batching forces completed short sequences to sit idle until the longest request in the batch finishes.
   Iteration-level scheduling frees physical KV pages on the exact step `<EOS>` is emitted and inserts queued prompts immediately on the next forward iteration.
3. **Chunked Prefill & Prefill-Decode Disaggregation**:
   An unchunked $64\text{k}$-token prefill monopolizes the GPU for hundreds of milliseconds, stalling `TPOT` across all concurrent streaming users.
   **Chunked prefill** splits long incoming prompts into $512\text{–}2048$ token chunks piggybacked alongside memory-bound decode tokens in one mixed batch—simultaneously bounding `TPOT` tail spikes and lifting batch arithmetic intensity toward $\mathcal{I}_{\mathrm{ridge}}$.
   High-scale clusters further disaggregate **Prefill Nodes** (compute-optimized) from **Decode Nodes** (HBM-bandwidth-optimized), streaming KV blocks across RDMA/NVLink.
4. **RadixAttention / Automatic Prefix Caching**:
   Maintains evicted KV blocks inside a content-addressed LRU **Radix Tree** keyed by token sequences.
   Shared system prompts, tool schemas, RAG passages, and multi-turn agent histories reuse cached KV prefixes in $O(L_{\mathrm{prefix}})$ lookup, cutting `TTFT` and prefill FLOPs by up to $90\%$.
5. **Speculative Decoding (Mathematically Lossless Acceleration)**:
   A tiny fast draft model $q(x)$ (or EAGLE/Medusa draft head) autoregressively proposes $\gamma$ candidate tokens $(\tilde{x}_1, \dots, \tilde{x}_\gamma)$.
   The target model $p(x)$ evaluates all $\gamma + 1$ positions in **one parallel forward pass** ($\mathcal{I} \approx \gamma + 1$, tapping idle Tensor Cores).
   Sequential rejection sampling accepts $\tilde{x}_i$ with probability $\min\!\left(1, \frac{p(\tilde{x}_i \mid x_{<i})}{q(\tilde{x}_i \mid x_{<i})}\right)$
   and resamples the first rejected slot directly from $\mathrm{norm}\!\left(\max(0, p - q)\right)$—provably preserving the **exact target distribution $p(x)$** with $1.8\text{–}3.0\times$ lower low-batch `TPOT`.

---

## 4. Post-Training Quantization (PTQ) & QAT Internals

Uniform affine quantization maps floating-point tensor $x$ to $b$-bit integers using scale $s$ and zero-point $z$ (*symmetric* quantization fixes $z = 0$):

$$
x_q = \mathrm{clip}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s (x_q - z)
$$

### Overcoming the Emergent Activation Outlier Problem

Above $\sim 6.7\text{B}$ parameters, Transformer hidden states exhibit persistent **emergent outlier channels** whose magnitudes exceed normal features by $100\times$.
Naive per-tensor `INT8` activation quantization stretches $s$ to cover those few outliers, collapsing $99\%$ of normal channels into a handful of integer bins:

- **`FP8` (`E4M3` / `E5M2`, Hardware `W8A8KV8`)**:
  Non-uniform floating-point exponent range absorbs moderate outliers natively on Hopper/Blackwell Tensor Cores—delivering near-lossless $2\times$ matmul TFLOP/s and $2\times$ weight + KV compression.
- **SmoothQuant (`W8A8` `INT8`)**:
  Applies a mathematically equivalent channel-wise scaling $Y = (X \mathrm{diag}(s)^{-1})(\mathrm{diag}(s) W) = \hat{X}\hat{W}$
  with migration factor $s_j = \max(|X_{:,j}|)^\alpha / \max(|W_{j,:}|)^{1-\alpha}$ ($\alpha \approx 0.5$),
  flattening jagged activation outliers and folding $\mathrm{diag}(s)$ offline into smooth weights for fast `INT8` Tensor-Core GEMMs.
- **GPTQ (`W4A16` Hessian Error Compensation)**:
  Minimizes layer-wise reconstruction $\|XW - X\hat{W}\|_F^2$ via Optimal Brain Quantization,
  using inverse-Hessian Cholesky updates $H^{-1} = (2 X^\top X + \lambda I)^{-1}$ to compensate column quantization errors across remaining unquantized columns.
- **AWQ (Activation-Aware Weight Quantization, `W4A16`)**:
  Observes that the $0.1\text{–}1\%$ of weight channels aligned with large activation magnitudes dominate output error.
  Multiplying salient channels by an optimal per-channel scale $s > 1$ prior to `INT4` group rounding (`group_size=128`) preserves accuracy without overfitting to calibration text.
- **`GGUF` K-Quants (`Q4_K_M`, `Q5_K_M`) & QAT**:
  `GGUF` packs $256$-weight super-blocks with quantized `6-bit` sub-scales and mixed precision on sensitive `attn_v`/`ffn_down` projections for CPU and Apple Silicon unified RAM;
  **Quantization-Aware Training (QAT)** inserts Straight-Through Estimator fake-quant nodes during training when targeting extreme sub-4-bit (`INT2` / ternary) regimes.

---

## 5. Production Serving Stack Comparison

| Serving Stack | Core Systems Strengths | Native Quantization Formats | Ideal Production Target |
| :--- | :--- | :--- | :--- |
| **`vLLM`** | PagedAttention, chunked prefill, broadest model & multi-vendor GPU ecosystem | `FP8`, `AWQ`, `GPTQ`, `Marlin` W4A16, `FP8` KV | Default cloud multi-tenant GPU serving fleets |
| **`SGLang`** | **RadixAttention** prefix tree, ultra-fast XGrammar structured JSON/CFG decoding | `FP8`, `AWQ`, `GPTQ`, `TorchAO` | Multi-turn agents, tree search, heavy structured-output workloads |
| **`TensorRT-LLM`** | Ahead-of-time CUDA graphs, custom Hopper/Blackwell `FP8`/`NVFP4` kernels, NVLink | `FP8`, `NVFP4`, `AWQ`, `SmoothQuant` | Minimum `p99` latency & peak `tok/s/GPU` on NVIDIA clusters |
| **`llama.cpp`** | Zero-dependency C/C++ runtime, Metal/AVX/Vulkan kernels, instant `mmap` load | `GGUF` (`Q4_K_M`, `Q5_K_M`, `IQ4_XS`, `Q8_0`) | Edge hardware, local workstations, Apple Silicon unified memory |

---

## 6. Reference Implementation: Roofline & KV-Cache VRAM Capacity Planner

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
    vram_cap: float = 0.90,
) -> dict[str, float]:
    """Computes roofline ridge point, weight & KV GiB, max batch concurrency, and B=1 max tok/s."""
    ridge_point = (gpu.tflops_bf16 * 1e12) / (gpu.hbm_bw_gbs * 1e9)
    allocatable_bytes = gpu.vram_gib * (1024**3) * tp_gpus * vram_cap

    weight_footprint = arch.params_b * 1e9 * weight_bytes
    # Reserve ~8% of allocatable pool for CUDA workspace, activations, and CUDA graph buffers
    kv_budget_bytes = max(0.0, allocatable_bytes * 0.92 - weight_footprint)

    kv_per_token = 2 * arch.n_layers * arch.n_kv_heads * arch.d_head * kv_bytes
    kv_per_sequence = kv_per_token * seq_len
    max_concurrency = int(kv_budget_bytes // kv_per_sequence) if kv_per_sequence > 0 else 0

    total_bw_bytes_s = gpu.hbm_bw_gbs * 1e9 * tp_gpus
    b1_max_tok_s = total_bw_bytes_s / (weight_footprint + kv_per_sequence)

    return {
        "ridge_flops_per_byte": round(ridge_point, 1),
        "weights_gib": round(weight_footprint / (1024**3), 2),
        "kv_per_seq_gib": round(kv_per_sequence / (1024**3), 2),
        "max_concurrent_seqs": float(max_concurrency),
        "theoretical_b1_tok_s": round(b1_max_tok_s, 1),
    }


if __name__ == "__main__":
    llama70b = LLMArch("Llama-3-70B-GQA", params_b=70.6, n_layers=80, n_kv_heads=8, d_head=128)
    h100 = Accelerator("H100-80GB-SXM", vram_gib=80.0, tflops_bf16=989.0, hbm_bw_gbs=3350.0)
    env = calculate_serving_envelope(llama70b, h100, tp_gpus=2, seq_len=32768, weight_bytes=1.0, kv_bytes=1.0)
    assert env["max_concurrent_seqs"] >= 10
```

---

## 7. Production Failure Modes & Mitigations

- **KV Block Preemption Thrashing**:
  Over-admitting concurrent long-output sequences exhausts physical KV pages mid-decode,
  triggering sequence recomputation or PCIe host-RAM swapping that inflates `p99 TPOT` by $20\times$.
  Enforce admission control using conservative output-length quantiles.
- **Speculative Decoding Regression at High Batch Sizes**:
  Once live batch size $B \ge 32\text{–}64$, parallel verification of $B(\gamma + 1)$ tokens crosses $\mathcal{I}_{\mathrm{ridge}}$ into the compute-bound regime,
  making draft-model overhead slower than standard decoding.
  Dynamically disable speculation above a configured active-batch threshold.
- **PTQ Calibration Domain Mismatch**:
  Calibrating `GPTQ` on generic English prose and deploying on dense JSON, code, or multilingual traffic degrades rare-channel Hessian estimates;
  always calibrate on production-matched samples or prefer `FP8` / `AWQ`.

---

**Previous:** [Part VI Overview: GenAI Production & Frontiers](../06-genai-production-and-frontiers/README.md) | **Part Index:** [Part VI Overview](../06-genai-production-and-frontiers/README.md) | **Next:** [Chapter 6.2: Diffusion, Flow Matching, Multimodal & World Models](./02-diffusion-flow-matching-multimodal-and-world-models.md)
