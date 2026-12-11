# Chapter 16: The Physics of LLM Inference — Roofline Bounds, PagedAttention, P/D Disaggregation, and Quantization

Engineers deploying their first frontier language model routinely encounter a hardware paradox that defies intuition trained on image classification or offline batch training. Provisioned on an NVIDIA H100 SXM accelerator rated for nearly two quadrillion `FP8` floating-point operations per second ($1{,}978\text{ TFLOP/s}$), an interactive streaming endpoint serving six concurrent users saturates `100%` of High-Bandwidth Memory (`HBM3`) read throughput while its Tensor Cores sit **$98\%$ compute-idle**—and over **$99.6\%$ idle** for a single user stream. Upgrading to an accelerator with twice the peak `FLOP/s` but identical memory bandwidth yields zero improvement in streaming token speed.

Serving autoregressive Transformers at scale requires modeling inference not as an abstract sequence of matrix multiplications, but as a physical memory-hierarchy workload executing across off-chip HBM, on-chip SRAM, GPUDirect RDMA fabrics, and low-precision Tensor Cores. Nearly every modern serving breakthrough—`PagedAttention`, `RadixAttention`, Disaggregated Prefill-Decode (`P/D`), `EAGLE-3` speculative decoding, and microscaled `NVFP4` quantization—derives directly from two first-principles equations: the **Roofline arithmetic-intensity asymmetry** between prompt ingestion and token generation, and **Key-Value (`KV`) cache memory scaling** across sequence length and model depth.

## 16.1 The Roofline Model and Prefill-Decode Asymmetry

For any GPU kernel executing $F$ floating-point operations while transferring $D$ bytes between off-chip HBM and on-chip SRAM registers, **arithmetic intensity** is the ratio $\mathcal{I} = F / D$, measured in $\mathrm{FLOPs}/\mathrm{Byte}$. Given an accelerator's peak Tensor-Core compute ceiling $P_{\mathrm{peak}}$ ($\mathrm{FLOP/s}$) and peak off-chip memory bandwidth $\mathrm{BW}_{\mathrm{HBM}}$ ($\mathrm{Bytes/s}$), attainable kernel throughput obeys the classical hardware Roofline bound:

$$
P_{\mathrm{attainable}}(\mathcal{I}) = \min\!\left(P_{\mathrm{peak}},\; \mathcal{I} \times \mathrm{BW}_{\mathrm{HBM}}\right), \qquad \mathcal{I}_{\mathrm{ridge}} = \frac{P_{\mathrm{peak}}}{\mathrm{BW}_{\mathrm{HBM}}}
$$

The ridge point $\mathcal{I}_{\mathrm{ridge}}$ marks the minimum number of arithmetic operations a kernel must perform per transferred HBM byte to prevent Tensor Cores from stalling on memory fetches. On an NVIDIA H100 SXM (`BW_HBM` $= 3.35\text{ TB/s}$), dense `BF16` execution ($P_{\mathrm{peak}} = 989\text{ TFLOP/s}$) sets $\mathcal{I}_{\mathrm{ridge}} = 989 \times 10^{12} / (3.35 \times 10^{12}) \approx \mathbf{295.2\text{ FLOPs/Byte}}$ (compared with $\approx 156\text{ FLOPs/Byte}$ on an A100 80GB). Enabling native `FP8` Tensor Cores doubles peak compute to $1{,}978\text{ TFLOP/s}$ against the exact same memory bus, doubling the ridge point to $\mathcal{I}_{\mathrm{ridge}} \approx \mathbf{590.4\text{ FLOPs/Byte}}$.

To see why Transformer inference splits into two incompatible hardware regimes, evaluate a `BF16` linear projection $\mathbf{Y} = \mathbf{X}\mathbf{W}$ multiplying $M$ active tokens ($\mathbf{X} \in \mathbb{R}^{M \times d}$, reading $2 M d$ bytes) against a square weight matrix $\mathbf{W} \in \mathbb{R}^{d \times d}$ (reading $2 d^2$ bytes) and writing $\mathbf{Y} \in \mathbb{R}^{M \times d}$ ($2 M d$ bytes). Because each of the $M \cdot d$ output coordinates computes a $d$-dimensional multiply-accumulate ($2 d$ FLOPs), total work is $2 M d^2$ FLOPs across $2 d^2 + 4 M d$ HBM bytes:

$$
\mathcal{I}_{\mathrm{BF16}}(M) = \frac{2 M d^2\text{ FLOPs}}{(2 d^2 + 4 M d)\text{ Bytes}} = \frac{M d}{d + 2 M}\text{ FLOPs/Byte} \;\xrightarrow{M \ll d}\; M\text{ FLOPs/Byte}
$$

More generally, when weights are stored at $w_{\mathrm{bytes}}$ bytes per parameter and $M \ll d$ so weight reads ($w_{\mathrm{bytes}} d^2$) dominate activation I/O, arithmetic intensity scales as $\mathcal{I}(M) \approx \frac{2 M}{w_{\mathrm{bytes}}}\text{ FLOPs/Byte}$.

### Worked Numerical Example 16.1 — 1,365 FLOPs/Byte Prefill versus 1 FLOP/Byte Decode

Evaluating both phases of autoregressive serving on an H100 SXM (`BF16` ridge $\mathbf{295.2\text{ FLOPs/Byte}}$; `FP8` ridge $\mathbf{590.4\text{ FLOPs/Byte}}$) for a Transformer projection of hidden width $d = 4096$—mapped onto the log-log Roofline ceilings in Figure 16.1—reveals why no single static kernel configuration can optimize both latency metrics simultaneously.

During the **prompt prefill phase**, ingesting a single $4096$-token RAG context ($B = 1, L_{\mathrm{prompt}} = 4096$) presents $M = B \cdot L_{\mathrm{prompt}} = 4096$ parallel token rows to every linear projection. Because $M = d = 4096$ lies well outside the small-batch $M \ll d$ approximation, we evaluate the exact `BF16` Roofline ratio directly:

$$
\mathcal{I}_{\mathrm{BF16}}(4096) = \frac{2 \cdot 4096^3\text{ FLOPs}}{\left(2 \cdot 4096^2 + 4 \cdot 4096^2\right)\text{ Bytes}} = \frac{4096}{3} \approx \mathbf{1365.3\text{ FLOPs/Byte}} \gg 295.2\text{ FLOPs/Byte}
$$

Each $d \times d$ weight matrix streams across the HBM3 bus *once* and is amortized across $4096$ token activations tiled in on-chip SRAM. Consequently, **Time To First Token (`TTFT`)** sits more than $4.6\times$ above the hardware ridge point inside the compute-bound plateau, governed strictly by sustained Tensor-Core `TFLOP/s` and causal `FlashAttention-2/3` quadratic attention compute (Chapter 13).

During the **autoregressive decode phase**, by contrast, causal data dependencies permit generating only one next token per active request ($M = B \ll d$). For a single `BF16` user stream ($B = 1$), arithmetic intensity collapses by three orders of magnitude:

$$
\mathcal{I}_{\mathrm{BF16}}(1) = \frac{4096}{4096 + 2} \approx \mathbf{1.00\text{ FLOP/Byte}} \ll 295.2\text{ FLOPs/Byte}
$$

Tensor-Core utilization falls to $1.00 / 295.2 \approx 0.34\%$. Even when batching $B = 6$ concurrent interactive streams in `FP8` ($w_{\mathrm{bytes}} = 1.0\text{ byte}$), decode intensity reaches only $\mathcal{I}_{\mathrm{FP8}}(6) \approx 2(6) / 1.0 = \mathbf{12.0\text{ FLOPs/Byte}}$ against the $590.4\text{ FLOPs/Byte}$ `FP8` ridge—leaving $1 - 12.0 / 590.4 = \mathbf{98.0\%}$ of Tensor-Core compute idle, as plotted along the sloped HBM-bandwidth ceiling of Figure 16.1. Because every emitted token must stream $100\%$ of active model parameters plus historical KV states out of off-chip memory, low-batch **Time Per Output Token (`TPOT`)** obeys the strict physical lower bound:

$$
\mathrm{TPOT}_{\min}(B = 1) = \frac{\mathrm{Bytes}_{\mathrm{weights}}^{\mathrm{active}} + \mathrm{Bytes}_{\mathrm{KV}}(L)}{\mathrm{BW}_{\mathrm{HBM}}}
$$

where $\mathrm{Bytes}_{\mathrm{weights}}^{\mathrm{active}}$ equals the full model weight footprint for dense decoders, or strictly the active per-token parameter subset (shared plus top-$k$ routed experts, e.g., $37\text{B}$ of $671\text{B}$ in `DeepSeek-V3`, Chapter 12) at $B = 1$—though as concurrent batch size $B$ rises, the union of distinct routed experts touched across the batch rapidly approaches total `MoE` weight memory.

![Figure 16.1 — GPU Roofline Model: HBM-Bound Decode vs. Compute-Bound Prefill](../figures/fig16_h100_roofline.svg)

## 16.2 Exact KV-Cache Sizing, GQA Scaling, and Wide-TP Replication

Caching historical Key and Value projections across all $N_{\mathrm{layers}}$ Transformer blocks reduces per-step decode attention from $O(L^2)$ recomputation to $O(L)$, trading compute for HBM capacity and read bandwidth. Across batch size $B$ and sequence length $L$, exact KV-cache memory consumption is:

$$
\mathrm{Bytes}_{\mathrm{KV}} = 2 \cdot B \cdot L \cdot N_{\mathrm{layers}} \cdot n_{kv} \cdot d_h \cdot \mathrm{bytes\_per\_elem}
$$

where the leading factor $2$ counts both $\mathbf{K}$ and $\mathbf{V}$ tensors, $n_{kv}$ denotes the number of KV heads per layer, $d_h$ is head dimension, and $\mathrm{bytes\_per\_elem}$ equals $2$ for `BF16`/`FP16` or $1$ for `FP8` KV quantization. When sharding a model via Tensor Parallelism (Chapter 13) across $N_{\mathrm{TP}}$ GPUs, a subtle hardware constraint emerges whenever $N_{\mathrm{TP}} > n_{kv}$: because each GPU rank requires local KV heads to service its slice of query heads without per-token cross-GPU KV gather traffic, `GQA` KV heads must be **replicated** by factor $r_{\mathrm{KV}} = \max(1, N_{\mathrm{TP}} / n_{kv})$, multiplying cluster-wide KV memory consumption by $r_{\mathrm{KV}}$.

### Worked Numerical Example 16.2 — KV-Cache Sizing Across Llama-3-8B, 70B MHA, and 70B GQA

To appreciate why Grouped-Query Attention (`GQA`, Chapter 12) became universal across production models, compare single-sequence ($B = 1$) `BF16` KV footprints ($\mathrm{bytes\_per\_elem} = 2$) at context lengths $L = 32{,}768$ ($32\text{k}$) and $L = 131{,}072$ ($128\text{k}$).

In a hypothetical **70B `MHA-64`** model ($N_{\mathrm{layers}} = 80, n_{kv} = 64, d_h = 128$), every single token requires $2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440\text{ bytes} = \mathbf{2.50\text{ MiB/token}}$ of KV storage. At $L = 32{,}768$, one active session consumes $32{,}768 \times 2.50\text{ MiB} = \mathbf{80.0\text{ GiB}}$—exhausting an entire H100 80GB card before loading a single model parameter—and expands to **$320.0\text{ GiB}$** at $L = 131{,}072$.

In **Llama-3-70B (`GQA-8`)** ($N_{\mathrm{layers}} = 80, n_{kv} = 8, d_h = 128$), sharing each KV head across $G = n_h / n_{kv} = 64 / 8 = 8$ query heads shrinks per-token capacity and per-step HBM read bandwidth by $8\times$ to $2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ bytes} = \mathbf{320\text{ KiB/token}}$ ($160\text{ KiB/token}$ in `FP8` KV). A $32\text{k}$ sequence drops to **$10.0\text{ GiB}$** in `BF16` (**$5.0\text{ GiB}$** in `FP8` KV), while a $128\text{k}$ session requires **$40.0\text{ GiB}$** in `BF16` (**$20.0\text{ GiB}$** in `FP8` KV). Placed on a `TP = 2` H100-80GB node in full `FP8` ($70.6\text{B}$ parameters $= 65.75\text{ GiB}$ weights, $90\%$ VRAM cap $= 144.0\text{ GiB}$ allocatable, minus $4.0\text{ GiB}$ CUDA graph and activation workspace), the remaining **$74.25\text{ GiB}$** KV budget holds $\lfloor 74.25 / 5.00 \rfloor = \mathbf{14}$ non-preempting $32\text{k}$-token sequences concurrently, streaming a single $32\text{k}$ session at up to $(2 \times 3{,}350\text{ GB/s}) / (70.6\text{ GB} + 5.37\text{ GB}) \approx \mathbf{88.2\text{ tokens/s}}$.

| Architecture Variant | $N_{\mathrm{layers}}$ | $n_{kv}$ | $d_h$ | `BF16` KV / Token | $L = 32{,}768$ ($32\text{k}$) | $L = 131{,}072$ ($128\text{k}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-3-8B (`GQA-8`)** | $32$ | $8$ | $128$ | $128\text{ KiB}$ | **$4.0\text{ GiB}$** | **$16.0\text{ GiB}$** (equals 8B `BF16` weights) |
| **70B Hypothetical `MHA-64`** | $80$ | $64$ | $128$ | $2.50\text{ MiB}$ | **$80.0\text{ GiB}$** ($1\times$ H100 full) | **$320.0\text{ GiB}$** ($4\times$ H100 exhausted) |
| **Llama-3-70B (`GQA-8`)** | $80$ | $8$ | $128$ | $320\text{ KiB}$ | **$10.0\text{ GiB}$** ($8\times$ savings) | **$40.0\text{ GiB}$** ($20.0\text{ GiB}$ in `FP8` KV) |

Frontier architectures push KV compression even further (Chapter 12): **Multi-Head Latent Attention (`MLA`)** in `DeepSeek-V2/V3` caches only a compressed joint latent vector plus a shared rotary key ($d_c + d_R = 576$ elements per layer, equivalent to $2.25$ `GQA` heads), while **hybrid linear-attention / SSM + global-attention stacks** (`Qwen3-Next`, `Nemotron-H`, `Gemma-3`) maintain constant-size recurrent state on $75\%\text{--}87.5\%$ of layers and allocate full KV caches on only every fourth or eighth block.

## 16.3 PagedAttention, Radix Trees, P/D Disaggregation, and Speculative Decoding

```mermaid
flowchart LR
    In["KV-Aware Global Router"] -->|"Prompt Prefill"| Prefill["Prefill Pool (High-TP Compute Nodes + Radix Prefix Tree)"]
    Prefill -->|"Layer-Pipelined GPUDirect RDMA KV Stream"| Decode["Decode Pool (Wide-EP + DP-Attention + PagedAttention)"]
    Decode --> Spec["EAGLE-3 / MTP Hidden-State Draft + Parallel Target Verify"]
    Spec -->|"Exact Rejection Sample"| Stream["Token Stream + Immediate EOS Page Free"]
```

Modern serving runtimes combine five systems mechanisms to saturate both memory capacity and Tensor-Core compute:

**PagedAttention and Continuous Iteration-Level Batching** eliminate KV fragmentation. Early serving engines pre-allocated contiguous `max_seq_len` HBM slabs per request, wasting $60\%\text{--}80\%$ of VRAM on unused future slots (internal fragmentation) and unallocatable gaps (external fragmentation). Inspired by operating-system virtual memory, `PagedAttention` slices KV storage into fixed physical blocks of $16$ tokens mapped via per-sequence logical-to-physical block tables. Memory waste drops below $4\%$, enabling Copy-on-Write beam/parallel rollouts and multiplying live batch size $B$ by $2\times\text{--}4\times$—which directly lifts decode arithmetic intensity $\mathcal{I}(B)$ up the Roofline ramp. **Iteration-level scheduling** releases physical blocks on the exact decode step `<EOS>` is emitted, while **chunked prefill** (in co-located clusters) slices long incoming prompts into $512\text{--}2048$ token chunks piggybacked onto memory-bound decode steps to bound `TPOT` jitter.

**RadixAttention (Automatic Prefix Caching)** retains recently completed KV blocks inside a content-addressed Least-Recently-Used (`LRU`) **Radix Tree** indexed by token-ID sequences. Multi-turn agent loops (Chapter 17), shared MCP tool catalogs (Chapter 18), and repeated RAG document contexts reuse cached KV blocks in $O(L_{\mathrm{prefix}})$ tree lookup, slashing `TTFT` and redundant prefill FLOPs by up to $90\%$.

**Disaggregated Prefill-Decode (`P/D`)** (`DistServe`, `Mooncake`, NVIDIA `Dynamo`, and disaggregated `vLLM` / `SGLang`) resolves the structural conflict that remains even under chunked prefill: compute-heavy $64\text{k}$-token prefills contend directly with strict $25\text{ ms}$ `p99 TPOT` decode Service Level Objectives (`SLO`s), and the optimal parallelism topology differs sharply between phases. Disaggregated `P/D` separates serving into two independently scaled pools behind a KV-cache-aware router. The **Prefill Pool** deploys high Tensor/Context Parallelism (`TP`/`CP`) to crush `TTFT` on dense prompt bursts without stalling active streams. As each layer completes prefill, asynchronous transport engines (`Mooncake` Transfer Engine, NVIDIA `NIXL`) stream newly computed KV pages layer-by-layer over GPUDirect RDMA (`InfiniBand` or `RoCEv2`) directly into the **Decode Pool** (or a distributed DRAM/NVMe KV cache tier), hiding network transfer behind forward compute. Crucially, for large Sparse Mixture-of-Experts (`MoE`) models (`DeepSeek-V3`), Decode nodes pair **Data-Parallel Attention (`DP-Attention`)** with wide **Expert Parallelism (`EP` $= 32\text{--}144$)**, aggregating thousands of concurrent decode tokens globally so every routed expert receives enough tokens to cross $\mathcal{I}_{\mathrm{ridge}}$.

**Speculative Decoding (`EAGLE-3` and `MTP`)** harvests idle Tensor Cores during low-batch decoding without altering output quality. A lightweight drafter $q$ proposes $\gamma$ speculative tokens $(\tilde{x}_1, \dots, \tilde{x}_\gamma)$ sequentially, after which the target model $p$ scores all $\gamma + 1$ positions in **one parallel forward pass**—multiplying effective arithmetic intensity by $(\gamma + 1)\times$ at roughly single-token HBM weight-read latency. Sequential rejection sampling accepts draft token $\tilde{x}_i$ with probability $\alpha_i(\tilde{x}_i)$ and, upon the first rejection at index $i$, resamples a replacement token from the clipped positive residual distribution:

$$
\alpha_i(\tilde{x}_i) = \min\!\left(1,\; \frac{p(\tilde{x}_i \mid \mathbf{x}_{<i})}{q(\tilde{x}_i \mid \mathbf{x}_{<i})}\right), \qquad p_{\mathrm{res}}(x \mid \mathbf{x}_{<i}) = \frac{\max\!\left(0,\; p(x \mid \mathbf{x}_{<i}) - q(x \mid \mathbf{x}_{<i})\right)}{\sum_{v} \max\!\left(0,\; p(v \mid \mathbf{x}_{<i}) - q(v \mid \mathbf{x}_{<i})\right)}
$$

If all $\gamma$ drafts pass, an $(\gamma + 1)$-th bonus token is sampled directly from $p(\cdot \mid \mathbf{x}_{\le \gamma})$, provably recovering the **exact target distribution $p(\mathbf{x})$** at any temperature.

Whereas standalone draft models require dual KV caches, separate parallelism layouts, and plateau near acceptance rate $\alpha \approx 0.65$, **`EAGLE-3`** attaches a tiny $1\text{--}2$ layer autoregressive head directly to fused multi-layer target hidden states and token embeddings (trained via multi-step test-time rollout simulation), achieving $\alpha > 0.80$ and $2.5\times\text{--}3.5\times$ low-batch wall-clock speedups. Models pretrained with native **Multi-Token Prediction (`MTP`)** heads (Chapter 13) unlock zero-extra-checkpoint self-speculative drafting out of the box.

Because parallel target verification processes $B(\gamma + 1)$ active tokens simultaneously, speculative engines must enforce an automatic batch cutoff: once $B(\gamma + 1)$ exceeds the Roofline critical batch threshold $M^*$, verification crosses into the compute-bound plateau and draft tree overhead becomes slower than standard autoregressive decoding.

## 16.4 Quantization Physics: From FP8 and SmoothQuant to AWQ and NVFP4

Because low-batch decode latency scales directly with weight and KV bytes streamed from HBM, reducing precision cuts `TPOT` and expands KV concurrency simultaneously. Uniform affine quantization maps a real tensor $x$ onto a $b$-bit integer grid $[q_{\min}, q_{\max}]$ via scale $s$ and integer zero-point $z$ (symmetric quantization sets $z = 0$):

$$
x_q = \mathrm{clip}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s (x_q - z)
$$

Past roughly $6.7\text{B}$ parameters, Transformer hidden states develop persistent **emergent outlier channels** whose activation magnitudes reach $100\times$ typical feature channels across every token position and layer. Naive per-tensor `INT8` activation quantization stretches scale $s$ to accommodate those few spikes, collapsing normal channels onto zero and destroying perplexity. Production inference engines defeat activation outliers through four progressive hardware-software co-designs.

On NVIDIA Hopper and Blackwell accelerators, **hardware `FP8` (`E4M3` for forward weights/activations and `E5M2` for wider dynamic range, `W8A8KV8`)** replaces uniform integer spacing with floating-point exponent bins. The non-uniform exponent range absorbs moderate activation spikes natively inside `FP8` Tensor Cores, simultaneously halving weight and KV HBM traffic and doubling peak GEMM `TFLOP/s` without post-training collapse.

Where integer `W8A8` `INT8` hardware is targeted, **`SmoothQuant`** exploits a diagonal rescaling invariance across the activation-weight boundary:

$$
\mathbf{Y} = \left(\mathbf{X}\,\mathrm{diag}(\mathbf{s})^{-1}\right)\left(\mathrm{diag}(\mathbf{s})\,\mathbf{W}\right) = \hat{\mathbf{X}}\hat{\mathbf{W}}, \qquad s_j = \frac{\max(|\mathbf{X}_{:,j}|)^\alpha}{\max(|\mathbf{W}_{j,:}|)^{1-\alpha}}
$$

With migration hyperparameter $\alpha \approx 0.5$, dividing column $j$ of $\mathbf{X}$ by $s_j$ dampens jagged activation outliers while folding the compensating factor $s_j$ offline into row $j$ of static weight matrix $\mathbf{W}$, equalizing dynamic range so both $\hat{\mathbf{X}}$ and $\hat{\mathbf{W}}$ quantize cleanly to `INT8`.

When low-batch `TPOT` is strictly memory-bandwidth-bound, **weight-only `W4A16` formats (`GPTQ` and `AWQ`)** compress weights $4\times$ to `INT4` (`group_size = 128`) in HBM and dequantize them on-the-fly into `FP16`/`BF16` inside GPU registers (`Marlin` kernels) immediately prior to Tensor-Core multiply-accumulate. **`GPTQ`** minimizes layerwise squared output error $\|\mathbf{X}\mathbf{W} - \mathbf{X}\hat{\mathbf{W}}\|_F^2$ column-by-column using inverse-Hessian Cholesky error compensation $\mathbf{H}^{-1} = (2\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}$ to redistribute rounding error across remaining unquantized weights. **`AWQ` (Activation-Aware Weight Quantization)** observes instead that weight salience is governed not by weight magnitude, but by *activation* magnitude: protecting the $0.1\%\text{--}1\%$ of weight channels aligned with outlier activations via grid-searched per-channel pre-scaling matches or exceeds `GPTQ` accuracy while avoiding overfitting to narrow calibration domains (unlike `NF4` quantile quantization, which targets static `QLoRA` fine-tuning storage in Chapter 14 rather than high-speed register dequantization).

The frontier on NVIDIA Blackwell shifts from weight-only `W4A16` to **native microscaling 4-bit Tensor-Core execution (`MXFP4` and `NVFP4`, hardware `W4A4`)**, quantizing *both* weights and activations onto the non-uniform 4-bit `FP4` (`E2M1`: $\pm\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$) lattice with hardware-accelerated block scales. Open Compute **`MXFP4`** shares one power-of-two `E8M0` ($8$-bit exponent) scale across every **$32$ contiguous elements** ($4 + 8/32 = 4.25$ effective bits/element). NVIDIA **`NVFP4`** tightens micro-block granularity to **$16$ elements** scaled by fractional **`FP8` (`E4M3`) block scales** beneath a per-tensor `FP32` global scale ($\approx 4.5$ effective bits/element). Halving block width and introducing mantissa precision inside the scale itself cuts local outlier blast radius sharply, unlocking **$2\times$ `FP8` ($4\times$ `BF16`) Tensor-Core `TFLOP/s`** for prefill while nearly halving HBM weight bytes for decode, preserving $<1\%$ accuracy delta when paired with brief Quantization-Aware Training (`QAT`) recovery on production-matched mixed traces. For CPU and Apple Silicon unified-memory workstations without `FP4` Tensor Cores, **`GGUF` K-quants** (`Q4_K_M`, `Q5_K_M`) pack $256$-weight super-blocks with quantized $6$-bit sub-scales optimized for zero-copy `mmap` execution.

| Serving Stack | Core Systems Strengths | Native Quantization Formats | Ideal Production Target |
| :--- | :--- | :--- | :--- |
| **`vLLM`** | `PagedAttention`, chunked prefill, disaggregated `P/D`, broadest model & multi-vendor GPU support | `FP8`, `NVFP4`, `AWQ`, `GPTQ`, `Marlin`, `FP8` KV | Default cloud multi-tenant GPU serving fleets |
| **`SGLang`** | **`RadixAttention`** prefix tree, disaggregated `P/D` + wide-`EP`, fast `XGrammar` structured CFG | `FP8`, `NVFP4`, `AWQ`, `GPTQ`, `TorchAO` | Multi-turn agents, `RLVR` rollout workers, tree search & structured JSON |
| **`TensorRT-LLM` (+ `Dynamo`)** | Ahead-of-time CUDA graphs, custom Hopper/Blackwell `FP8`/`NVFP4` kernels, `NIXL` RDMA `P/D` | `FP8`, `NVFP4`, `MXFP4`, `AWQ`, `SmoothQuant` | Minimum `p99` latency & peak `tok/s/GPU` on NVIDIA clusters |
| **`llama.cpp`** | Zero-dependency C/C++ runtime, Metal/AVX/Vulkan kernels, instant `mmap` startup | `GGUF` (`Q4_K_M`, `Q5_K_M`, `IQ4_XS`, `Q8_0`) | Edge hardware, developer workstations, Apple Silicon unified memory |

## 16.5 Reference Implementation: Precision- and TP-Aware Serving Capacity Planner

Listing 16.1 encodes our exact Roofline, precision-scaling, and `GQA` Tensor-Parallel replication equations into a deterministic capacity planner that computes ridge batch thresholds, maximum non-preempting sequence concurrency, and theoretical single-stream token throughput across `BF16`, `FP8`, weight-only `W8A16`/`W4A16`, and Blackwell `NVFP4` regimes.

### Listing 16.1 — Precision- and Tensor-Parallel-Aware Roofline and KV-Cache Capacity Planner

```python
# Listing 16.1: Precision- and Tensor-Parallel-aware Roofline and KV-cache capacity planner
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

    effective_tflops = (
        compute_tflops
        if compute_tflops is not None
        else gpu.tflops_bf16 * (2.0 if weight_bytes == 1.0 else 1.0)
    )
    ridge_point = (effective_tflops * 1e12) / (gpu.hbm_bw_gbs * 1e9)
    # Linear GEMM intensity I(M) ~ (2 * M) / weight_bytes crosses ridge_point at M* active tokens:
    ridge_batch_tokens = 0.5 * weight_bytes * ridge_point

    allocatable_bytes = gpu.vram_gib * (1024**3) * tp_gpus * vram_cap
    weight_footprint = arch.params_b * 1e9 * weight_bytes
    workspace_bytes = workspace_gib_per_gpu * (1024**3) * tp_gpus
    kv_budget_bytes = max(0.0, allocatable_bytes - weight_footprint - workspace_bytes)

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
    assert env["ridge_flops_per_byte"] == 590.4 and env["max_concurrent_seqs"] == 14

    b200 = Accelerator("Blackwell-B200", vram_gib=192.0, tflops_bf16=2250.0, hbm_bw_gbs=8000.0)
    env_fp4 = calculate_serving_envelope(
        llama70b, b200, tp_gpus=1, seq_len=32768, weight_bytes=0.5625, kv_bytes=1.0, compute_tflops=9000.0
    )
    assert env_fp4["ridge_flops_per_byte"] == 1125.0 and env_fp4["ridge_batch_tokens"] == 316.4
```

> **Production Postmortem — Prefill Interference Spiking Streaming TPOT Latency by 15x:** An enterprise coding assistant served `Llama-3-70B` (`FP8`) on co-located `TP = 4` H100 nodes without prefill disaggregation or output-length admission reservations. During morning peak traffic, bursts of $48\text{k}$-token repository-context prompts entered the continuous batcher alongside $90$ active streaming completions, many emitting $6\text{k}$-token `<think>` reasoning traces. Two compounding failures fired simultaneously: monolithic $48\text{k}$ prefill passes monopolized Tensor Cores for $380\text{ ms}$ at a time, freezing every in-flight decode stream (`p99 TPOT` spiked $15\times$ from $28\text{ ms}$ to $420\text{ ms}$), while growing reasoning traces exhausted physical `PagedAttention` blocks mid-generation, triggering preemption evictions and full-sequence recomputation thrashing. Enabling $1024$-token chunked prefill immediately bounded co-located `TPOT` jitter below $45\text{ ms}$, and splitting the cluster into dedicated `RadixAttention` Prefill nodes streaming KV blocks over RDMA to admission-controlled Decode nodes restored `p99 TPOT` to $24\text{ ms}$ at $2.1\times$ higher sustained throughput.

## Key Engineering Takeaways

1. **Let the Hardware Ridge Point Govern Optimization:** Prompt prefill (`TTFT`) is compute-bound ($\mathcal{I} \gg \mathcal{I}_{\mathrm{ridge}}$) and scales with `FlashAttention` and low-bit Tensor-Core `TFLOP/s`; low-batch decode (`TPOT`) is strictly HBM-bandwidth-bound ($\mathcal{I} \ll \mathcal{I}_{\mathrm{ridge}}$) and improves only by shrinking weight/KV bytes (`FP8`, `AWQ`, `NVFP4`, `GQA`/`MLA`) or raising effective tokens processed per weight read (`PagedAttention` batching, `EAGLE-3`/`MTP`).
2. **Never Exceed $n_{kv}$ with Naive Tensor Parallelism:** Sharding an $n_{kv} = 8$ `GQA` model at `TP = 16` silently duplicates every KV block $2\times$ across HBM; scale beyond `TP = 8` using `DP-Attention` paired with `EP` or independent replicas.
3. **Disaggregate Prefill from Decode for Strict Tail SLOs:** Separate high-`TP` compute-saturated prefill pools (backed by `RadixAttention` prefix trees) from batch-optimized decode pools linked by layer-pipelined RDMA KV streaming.
4. **Match Quantization Format to Silicon Generation:** Deploy `FP8` (`W8A8KV8`) or `AWQ` (`W4A16`) on Hopper GPUs, microscaled `NVFP4` (`W4A4`) with production-matched calibration on Blackwell clusters, and `GGUF` K-quants on unified-memory edge devices.

Chapters 12 through 16 have assembled the complete anatomy of a foundation model—its attention and state-space internals, pretraining data and 5D parallelism, verifiable-reward alignment, non-parametric retrieval grounding, and Roofline-bounded serving physics. Part V now elevates this inference engine from a stateless single-pass predictor into a closed-loop **autonomous agent** capable of planning, executing tools, coordinating subagents, and defending its execution boundary in live software environments.

## Exercises

**Exercise 16.1 (Exact FP8 versus NVFP4 Roofline Ridge Points and Critical Decode Batch Size):** An NVIDIA Blackwell accelerator delivers $P_{\mathrm{FP8}} = 4{,}500\text{ TFLOP/s}$ in `FP8` ($w_{\mathrm{bytes}} = 1.0\text{ byte/weight}$) and $P_{\mathrm{NVFP4}} = 9{,}000\text{ TFLOP/s}$ in `NVFP4` (effective $w_{\mathrm{bytes}} = 0.5625\text{ bytes/weight}$ at $4.5\text{ bits/element}$ including $16$-element `FP8` block scales), coupled to $\mathrm{BW}_{\mathrm{HBM}} = 8.0\text{ TB/s}$ ($8{,}000\text{ GB/s}$) of HBM3e bandwidth. Compute the hardware ridge point $\mathcal{I}_{\mathrm{ridge}}$ for both precisions, and solve for the critical active token count $M^*$ at which a wide linear projection ($d \gg M$, $\mathcal{I}(M) \approx 2 M / w_{\mathrm{bytes}}$) transitions from HBM-bandwidth-bound to Tensor-Core-compute-bound in each format. Explain why migrating from `FP8` to `NVFP4` roughly doubles throughput across *both* memory-bound and compute-bound regimes while leaving $M^*$ nearly invariant.

**Exercise 16.2 (GQA KV-Cache Replication Trap Under Wide Tensor Parallelism):** Consider serving `Llama-3-70B` ($70.6\text{B}$ parameters, $N_{\mathrm{layers}} = 80$, $n_{kv} = 8$, $d_h = 128$) at sequence length $L = 32{,}768$ using `FP8` weights ($1.0\text{ byte}$) and `FP8` KV cache ($1.0\text{ byte}$) across $16$ H100-80GB GPUs (`vram_cap = 0.90`, `workspace_gib_per_gpu = 2.0`). Using Listing 16.1's exact formulas, calculate the KV replication factor $r_{\mathrm{KV}}$, cluster-wide KV GiB per sequence, and maximum concurrent sequences $B_{\max}$ for a single `TP = 16` deployment (`DP = 1`). Compare total fleet concurrency against partitioning the exact same $16$ GPUs into **two independent `TP = 8` replicas** (`DP = 2, TP = 8`).

**Exercise 16.3 (Speculative Decoding Expected Speedup and High-Batch Roofline Cutoff):** Suppose a target LLM requires wall-clock latency $T_{\mathrm{target}}(1)$ for a single-token decode pass, while an `EAGLE-3` hidden-state drafter costs fractional latency $c = T_{\mathrm{draft}} / T_{\mathrm{target}}(1) = 0.04$ per draft step across $\gamma = 4$ speculative tokens. With independent per-step acceptance rate $\alpha = 0.80$, expected tokens generated per verification cycle obey $\mathbb{E}[\tau] = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$. Assuming low-batch parallel verification satisfies $T_{\mathrm{target}}(\gamma + 1) \approx T_{\mathrm{target}}(1)$, calculate $\mathbb{E}[\tau]$ and the net wall-clock speedup factor $\frac{\mathbb{E}[\tau]}{1 + \gamma c}$. Finally, compute the maximum live batch size $B$ on an H100 `FP8` node ($M^* \approx 295.2$ tokens) before $B(\gamma + 1) > M^*$ pushes target verification into the compute-bound Roofline plateau.
