# Part VI: GenAI Production Systems & Multimodal Frontiers

Training or fine-tuning a capable model solves less than half of the production engineering problem.
Operating generative and predictive AI at enterprise scale requires mastering three tightly coupled disciplines:

- **Hardware-aware inference systems**:
  GPU roofline limits, virtualized KV-cache paging, lossless speculative decoding, and sub-byte weight/activation quantization.
- **Beyond-text generative architectures**:
  Rectified flow matching, Diffusion Transformers (`DiT`), vision-language-action models, and spatiotemporal world simulators.
- **Continuous production operations**:
  Dual-plane point-in-time Feature Stores, statistical drift detection, distributed OpenTelemetry span tracing, and Responsible AI governance.

---

## 1. The Production Inference & Operations Triangle

Every production AI deployment navigates a fundamental three-way systems trade-off among **Interactive Latency**, **Cluster Throughput (Unit Economics)**, and **Model Quality & Operational Safety**:

```mermaid
flowchart LR
    Latency["Interactive Latency (TTFT, TPOT & p99 Tail SLOs)"] <-->|"Batch Size B & Chunked Prefill"| Throughput["Cluster Throughput (tok/s/GPU & USD / 1M Tokens)"]
    Throughput <-->|"FP8 / AWQ Quantization & KV Compression"| Quality["Model Fidelity, Groundedness & Safety"]
    Quality <-->|"Verifiers, Guardrails & Test-Time Compute"| Latency
```

| Operational Vertex | Governing Engineering Metrics | Hardware / Algorithmic Bottleneck | Pareto-Improving Systems Levers |
| :--- | :--- | :--- | :--- |
| **1. Interactive Latency** | **TTFT** (Time To First Token, $\text{ms}$), **TPOT** (Time Per Output Token, $\text{ms/tok}$), end-to-end `p95`/`p99` | Prefill Tensor-Core FLOP/s (`TTFT`); HBM bandwidth streaming weights + KV cache per step (`TPOT`) | Radix/prefix KV caching, lossless speculative decoding, tensor parallelism (`TP`), prefill-decode disaggregation |
| **2. Cluster Throughput & Cost** | Total `tok/s/GPU`, max concurrent sequences, **USD per $1\text{M}$ tokens**, Model Bandwidth Utilization (`MBU`) | KV-cache VRAM ceiling capping batch size $B$; static padding and memory fragmentation waste | **PagedAttention**, continuous iteration-level batching, chunked prefill, `FP8` / `INT4` weight & KV quantization |
| **3. Quality, Safety & Governance** | Task `pass^k`, perplexity / KL divergence $\Delta D_{\mathrm{KL}}$, drift **PSI**, guardrail block precision | Emergent activation outlier channels, online/offline feature skew, silent covariate or concept drift | Activation-aware quantization (**AWQ** / SmoothQuant), point-in-time Feature Stores, canary gates, PSI/MMD alerts |

### Shifting vs. Sliding Along the Pareto Frontier

- **Sliding along a fixed curve**:
  Increasing live decode batch size $B$ raises arithmetic intensity and `tok/s/GPU` (cutting cost per million tokens),
  but directly degrades per-user `TPOT` once Tensor Cores or HBM memory queues saturate.
- **Pushing the frontier outward**:
  Combining **Group-Query Attention (GQA) + PagedAttention + Radix Prefix Caching + `FP8` Quantization** simultaneously lowers `TTFT`,
  halves HBM decode byte traffic, triples concurrent batch capacity, and preserves $>99.5\%$ baseline task accuracy.

---

## 2. Part VI Chapter Roadmap

1. **[Chapter 6.1 — Inference Optimization, KV-Cache Systems & Quantization](./01-inference-optimization-kv-cache-and-quantization.md)**
   Derives the LLM **Hardware Roofline Model** proving why prefill is compute-bound while autoregressive decode is HBM-bandwidth-bound.
   Works through exact **KV-cache sizing equations** (Llama-3-8B vs. 70B MHA vs. GQA at $32\text{k}$ and $128\text{k}$ context),
   **PagedAttention**, continuous batching, chunked prefill, RadixAttention, **Speculative Decoding**,
   and **FP8 / SmoothQuant / GPTQ / AWQ / GGUF** quantization alongside a serving stack comparison (`vLLM`, `SGLang`, `TensorRT-LLM`, `llama.cpp`).
2. **[Chapter 6.2 — Diffusion, Flow Matching, Multimodal & World Models](./02-diffusion-flow-matching-multimodal-and-world-models.md)**
   Unifies **DDPM/DDIM** score-based diffusion with straight-line **Flow Matching & Rectified Flows**,
   **Diffusion Transformers (DiT)** (`adaLN-Zero`), **Classifier-Free Guidance (CFG)**, and ControlNet spatial adapters.
   Compares late-fusion VLMs (`SigLIP` + projector + LLM) against native early-fusion any-to-any multimodal models,
   OCR-free document parsing, GUI computer-use agents, and 3D spatiotemporal **Video & Action-Conditioned World Models** (causal VAEs vs. JEPA).
3. **[Chapter 6.3 — MLOps, LLMOps, Drift Monitoring & Governance](./03-mlops-llmops-drift-monitoring-and-governance.md)**
   Architects end-to-end production ML/LLM lifecycles:
   dual-plane **Feature Stores** with point-in-time joins eliminating training-serving skew,
   safe rollout patterns (Shadow, Canary, Blue-Green, Interleaving, Bandits),
   drift mathematics (**Population Stability Index — PSI**, Two-Sample KS, embedding **MMD**),
   OpenTelemetry **LLMOps tracing**, and Responsible AI governance & incident response checklists.

---

## 3. Companion Hands-On Notebooks

Run and benchmark the full implementations accompanying Part VI (`37`–`38`, `42`, `45`–`51`) in the [companion notebooks repository](https://github.com/tejovardhan-makineni/mlearning/tree/main/notebooks):

| Notebook | Core Engineering Lab Topic | Companion Chapter |
| :--- | :--- | :--- |
| **Notebook `37`** | GPU roofline profiling, KV-cache memory sizing, PagedAttention block tables, and prefix caching | [Chapter 6.1](./01-inference-optimization-kv-cache-and-quantization.md) |
| **Notebook `38`** | Post-training quantization (`FP8`, `SmoothQuant`, `GPTQ`, `AWQ`, `GGUF`) and perplexity/latency benchmarks | [Chapter 6.1](./01-inference-optimization-kv-cache-and-quantization.md) |
| **Notebook `42`** | Lossless speculative decoding, continuous batching schedulers, and `vLLM` / `SGLang` serving throughput | [Chapter 6.1](./01-inference-optimization-kv-cache-and-quantization.md) |
| **Notebook `45`** | DDPM forward/reverse Markov chains, score matching, and deterministic DDIM ODE sampling | [Chapter 6.2](./02-diffusion-flow-matching-multimodal-and-world-models.md) |
| **Notebook `46`** | Optimal-Transport Flow Matching, Rectified Flows, DiT `adaLN-Zero` blocks, and Classifier-Free Guidance | [Chapter 6.2](./02-diffusion-flow-matching-multimodal-and-world-models.md) |
| **Notebook `47`** | Vision-Language Models (`ViT`/`SigLIP` + projector), OCR-free document parsing, and GUI grounding | [Chapter 6.2](./02-diffusion-flow-matching-multimodal-and-world-models.md) |
| **Notebook `48`** | 3D spatiotemporal causal VAEs, temporal video attention, and action-conditioned world models (JEPA) | [Chapter 6.2](./02-diffusion-flow-matching-multimodal-and-world-models.md) |
| **Notebook `49`** | Dual-plane Feature Stores, point-in-time `AS OF` joins, and Shadow / Canary / Interleaving rollouts | [Chapter 6.3](./03-mlops-llmops-drift-monitoring-and-governance.md) |
| **Notebook `50`** | Covariate & concept drift monitors: quantile PSI, two-sample KS, and RBF-kernel embedding MMD | [Chapter 6.3](./03-mlops-llmops-drift-monitoring-and-governance.md) |
| **Notebook `51`** | OpenTelemetry LLMOps span tracing, CI regression eval gates, PII redaction, and Model Cards | [Chapter 6.3](./03-mlops-llmops-drift-monitoring-and-governance.md) |

---

## 4. Production Readiness Quick Gates

- **Inference Capacity Sized**:
  Worst-case concurrent KV-cache budget + model weights fit inside $90\%$ physical GPU HBM without block-preemption thrashing.
- **Canary & Drift Monitors Armed**:
  Progressive rollout wired to automated rollback on `p99 TTFT/TPOT` breach, structured-schema failure surge, or `PSI > 0.25`.
- **Governance & Audit Verified**:
  Streaming PII redaction active before trace persistence, subgroup fairness slices signed off, and kill-switch fallback tested.

---

**Previous:** [Part V: Agentic AI & Autonomous Systems](../05-agentic-ai-systems/README.md) | **Part Index:** [Handbook Home](../index.md) | **Next:** [Chapter 6.1: Inference Optimization, KV-Cache & Quantization](./01-inference-optimization-kv-cache-and-quantization.md) | **Next Part:** [Part VII: Engineering Reference & Playbooks](../07-reference/math-and-complexity-cheatsheet.md)
