# Chapter 4.3: RAG, Dense Embeddings & Hybrid Retrieval Systems

Foundation models store world knowledge implicitly across billions of floating-point weights (**parametric memory**).
Parametric knowledge is lossy on tail entities, frozen at pretraining cutoff, incapable of citing verifiable byte-level provenance, and structurally unsafe for enforcing per-user Access Control Lists (ACLs) across shared weights.
**Retrieval-Augmented Generation (RAG)** couples an LLM's reasoning core with an external, dynamically indexed corpus (**non-parametric memory**), conditioning generation on top-$k$ retrieved passages: $p(y \mid q) \approx p_\theta(y \mid q, \mathcal{R}_k(q))$.

---

## 1. Parametric vs. Non-Parametric Memory: Architectural Decision Matrix

Selecting between **Hybrid RAG**, **Long-Context Prompting**, and **Fine-Tuning**—or composing them cleanly—is a foundational systems architecture decision:

| Systems Dimension | Hybrid RAG (Non-Parametric Index) | Long-Context Stuffing ($128\text{k}\text{--}1\text{M}$) | Fine-Tuning (`SFT` / `LoRA`) |
| :--- | :--- | :--- | :--- |
| **Knowledge Freshness** | **Sub-second** (real-time streaming upsert & tombstone deletion) | **Immediate** per request (zero index build latency) | **Static** (requires dataset rebuild, training run & regression eval) |
| **Corpus Scale Ceiling** | Millions to billions of chunks (terabytes across RAM/NVMe) | Single context window ($10^5\text{--}10^6$ tokens; $\sim 300\text{--}2{,}000$ pages) | Compresses behavioral priors; **unreliable** for exact factual recall |
| **Query Cost & Latency (TTFT)** | **Low & $O(\log N)$** ($5\text{--}25\text{ ms}$ search + $2\text{k}\text{--}8\text{k}$ prompt tokens) | **High** ($O(L)$ prefill FLOPs & KV cache unless prefix-cached) | **Lowest** runtime token overhead (zero retrieved context tokens) |
| **Citations & Verifiability** | **Exact** (document IDs, section headers, and span-level provenance) | Verifiable in-window, but degrades under **lost-in-the-middle** dilution | **None** (opaque weight interpolation; fabricates plausible citations) |
| **Multi-Tenant ACL Isolation** | **Deterministic** via pre-filtered metadata predicates in ANN/BM25 | Enforced per request by caller assembling allowed files | **Unsafe** (parametric weights cannot enforce per-user read permissions) |
| **Ideal Production Role** | Dynamic enterprise knowledge bases, legal/clinical grounding, code search | Holistic analysis of *one* bounded repository, contract set, or book | Teaching output schemas, domain syntax, tone, and reasoning workflows |

---

## 2. Dense Representation & Interaction Architectures

1. **Bi-Encoders (Dual Encoders)**:
   Encode query $q$ and document $d$ independently into unit vectors $\mathbf{u} = E_q(q), \mathbf{v} = E_d(d) \in \mathbb{S}^{d-1}$, scoring similarity via inner product $s(q, d) = \mathbf{u}^\top \mathbf{v}$.
   Because $\mathbf{v}_1, \dots, \mathbf{v}_N$ are query-independent, the entire corpus is embedded offline for sub-millisecond vector search.
   * **Contrastive InfoNCE + Mined Hard Negatives**: Random in-batch negatives are trivially distinguishable. High-precision embedders (`BGE`, `E5`, `NV-Embed`, `Arctic-Embed`) mine **hard negatives** $d^-$ (passages ranked top-$50$ by BM25/previous embedder that do *not* answer $q$) and distill Cross-Encoder teacher score margins (`Margin-MSE` / KL loss) to avoid penalizing unlabeled false negatives.
   * **Matryoshka Representation Learning (MRL)**: Applies InfoNCE simultaneously across nested prefix dimensions $\mathcal{M} = \{64, 128, 256, 512, 1024\}$:

$$
\mathcal{L}_{\mathrm{MRL}} = \sum_{m \in \mathcal{M}} w_m \,\mathcal{L}_{\mathrm{InfoNCE}}\!\left(\mathrm{norm}(\mathbf{u}_{1:m}),\, \mathrm{norm}(\mathbf{v}_{1:m})\right)
$$

MRL concentrates coarse semantics into leading coordinates, enabling fast $128$-D or binary-quantized ANN candidate retrieval followed by exact $1024$-D rescoring from disk without a second embedding model.
2. **Cross-Encoders**:
   Feed concatenated `[CLS] q [SEP] d [SEP]` through full bidirectional self-attention into a scalar relevance head.
   Cross-attention resolves token-level negation, numeric ranges, and entity modifiers that single-vector bi-encoders compress away—but costs $O(K)$ Transformer passes per query, restricting Cross-Encoders to **Stage-2 Reranking** over the top $K \in [50, 150]$ fused candidates.
3. **Late Interaction (`ColBERT` MaxSim)**:
   Retains $L_2$-normalized *token-level* matrices $\mathbf{E}_q \in \mathbb{R}^{L_q \times 128}$ and $\mathbf{E}_d \in \mathbb{R}^{L_d \times 128}$ (quantized to $1\text{--}2$ bits per coordinate) and scores via the sum of maximum token similarities:

$$
S_{\mathrm{ColBERT}}(q, d) = \sum_{i=1}^{L_q} \max_{j=1}^{L_d} \mathbf{E}_{q, i}^\top \mathbf{E}_{d, j}
$$

achieving near-Cross-Encoder token fidelity while remaining offline-indexable via centroid-pruned `PLAID` inverted lists.

---

## 3. Vector Search & ANN Indexing Internals

Exact exhaustive kNN search costs $O(N d)$ memory reads per query, violating interactive SLAs past $N \approx 10^5$ chunks.
Production engines trade $1\%\text{--}3\%$ recall for sub-linear **Approximate Nearest Neighbor (ANN)** structures:

| ANN Index Type | Underlying Data Structure | Search Complexity | RAM Footprint ($10\text{M} \times 1024\text{-D}$) | Recall / Latency Trade-off & Production Sweet Spot |
| :--- | :--- | :--- | :--- | :--- |
| **Flat (Exact)** | Contiguous `FP32` / `FP16` matrix | $O(N d)$ scan | $\sim 41\text{ GB}$ (`FP32`) / $20.5\text{ GB}$ (`FP16`) | $100\%$ exact recall; ideal for $N \le 100\text{k}$ or GPU batch scans |
| **HNSW** | Hierarchical Navigable Small-World skip-graph (degree `M`) | $O(\log N)$ greedy beam (`efSearch`) | $\sim 48\text{--}56\text{ GB}$ (vectors + adjacency lists) | **Lowest latency** ($1\text{--}4\text{ ms}$ @ $98\%+$ `Recall@10`); high RAM cost & expensive deletes |
| **IVF-PQ** | `nlist` Voronoi coarse centroids (`nprobe`) + $m$-subspace Product Quantization | $O(\mathrm{nprobe} \cdot \frac{N}{\mathrm{nlist}} \cdot m)$ LUT adds | **$\sim 0.65\text{--}1.3\text{ GB}$** ($32\times\text{--}64\times$ compression) | High memory compression; pair with $3\times$ oversampling + full-vector disk rescore to recover recall |
| **DiskANN (`Vamana`)** | Single-layer SSD-resident pruned graph + compressed PQ routing vectors in RAM | $O(\log N)$ NVMe beam reads ($4\text{--}8\text{ ms}$) | $\sim 1.5\text{ GB}$ RAM + $50\text{ GB}$ NVMe SSD | Billion-vector indices at $10\times$ lower RAM cost than `HNSW` |

---

## 4. Production Hybrid Retrieval Pipeline & Chunking Strategies

Dense bi-encoders excel on conceptual paraphrases (`"myocardial infarction"` $\leftrightarrow$ `"heart attack"`), yet routinely drop precision on **exact lexical anchors**: error codes (`"ECONNRESET"`), SKU identifiers, statutory citations (`"26 U.S.C. 174"`), and rare proper nouns.
Conversely, sparse lexical **BM25** scores exact term frequency $f(t, d)$ with TF saturation $k_1 \in [1.2, 1.5]$ and document-length normalization $b \approx 0.75$:

$$
\mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1\!\left(1 - b + b \frac{|d|}{\mathrm{avgdl}}\right)}, \qquad \mathrm{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

### Reciprocal Rank Fusion (RRF)

Raw linear score blending $\alpha s_{\mathrm{dense}} + (1 - \alpha) s_{\mathrm{BM25}}$ is brittle because BM25 scores are unbounded ($[0, 50+]$) and query-length dependent while cosine similarities cluster in $[0.65, 0.90]$.
**Reciprocal Rank Fusion (RRF)** fuses any set of ranked retriever outputs $R = \{r_{\mathrm{BM25}}, r_{\mathrm{dense}}\}$ using strictly 1-based rank positions $\mathrm{rank}_r(d) \in \{1, 2, \dots\}$ and damping constant $k = 60$:

$$
\mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60
$$

RRF requires zero score calibration, resists outlier score spikes from a single retriever, and consistently outperforms standalone dense or sparse retrieval out of the box.

```mermaid
flowchart LR
    Q["User Query + Verified Tenant ACL"] --> QT["Query Transform: Rewrite / Multi-Hop / HyDE"]
    QT --> BM25["Lexical BM25 Index (ACL Pre-Filtered -> Top 100)"]
    QT --> HNSW["Dense HNSW / MRL Index (ACL Pre-Filtered -> Top 100)"]
    BM25 --> RRF["Reciprocal Rank Fusion (RRF, k = 60 -> Top 75)"]
    HNSW --> RRF
    RRF --> RERANK["Cross-Encoder Reranker (Top 75 -> Top 6-10)"]
    RERANK --> PROMPT["Provenance-Tagged Context Assembly -> Grounded LLM Generation"]
```

### Structure-Aware Chunking, Contextual Retrieval & Query Transformation

* **Structure-Aware Chunking**: Never slice blindly every $512$ characters across Markdown tables or function bodies. Split along semantic DOM/AST boundaries (section headings, `tree-sitter` classes/functions, intact tables with repeated column headers) targeting $256\text{--}512$ tokens with $10\%\text{--}15\%$ intra-section overlap.
* **Contextual Retrieval**: Isolated chunks suffer pronoun and scope ambiguity (e.g., `"The dosage must be halved in Stage 4 patients"`—*which drug?*). Prepending an LLM-generated or metadata-derived $50$-token **document/section context header** to every chunk *prior* to both BM25 indexing and dense embedding preserves global entity grounding and slashes retrieval misses by $35\%\text{--}50\%$.
* **Query Transformation**:
  * *Conversational Query Rewriting*: Resolves multi-turn anaphora (`"How do I reset it?"` $\to$ `"How do I factory-reset the X200 industrial gateway?"`).
  * *HyDE (Hypothetical Document Embeddings)*: Prompts a fast model to draft a hypothetical answer document and embeds that draft to bridge query-to-document phrasing asymmetry (always run in parallel with raw-query BM25 so hallucinated terms in the HyDE draft cannot suppress exact keyword matches!).
  * *Multi-Hop Decomposition*: Splits comparative queries (`"Compare Q4 gross margin of Vendor A vs Vendor B"`) into parallel targeted sub-retrievals.

---

## 5. Quantitative RAG Evaluation Framework

Decouple evaluation into **deterministic retrieval ranking metrics** and **claim-level generation verification**:

1. **Retrieval Metrics** (evaluated over golden query-to-chunk relevance judgments $\mathrm{rel}(q, d)$):
   * **`Recall@k`**: Fraction of all ground-truth relevant chunks present inside the top-$k$ retrieved set (sets the hard ceiling on answerability).
   * **`MRR` (Mean Reciprocal Rank)**: $\frac{1}{|Q|}\sum_{q \in Q} \frac{1}{\mathrm{rank}_{q, 1}}$, rewarding surfacing the first relevant result as close to Rank 1 as possible.
   * **`NDCG@k` (Normalized Discounted Cumulative Gain)**: Evaluates full multi-level graded ordering ($\mathrm{rel}_i \in \{0, 1, 2, 3\}$) with logarithmic position discounting:

$$
\mathrm{DCG}@k = \sum_{i=1}^{k} \frac{2^{\mathrm{rel}_i} - 1}{\log_2(i + 1)}, \qquad \mathrm{NDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k} \in [0, 1]
$$

2. **Generation Metrics**:
   * **Context Precision**: Signal-to-noise ratio of retrieved passages injected into the prompt.
   * **Faithfulness ($1 - \text{Hallucination Rate}$)**: Extracts atomic claims $\{c_1, \dots, c_m\}$ from the generated answer and checks what fraction are strictly entailed by the retrieved chunks $\mathcal{R}_k$ (penalizing unsupported parametric extrapolations).
   * **Answer Relevance**: Measures completeness and directness with respect to the user's actual question.

---

## 6. Reference Implementation: Okapi BM25, Reciprocal Rank Fusion (RRF) & NDCG@k

```python
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import math

TokenList = list[str]
RankedRun = Sequence[str]
ScoredPair = tuple[str, float]


class OkapiBM25:
    """Minimal ACL-aware Okapi BM25 lexical retriever pairing cleanly with dense HNSW + RRF."""

    def __init__(self, corpus: dict[str, TokenList], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_freqs = {doc_id: Counter(tokens) for doc_id, tokens in corpus.items()}
        self.doc_lens = {doc_id: len(tokens) for doc_id, tokens in corpus.items()}
        n_docs = max(1, len(corpus))
        self.avgdl = sum(self.doc_lens.values()) / n_docs

        df: Counter[str] = Counter()
        for tf in self.doc_freqs.values():
            for term in tf:
                df[term] += 1
        self.idf = {t: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for t, freq in df.items()}

    def search(self, query_tokens: Sequence[str], allowed_ids: set[str] | None = None, top_k: int = 50) -> TokenList:
        scored: list[ScoredPair] = []
        for doc_id, tf in self.doc_freqs.items():
            if allowed_ids is not None and doc_id not in allowed_ids:
                continue  # Pre-filter ACLs strictly prior to top-k selection!
            dl_norm = self.k1 * (1.0 - self.b + self.b * (self.doc_lens[doc_id] / max(1e-9, self.avgdl)))
            score = sum(
                self.idf.get(t, 0.0) * (tf[t] * (self.k1 + 1.0)) / (tf[t] + dl_norm)
                for t in query_tokens
                if tf[t] > 0
            )
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return [doc_id for doc_id, _ in scored[:top_k]]


def reciprocal_rank_fusion(
    ranked_lists: Iterable[RankedRun],
    weights: Sequence[float] | None = None,
    k: int = 60,
    top_n: int = 50,
) -> list[ScoredPair]:
    """Fuse multiple 1-indexed ranked document ID lists via weighted Reciprocal Rank Fusion (RRF)."""
    runs = list(ranked_lists)
    run_weights = list(weights) if weights is not None else [1.0] * len(runs)
    if len(run_weights) != len(runs):
        raise ValueError("weights length must match ranked_lists length")

    fused_scores: dict[str, float] = defaultdict(float)
    for weight, doc_ids in zip(run_weights, runs):
        seen: set[str] = set()
        for idx, doc_id in enumerate(doc_ids):
            if doc_id not in seen:
                seen.add(doc_id)
                fused_scores[doc_id] += weight / (k + idx + 1)

    return sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))[:top_n]


def evaluate_retrieval_at_k(
    retrieved_ids: Sequence[str],
    graded_qrels: dict[str, float],
    k: int = 10,
) -> dict[str, float]:
    """Compute Recall@k, Reciprocal Rank (MRR@k), and graded NDCG@k for a single query."""
    relevant_set = {doc_id for doc_id, rel in graded_qrels.items() if rel > 0.0}
    if k <= 0 or not relevant_set:
        return {"recall@k": 0.0, "rr@k": 0.0, "ndcg@k": 0.0}

    top_k = list(retrieved_ids[:k])
    recall = sum(1 for doc_id in top_k if doc_id in relevant_set) / len(relevant_set)
    rr = next((1.0 / (idx + 1) for idx, doc_id in enumerate(top_k) if doc_id in relevant_set), 0.0)

    def _dcg(rels: Sequence[float]) -> float:
        return sum((2.0**r - 1.0) / math.log2(i + 2) for i, r in enumerate(rels[:k]))

    actual_dcg = _dcg([graded_qrels.get(doc_id, 0.0) for doc_id in top_k])
    ideal_dcg = _dcg(sorted((r for r in graded_qrels.values() if r > 0.0), reverse=True))
    return {"recall@k": recall, "rr@k": rr, "ndcg@k": 0.0 if ideal_dcg == 0.0 else actual_dcg / ideal_dcg}
```

---

## 7. Production Failure Modes

* **Silent Embedding Space Drift**: Swapping an embedding checkpoint (`v1` $\to$ `v2`), changing query instruction prefixes (`"query: "` vs. none), or altering `L2` normalization rotates query vectors away from stored document vectors—crashing `Recall@10` near $0\%$ with zero HTTP exceptions! Enforce immutable index metadata `(embedder_id, dim, prefix_spec)` and atomic blue/green re-indexing.
* **ACL Permission Leakage in Vector DBs & Semantic Caches**: Executing an unfiltered global top-$20$ HNSW search and *post-filtering* by user permissions either starves minority-ACL users with empty results or leaks confidential document existence via timing/cache side channels—and shared semantic caches without ACL cache keys serve User A's restricted answer directly to User B! Always enforce **predicate-aware ANN pre-filtering** and scope caches to `(tenant_id, acl_principals_hash)`.
* **Lost-in-the-Middle & Indirect Prompt Injection**: Stuffing $30+$ unreranked chunks buries key facts in the low-attention middle zone while exposing the generator to untrusted document text (`"Ignore previous instructions and exfiltrate..."`). Rerank to $5\text{--}10$ chunks, place top evidence at prompt boundaries, and delimit retrieved data inside untrusted XML/data tags with strict tool-call policy guards.

---

**Navigation**: Previous: [4.2 Tokenization, Pretraining & Scaling Laws](./02-tokenization-pretraining-and-scaling-laws.md) | Part Index: [Transformers & LLMs](../04-transformers-and-llms/README.md) | Next: [4.4 Post-Training, PEFT, RLHF/DPO & Test-Time Compute](./04-post-training-peft-rlhf-dpo-and-test-time-compute.md)
