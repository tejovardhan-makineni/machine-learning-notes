# Chapter 15: Retrieval-Augmented Generation — Dense Indexing, Hybrid Fusion, ColPali, and Agentic Search

Six weeks after an industrial hardware manufacturer launched an internal knowledge assistant backed by a single-vector dense database, two escalations halted the rollout within the same afternoon. On the factory floor, field technicians querying the thermal shutdown threshold for controller board `SKU-8841-RevB` received an authoritative 95 °C specification drawn silently from the superseded `SKU-8841-RevA` datasheet; inside the dense embedding manifold, the two alphanumeric part identifiers projected within $0.004$ cosine distance of one another, washing out the single-character revision boundary that determined whether a cabinet tripped safely at 82 °C or overheated. Two hours later, an audit log flagged a graver breach: a contractor asking about regional bonus accrual milestones received a cited excerpt from a restricted executive compensation memo. The engineering team had implemented permissions by fetching the global top-20 vector neighbors first and filtering unauthorized chunks afterward—and had placed an unkeyed semantic response cache in front of the generator, serving a cached executive query directly across role boundaries.

Both failures stem from conflating smooth semantic similarity with exact enterprise information retrieval. Pretraining and post-training alignment (Chapters 13 and 14) compress world regularities into billions of floating-point parameters (**parametric memory**), yet parametric storage remains fundamentally lossy on tail identifiers, frozen at its training cutoff, incapable of citing byte-level provenance, and structurally unsafe for enforcing per-user Access Control Lists (ACLs) across shared weights. **Retrieval-Augmented Generation (RAG)** couples a language model's reasoning core to an external, dynamically mutated index (**non-parametric memory**), approximating the target conditional distribution by marginalizing or conditioning over the top-$k$ retrieved evidence set $\mathcal{R}_k(q)$:

$$
p(y \mid q) \approx p_\theta\!\left(y \;\middle|\; q,\, \mathcal{R}_k(q)\right)
$$

Engineering a production retrieval stack requires knowing when non-parametric indexing dominates long-context prompting and parameter-efficient fine-tuning, how modern dense, sparse, late-interaction, visual-patch, and graph representations trade off recall against RAM footprint, and why deterministic rank fusion and pre-retrieval ACL predicates form non-negotiable invariants.

## 15.1 Parametric versus Non-Parametric Memory

When adapting a foundation model to proprietary enterprise corpora, architects choose among—or compose—three distinct mechanisms: **Hybrid RAG**, **Long-Context Prompting** across $128\text{k}\text{--}1\text{M}$ token windows (Chapter 12), and **Fine-Tuning** via `SFT` or `LoRA` (Chapter 14). Treating fine-tuning as a factual database substitute is one of the costliest anti-patterns in applied AI: gradient updates over low-rank adapters shift stylistic priors, domain syntax, and schema formatting effectively, yet interpolate catastrophically over volatile entity attributes, cannot execute instantaneous right-to-be-forgotten deletions, and hallucinate plausible citations when queried outside high-frequency training support. Conversely, stuffing an entire bounded codebase or contract packet directly into a $200\text{k}$-token context window eliminates chunking pipelines altogether, but incurs linear $O(L)$ prefill compute and Key-Value (KV) memory overhead on every uncached query (Chapter 16) while suffering middle-context attention dilution as distractor ratio climbs.

| Systems Dimension | Hybrid RAG (Non-Parametric Index) | Long-Context Stuffing ($128\text{k}\text{--}1\text{M}$) | Fine-Tuning (`SFT` / `LoRA`, Chapter 14) |
| :--- | :--- | :--- | :--- |
| **Knowledge Freshness** | **Sub-second** (streaming upsert and tombstone deletion) | **Immediate** per request (zero index build latency) | **Static** (requires dataset rebuild, training run, and eval) |
| **Corpus Scale Ceiling** | Millions to billions of chunks (terabytes across RAM/NVMe) | Single context window $L \in [10^5, 10^6]$ ($\sim 300\text{--}2{,}000$ pages) | Compresses behavioral priors; **unreliable** for exact recall |
| **Query Cost & Latency (`TTFT`)** | **Low & $O(\log N)$** ($5\text{--}25\text{ ms}$ search + $2\text{k}\text{--}8\text{k}$ prompt tokens) | **High** ($O(L)$ prefill FLOPs and KV cache unless prefix-cached) | **Lowest** runtime token overhead (zero retrieved context tokens) |
| **Citations & Verifiability** | **Exact** (document IDs, section headers, span provenance) | Verifiable in-window, but degrades under middle-context dilution | **None** (opaque weight interpolation; fabricates citations) |
| **Multi-Tenant ACL Isolation** | **Deterministic** via pre-filtered metadata predicates in ANN and lexical `BM25` term-frequency indexes (Section 15.4) | Enforced per request by caller assembling permitted files | **Unsafe** (shared weights cannot isolate per-user read rights) |
| **Ideal Production Role** | Dynamic enterprise corpora, legal/clinical grounding, code search | Holistic analysis of *one* bounded repository, contract set, or book | Teaching output schemas, domain syntax, tone, and tool workflows |

Mature production architectures compose all three layers cleanly: post-training alignment teaches the model *how* to invoke search tools and synthesize strict inline citations, hybrid retrieval supplies *which* ACL-authorized facts apply at sub-second freshness, and long-context prefix windows hold expanded parent sections once candidate documents are isolated.

## 15.2 Dense Bi-Encoders, Matryoshka Prefixes, Cross-Encoders, and ColBERT

Transforming text and multimodal documents into searchable geometric spaces exposes a fundamental tension between **offline indexability** and **fine-grained token interaction**.

**Bi-encoders (dual encoders)** map a query $q$ and document $d$ independently onto the unit hypersphere $\mathbb{S}^{d-1}$ via $\mathbf{u} = E_q(q)$ and $\mathbf{v} = E_d(d)$, scoring relevance by inner product $s(q, d) = \mathbf{u}^\top \mathbf{v}$. Because document vectors $\mathbf{v}_1, \dots, \mathbf{v}_N$ do not depend on the incoming query, the entire corpus can be embedded offline and queried in milliseconds. Training high-discrimination bi-encoders (`BGE-M3`, `E5`, `NV-Embed`, `Qwen3-Embedding`) requires going well beyond naive in-batch contrastive InfoNCE (Chapter 10): random in-batch documents are so topically distant that gradients vanish early. State-of-the-art pipelines iteratively mine **hard negatives** $d^-$—passages ranked inside the top $50$ by sparse lexical `BM25` keyword scoring (Section 15.4) or an earlier checkpoint that fail to answer $q$—and distill soft relevance margins from a Cross-Encoder teacher via `Margin-MSE` or Kullback-Leibler divergence so unlabeled positives inside mined pools are not falsely repelled.

Storing full $1024$- or $4096$-dimensional `FP16` vectors across hundreds of millions of chunks still strains memory budgets. **Matryoshka Representation Learning (MRL)** solves this by applying the contrastive InfoNCE objective simultaneously across nested vector prefixes $\mathcal{M} = \{64, 128, 256, 512, 1024\}$:

$$
\mathcal{L}_{\mathrm{MRL}} = \sum_{m \in \mathcal{M}} w_m \,\mathcal{L}_{\mathrm{InfoNCE}}\!\left(\mathrm{norm}(\mathbf{u}_{1:m}),\, \mathrm{norm}(\mathbf{v}_{1:m})\right)
$$

Explicitly supervising truncated slices forces coarse semantic structure into the leading coordinates while packing fine distinctions into trailing dimensions. A serving engine can therefore hold $128$-dimensional or $1$-bit binary-quantized MRL prefixes entirely in RAM to retrieve an oversampled candidate pool in sub-millisecond time, then fetch exact $1024$-dimensional vectors from NVMe storage to rescore the top few hundred hits without running a second neural encoder.

Single-vector compression nevertheless creates an information bottleneck: squashing a $400$-token engineering specification into one point on $\mathbb{S}^{d-1}$ blurs token-level negations, numeric tolerances, and multi-attribute bindings. **Cross-encoders** eliminate this bottleneck by concatenating `[CLS] q [SEP] d [SEP]` and running full bidirectional self-attention across all $N_{\mathrm{layers}}$ Transformer blocks into a scalar relevance head. Because every query token attends directly to every document token, cross-encoders set the accuracy ceiling for semantic ranking—yet require $K$ full Transformer forward passes per query, restricting them to **Stage-2 reranking** over the top $K \in [50, 150]$ fused candidates.

**Late interaction (`ColBERT`)** bridges bi-encoder speed and cross-encoder granularity by retaining $L_2$-normalized *token-level* embedding matrices $\mathbf{E}_q \in \mathbb{R}^{L_q \times 128}$ and $\mathbf{E}_d \in \mathbb{R}^{L_d \times 128}$ (compressed to $1\text{--}2$ bits per coordinate via residual centroid quantization) and scoring via the sum of maximum token similarities (`MaxSim`):

$$
S_{\mathrm{ColBERT}}(q, d) = \sum_{i=1}^{L_q} \max_{j=1}^{L_d} \mathbf{E}_{q, i}^\top \mathbf{E}_{d, j}
$$

Because $\mathbf{E}_d$ remains strictly independent of $q$, documents are pre-indexed offline inside centroid-pruned `PLAID` inverted lists, delivering near-cross-encoder precision on fine-grained entity attributes at sub-tens-of-milliseconds latency.

## 15.3 Approximate Nearest Neighbor Indexing and Multimodal Paradigms

Once corpus cardinality exceeds $N \approx 10^5$ chunks, exact exhaustive k-nearest-neighbor scan ($O(N d)$ memory reads per query) breaches interactive latency budgets. Production vector engines trade $1\%\text{--}3\%$ recall against dramatic sub-linear speedups or RAM compression through **Approximate Nearest Neighbor (ANN)** data structures:

| ANN Index Type | Underlying Data Structure | Search Complexity | RAM Footprint ($10\text{M} \times 1024\text{-D}$) | Recall / Latency Trade-off & Production Sweet Spot |
| :--- | :--- | :--- | :--- | :--- |
| **Flat (Exact)** | Contiguous `FP32` / `FP16` matrix | $O(N d)$ linear scan | $\sim 41\text{ GB}$ (`FP32`) / $20.5\text{ GB}$ (`FP16`) | $100\%$ exact recall; ideal for $N \le 100\text{k}$ or GPU batch scans |
| **HNSW** | Hierarchical Navigable Small-World skip-graph (degree `M`) | $O(\log N)$ greedy beam (`efSearch`) | $\sim 48\text{--}56\text{ GB}$ (vectors + adjacency lists) | **Lowest latency** ($1\text{--}4\text{ ms}$ at $98\%+$ `Recall@10`); high RAM & costly deletes |
| **IVF-PQ** | `nlist` Voronoi coarse centroids (`nprobe`) + $m$-subspace Product Quantization | $O\!\left(\mathrm{nprobe} \cdot \frac{N}{\mathrm{nlist}} \cdot m\right)$ LUT adds | **$\sim 0.65\text{--}1.3\text{ GB}$** ($32\times\text{--}64\times$ compression) | Extreme RAM savings; pair with $3\times$ oversampling + disk rescore to recover recall |
| **DiskANN (`Vamana`)** | Single-layer SSD-resident pruned graph + RAM PQ routing vectors | $O(\log N)$ NVMe beam reads ($4\text{--}8\text{ ms}$) | $\sim 1.5\text{ GB}$ RAM + $50\text{ GB}$ NVMe SSD | Billion-vector deployments at $10\times$ lower DRAM cost than `HNSW` |

Four architectural extensions push enterprise retrieval well beyond flat single-vector text chunks:

**Learned Sparse Retrieval (`SPLADE` and `BGE-M3` Sparse)** projects contextual Transformer hidden states $\mathbf{h}_t$ onto the lexical vocabulary space $V$ using log-saturated max-pooling, $w_v(x) = \max_{t \in x} \ln\!\left(1 + \mathrm{ReLU}(\mathbf{h}_t \mathbf{W}_v + b_v)\right)$, regularized by an $L_1$/FLOPs sparsity penalty. The resulting high-dimensional sparse vector automatically expands domain synonyms and down-weights boilerplate stopwords while executing inside classical `Block-Max WAND` inverted postings lists.

**End-to-End Visual Patch Retrieval (`ColPali` and `ColQwen`)** eliminates the most fragile stage of enterprise document ingestion: PDF parsing. Real-world engineering schematics, multi-column SEC filings, and clinical lab reports fail inside brittle OCR engines, reading-order heuristics, and merged-cell table parsers long before text chunking begins. `ColPali` renders each PDF page directly as an image, passes it through a Vision-Language Model (`PaliGemma` or `Qwen2.5-VL`) to emit $N_{\mathrm{patches}} \approx 1024$ compact $128$-dimensional patch embeddings (quantized to `INT8` or binary), and scores natural-language queries via late-interaction `MaxSim`, $\sum_{i=1}^{L_q} \max_{j=1}^{N_{\mathrm{patches}}} \mathbf{E}_{q,i}^\top \mathbf{E}_{\mathrm{page},j}$. The top-ranked page images are then fed directly to a multimodal generator (Chapter 21), preserving charts, spatial layout, and visual typography end-to-end.

**Graph-Augmented RAG (`GraphRAG` and `LightRAG`) versus Iterative Agentic Search** addresses global corpus sensemaking. Standard top-$k$ chunk retrieval excels at localized needle-in-a-haystack queries but fails on corpus-wide aggregation (*"What systemic supplier failure patterns recur across all 10,000 quality audit logs?"*). `GraphRAG` uses LLMs during indexing to extract `(entity, relation, entity)` knowledge graphs, partitions hierarchical **Leiden communities**, and pre-computes community summaries for map-reduce query synthesis (`LightRAG` lowers latency by traversing dual entity-and-topic subgraph neighborhoods). While `GraphRAG` wins decisively on thematic corpus-wide synthesis, it incurs a **$10\times\text{--}50\times$ LLM indexing token overhead** and heavier incremental update mechanics than hybrid lexical-dense indices. Conversely, for multi-hop investigative queries over codebases or structured documents, **iterative agentic search** (Part V) supersedes static one-shot `HyDE` (**Hypothetical Document Embeddings**, which embed an LLM-drafted synthetic answer passage for dense lookup; Section 15.4) drafts: a tool-using reasoning model interleaves exact lexical and AST probes (`ripgrep`, SQL filters, metadata predicates) with hybrid vector queries across $2\text{--}5$ closed-loop refinement turns, inspecting intermediate hits and reformulating queries until verifying complete evidence coverage.

## 15.4 Hybrid Lexical-Dense Fusion, Contextual Retrieval, and Evaluation

Returning to our opening failure on `SKU-8841-RevB`, dense bi-encoders capture conceptual paraphrases (`"thermal cutoff"` $\leftrightarrow$ `"over-temperature trip"`) yet compress away exact character tokens on rare SKUs, error codes (`ECONNRESET`), and statutory citations (`26 U.S.C. 174`). Classical **Okapi BM25** provides the exact complementary inductive bias, scoring lexical term frequency $f(t, d)$ with non-linear saturation $k_1 \in [1.2, 1.5]$, document-length normalization $b \approx 0.75$ relative to corpus average length $\mathrm{avgdl}$, and query-term saturation $k_3$:

$$
\mathrm{BM25}(q, d) = \sum_{t \in \mathrm{unique}(q)} \mathrm{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1\!\left(1 - b + b \frac{|d|}{\mathrm{avgdl}}\right)} \cdot \frac{(k_3 + 1)\,f(t, q)}{k_3 + f(t, q)}, \qquad \mathrm{IDF}(t) = \ln\!\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)
$$

Blending raw BM25 and dense cosine scores linearly via $\alpha s_{\mathrm{dense}} + (1 - \alpha) s_{\mathrm{BM25}}$ is notoriously brittle: BM25 scores are unbounded ($[0, 50+]$) and shift violently with query length, whereas normalized dense inner products cluster tightly inside $[0.65, 0.90]$. **Reciprocal Rank Fusion (RRF)** bypasses score-scale calibration entirely by fusing any family of ranked retrieval runs $R = \{r_{\mathrm{BM25}}, r_{\mathrm{dense}}\}$ using strictly $1$-based rank positions $\mathrm{rank}_r(d) \in \{1, 2, \dots\}$ and damping constant $k = 60$:

$$
\mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60
$$

The constant $k = 60$ prevents a spurious Rank-1 outlier in a single retriever from overwhelming consensus evidence ranked near the top across both lexical and semantic indices.

```mermaid
flowchart LR
    Q["User Query + Verified Principal ACLs"] --> QT["Query Rewrite / Agentic Decomposition"]
    QT --> BM25["Inverted BM25 / SPLADE (ACL Pre-Filtered -> Top 100)"]
    QT --> HNSW["Dense HNSW / MRL / ColPali (ACL Pre-Filtered -> Top 100)"]
    BM25 --> RRF["Reciprocal Rank Fusion (k = 60 -> Top 75)"]
    HNSW --> RRF
    RRF --> RERANK["Cross-Encoder Reranker (Top 75 -> Top 6-10)"]
    RERANK --> PROMPT["Provenance-Tagged Context -> Grounded LLM / Agent"]
```

Upstream document preparation governs the ceiling of this pipeline. **Structure-aware chunking** splits documents along AST or DOM boundaries—preserving Markdown tables with repeated headers and intact `tree-sitter` function definitions at $256\text{--}512$ tokens with $10\%\text{--}15\%$ intra-section overlap—rather than slicing blindly every $512$ characters. Even clean structural chunks lose global context when detached from their parent hierarchy (a passage stating *"Halve the maximum threshold above 2,000 meters altitude"* omits which device it governs). **Contextual Retrieval** prepends a concise $50$-token document-and-section context header to every chunk *prior* to both BM25 indexing and dense embedding, restoring entity grounding and cutting retrieval failure rates by $35\%\text{--}50\%$. At query time, conversational query rewriting resolves multi-turn pronouns before search, while any zero-shot `HyDE` hypothetical embedding is always fused in parallel with raw-query BM25 so hallucinated draft phrasing cannot mask exact user keywords.

To optimize each stage scientifically, RAG evaluation separates **deterministic ranking metrics** from **claim-level generation faithfulness**. Against human- or mined-golden graded relevance judgments $\mathrm{rel}_i \in \{0, 1, 2, 3\}$ over deduplicated document IDs, `Recall@k` measures the fraction of relevant documents captured in the top $k$, `MRR` averages the reciprocal rank of the first relevant hit, and **Normalized Discounted Cumulative Gain (`NDCG@k`)** scores full graded ordering under logarithmic position decay:

$$
\mathrm{DCG}@k = \sum_{i=1}^{k} \frac{2^{\mathrm{rel}_i} - 1}{\log_2(i + 1)}, \qquad \mathrm{NDCG}@k = \frac{\mathrm{DCG}@k}{\mathrm{IDCG}@k} \in [0, 1]
$$

where $\mathrm{IDCG}@k$ is the ideal $\mathrm{DCG}@k$ obtained by sorting all relevant corpus documents in descending relevance order. Downstream generation is then audited across **Context Precision** (signal-to-noise of injected passages), **Faithfulness** (fraction of atomic generated claims strictly entailed by $\mathcal{R}_k(q)$ rather than ungrounded parametric recall), and **Answer Relevance**.

### Worked Numerical Example 15.1 — Reciprocal Rank Fusion ($k = 60$) and Graded NDCG@3

Trace the opening technician query $q =$ `"SKU-8841-RevB thermal shutdown threshold"` against six candidate documents with golden relevance grades $\mathrm{rel}(d_{\mathrm{spec}}) = 3$ (the exact `RevB` datasheet), $\mathrm{rel}(d_{\mathrm{bulletin}}) = 2$ (a field service note describing `RevB` `"over-temperature cutoff"` without the phrase `"thermal shutdown"`), $\mathrm{rel}(d_{\mathrm{guide}}) = 1$ (general series thermal guide), and $\mathrm{rel} = 0$ for $d_{\mathrm{revA}}$ (obsolete `RevA` spec), $d_{\mathrm{faq}}$, and $d_{\mathrm{other}}$.

- **Ideal `IDCG@3`**: Sorting true grades $(3, 2, 1)$ gives $\mathrm{IDCG}@3 = \frac{2^3 - 1}{\log_2 2} + \frac{2^2 - 1}{\log_2 3} + \frac{2^1 - 1}{\log_2 4} = \frac{7}{1} + \frac{3}{1.58496} + \frac{1}{2} = 7.0000 + 1.8928 + 0.5000 = \mathbf{9.3928}$.
- **Standalone BM25 Top-5** $[d_{\mathrm{spec}}, d_{\mathrm{revA}}, d_{\mathrm{faq}}, d_{\mathrm{bulletin}}, d_{\mathrm{guide}}]$: Exact SKU matching nails $d_{\mathrm{spec}}$ at Rank 1, but lexical mismatch pushes $d_{\mathrm{bulletin}}$ out of the top 3 to Rank 4. Thus $\mathrm{DCG}@3_{\mathrm{BM25}} = 7.0000 + 0 + 0 = 7.0000$, yielding $\mathrm{NDCG}@3_{\mathrm{BM25}} = 7.0000 / 9.3928 = \mathbf{0.7453}$.
- **Standalone Dense Top-5** $[d_{\mathrm{bulletin}}, d_{\mathrm{guide}}, d_{\mathrm{spec}}, d_{\mathrm{revA}}, d_{\mathrm{other}}]$: Semantic matching surfaces $d_{\mathrm{bulletin}}$ (Rank 1) and $d_{\mathrm{guide}}$ (Rank 2) but buries the exact `RevB` datasheet at Rank 3. Thus $\mathrm{DCG}@3_{\mathrm{dense}} = \frac{3}{1} + \frac{1}{1.58496} + \frac{7}{2} = 3.0000 + 0.6309 + 3.5000 = 7.1309$, yielding $\mathrm{NDCG}@3_{\mathrm{dense}} = 7.1309 / 9.3928 = \mathbf{0.7592}$.
- **Reciprocal Rank Fusion ($k = 60$)**: Evaluating $\mathrm{RRF}(d) = \frac{1}{60 + r_{\mathrm{BM25}}} + \frac{1}{60 + r_{\mathrm{dense}}}$ across all candidates yields strictly ordered scores:
  - $\mathrm{RRF}(d_{\mathrm{spec}}) = \frac{1}{61} + \frac{1}{63} = 0.016393 + 0.015873 = \mathbf{0.032266}$ (Fused Rank 1, $\mathrm{rel} = 3$)
  - $\mathrm{RRF}(d_{\mathrm{bulletin}}) = \frac{1}{64} + \frac{1}{61} = 0.015625 + 0.016393 = \mathbf{0.032018}$ (Fused Rank 2, $\mathrm{rel} = 2$)
  - $\mathrm{RRF}(d_{\mathrm{revA}}) = \frac{1}{62} + \frac{1}{64} = 0.016129 + 0.015625 = \mathbf{0.031754}$ (Fused Rank 3, $\mathrm{rel} = 0$)
  - $\mathrm{RRF}(d_{\mathrm{guide}}) = \frac{1}{65} + \frac{1}{62} = 0.015385 + 0.016129 = \mathbf{0.031514}$ (Fused Rank 4, $\mathrm{rel} = 1$)
  - Single-run hits $d_{\mathrm{faq}}$ ($1/63 = 0.015873$) and $d_{\mathrm{other}}$ ($1/65 = 0.015385$) trail far behind.

Without tuning a single weight parameter, RRF places both critical `RevB` documents at Ranks 1 and 2, lifting $\mathrm{DCG}@3_{\mathrm{RRF}} = 7.0000 + 1.8928 + 0 = 8.8928$ and $\mathrm{NDCG}@3_{\mathrm{RRF}} = 8.8928 / 9.3928 = \mathbf{0.9468}$—nearly twenty points higher than either standalone retriever. Passing the RRF top-4 to a Stage-2 Cross-Encoder then demotes the `RevA` distractor below $d_{\mathrm{guide}}$, reaching $\mathrm{NDCG}@3 = \mathbf{1.0000}$.

## 15.5 Reference Implementation: ACL-Pre-Filtered BM25, RRF, and Evaluation

Listing 15.1 implements an inverted-index `OkapiBM25` engine that enforces principal ACL predicates *inside* posting-list traversal prior to top-$k$ truncation, paired with weighted `reciprocal_rank_fusion` and a deduplicating `evaluate_retrieval_at_k` harness that prevents multi-chunk hits from inflating `Recall@k` or `NDCG@k` past unity.

### Listing 15.1 — ACL-Pre-Filtered Okapi BM25, Reciprocal Rank Fusion, and Deduplicated NDCG@k

```python
# Listing 15.1: ACL-pre-filtered inverted-index Okapi BM25, Reciprocal Rank Fusion, and deduplicated NDCG@k
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import math

TokenList = list[str]
RankedRun = Sequence[str]
ScoredPair = tuple[str, float]


class OkapiBM25:
    """ACL-aware inverted-index Okapi BM25 retriever with query-term saturation pairing with dense HNSW + RRF."""

    def __init__(
        self,
        corpus: dict[str, TokenList],
        k1: float = 1.5,
        b: float = 0.75,
        k3: float = 8.0,
    ) -> None:
        self.k1, self.b, self.k3 = k1, b, k3
        self.doc_lens: dict[str, int] = {}
        self.postings: dict[str, list[tuple[str, int]]] = defaultdict(list)

        for doc_id, tokens in corpus.items():
            self.doc_lens[doc_id] = len(tokens)
            for term, freq in Counter(tokens).items():
                self.postings[term].append((doc_id, freq))

        n_docs = max(1, len(corpus))
        self.avgdl = sum(self.doc_lens.values()) / n_docs
        self.dl_norm = {
            doc_id: self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
            for doc_id, dl in self.doc_lens.items()
        }
        self.idf = {
            term: math.log(1.0 + (n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def search(
        self,
        query_tokens: Sequence[str],
        allowed_ids: set[str] | None = None,
        top_k: int = 50,
    ) -> list[str]:
        if top_k <= 0 or not query_tokens:
            return []
        scores: dict[str, float] = defaultdict(float)
        for term, q_freq in Counter(query_tokens).items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            q_weight = ((self.k3 + 1.0) * q_freq) / (self.k3 + q_freq) if self.k3 > 0.0 else 1.0
            for doc_id, tf in plist:
                if allowed_ids is not None and doc_id not in allowed_ids:
                    continue  # Pre-filter ACLs strictly prior to top-k selection
                tf_norm = (tf * (self.k1 + 1.0)) / (tf + self.dl_norm[doc_id])
                scores[doc_id] += idf * tf_norm * q_weight

        scored = [(doc_id, s) for doc_id, s in scores.items() if s > 0.0]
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
    """Compute Recall@k, Reciprocal Rank (RR@k), and graded NDCG@k over deduplicated ranked hits."""
    relevant_set = {doc_id for doc_id, rel in graded_qrels.items() if rel > 0.0}
    if k <= 0 or not relevant_set:
        return {"recall@k": 0.0, "rr@k": 0.0, "ndcg@k": 0.0}

    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    recall = sum(1 for doc_id in top_k if doc_id in relevant_set) / len(relevant_set)
    rr = next((1.0 / (idx + 1) for idx, doc_id in enumerate(top_k) if doc_id in relevant_set), 0.0)

    def _dcg(rels: Sequence[float]) -> float:
        return sum((2.0**r - 1.0) / math.log2(i + 2) for i, r in enumerate(rels[:k]))

    actual_dcg = _dcg([graded_qrels.get(doc_id, 0.0) for doc_id in top_k])
    ideal_dcg = _dcg(sorted((r for r in graded_qrels.values() if r > 0.0), reverse=True))
    return {"recall@k": recall, "rr@k": rr, "ndcg@k": 0.0 if ideal_dcg == 0.0 else actual_dcg / ideal_dcg}


if __name__ == "__main__":
    bm25_run = ["d_spec", "d_revA", "d_faq", "d_bulletin", "d_guide"]
    dense_run = ["d_bulletin", "d_guide", "d_spec", "d_revA", "d_other"]
    qrels = {"d_spec": 3.0, "d_bulletin": 2.0, "d_guide": 1.0}
    fused = [doc_id for doc_id, _ in reciprocal_rank_fusion([bm25_run, dense_run], k=60)]
    assert round(evaluate_retrieval_at_k(fused, qrels, k=3)["ndcg@k"], 4) == 0.9468
```

> **Production Postmortem — Post-Retrieval ACL Filtering Starving Top-k Recall:** A multi-tenant enterprise SaaS platform indexed $12\text{ million}$ workspace documents inside a single global `HNSW` graph. To enforce permissions, the service fetched the global unfiltered `top_k = 20` vector neighbors and discarded chunks whose ACL metadata excluded the caller. For smaller tenants owning $0.5\%$ of the index, all $20$ global neighbors belonged to larger tenants on $90.4\%$ of queries ($0.995^{20} \approx 0.9046$), returning zero context and triggering rampant parametric hallucinations. Worse, an upstream semantic cache keyed solely on normalized query embeddings leaked restricted answers whenever a low-privilege user paraphrased an executive's recent query, while routine embedder checkpoint upgrades (`v1` to `v2`) silently rotated query vectors out of alignment with stored document vectors without raising a single HTTP error. The remediation enforced three permanent invariants: **predicate-aware pre-filtering** inside both HNSW beam traversal and BM25 postings lists, **cryptographic cache keys** scoped to `(tenant_id, acl_principals_sha256, query_hash)`, and **immutable index manifests** pinning `(embedder_id, dimension, prefix_template)` with atomic blue-green re-indexing.

## Key Engineering Takeaways

1. **Separate Behavioral Alignment from Factual State:** Use fine-tuning (`LoRA` / `RLVR`) to teach schemas, domain syntax, and citation discipline, while storing mutable, provenance-backed, ACL-governed facts in non-parametric hybrid indices.
2. **Fuse Orthogonal Lexical and Semantic Signals via RRF:** Pair exact lexical or learned-sparse postings (`BM25` / `SPLADE`) with Matryoshka dense or visual-patch (`ColPali`) retrievers under parameter-free Reciprocal Rank Fusion ($k = 60$), reserving Cross-Encoders for Stage-2 reranking over the top $50\text{--}150$ candidates.
3. **Match Retrieval Topology to Query Scope:** Deploy Contextual Retrieval headers on structure-aware chunks for localized grounding, `GraphRAG` / `LightRAG` when corpus-wide thematic aggregation justifies $10\times\text{--}50\times$ indexing cost, and closed-loop iterative agentic search for multi-hop technical investigations.
4. **Enforce Pre-Retrieval ACLs and Deduplicated Metrics:** Evaluate retrieval (`Recall@k`, `MRR`, `NDCG@k`) over deduplicated document IDs separately from claim-level generation faithfulness, and push tenant/role predicates directly into index traversal and cache keys.

Assembling six to ten reranked, provenance-tagged passages solves factual grounding, yet injecting thousands of retrieved context tokens into every request immediately shifts the engineering bottleneck to silicon: how GPU High-Bandwidth Memory, Tensor Cores, KV-cache paging, and low-bit quantization govern the physical latency and unit economics of LLM serving in Chapter 16.

## Exercises

**Exercise 15.1 (Two-Stage Matryoshka and Binary Rescoring Memory and Latency Sizing):** An enterprise search cluster indexes $N = 20 \times 10^6$ passages using a $d = 1024$ Matryoshka (`MRL`) bi-encoder. Compare the in-RAM vector footprint (in both decimal GB and binary GiB) of (a) storing full $1024$-dimensional `FP16` vectors in DRAM versus (b) holding only binary-quantized $1$-bit leading prefixes of length $m = 256$ bits per passage in DRAM while keeping full $1024$-dimensional `FP16` vectors on NVMe SSD. If Stage-1 binary Hamming scan selects the top $K_1 = 400$ candidates for exact `FP16` rescoring from SSD at $80\;\mu\text{s}$ per random $2\text{ KiB}$ page read across $32$ parallel NVMe I/O queues, compute the DRAM compression factor and total Stage-2 SSD rescore wall-clock latency.

**Exercise 15.2 (Post-Filter Starvation Probability and Oversampling Depth):** In a shared multi-tenant HNSW index, a caller's ACL principal authorizes access to a fraction $\rho = 0.02$ ($2\%$) of stored chunks, distributed independently of global semantic similarity on broad domain queries. Under the post-filtering anti-pattern that fetches the global top $K_0 = 25$ neighbors and filters afterward, compute the exact probability $(1 - \rho)^{K_0}$ that the caller receives zero authorized chunks. Then determine the minimum oversampling depth $K_0$ needed to yield at least $k = 5$ authorized candidates (a) in expectation ($\mathbb{E}[X] \ge 5$) and (b) with at least $95\%$ probability under $X \sim \mathrm{Binomial}(K_0, \rho)$, explaining why predicate-aware graph pre-filtering eliminates this starvation regime.

**Exercise 15.3 (ColPali Visual Patch Footprint versus PLAID Residual Quantization):** A regulatory litigation archive contains $500{,}000$ complex multi-column PDF pages. `ColPali` encodes every page image into $N_{\mathrm{patches}} = 1024$ visual patch vectors of dimension $d_p = 128$. Calculate the raw `FP16` storage footprint in binary GiB. Next, compute the compressed index footprint in GiB under $2$-bit `PLAID` residual centroid quantization—where each patch stores one $16$-bit coarse centroid identifier ($2\text{ bytes}$) plus $128 \times 2\text{ bits} = 32\text{ bytes}$ of quantized residual codes ($34\text{ bytes/patch}$ total, excluding the negligible shared $2^{16}$-centroid codebook)—and report the exact compression ratio.
