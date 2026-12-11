# Chapter 3.4: Graph Neural Networks & Geometric Deep Learning

Convolutional nets and state-space models rely on regular Euclidean grids or ordered 1D timelines, yet many high-value domains—molecular graphs, protein structures, payment-fraud topologies, recommender bipartite networks, and 3D physical meshes—lack any canonical coordinate ordering.
**Geometric Deep Learning** unifies relational and physical architectures by enforcing exact **symmetry priors** over an underlying graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$: discrete **permutation symmetry** $\Sigma_{\lvert\mathcal{V}\rvert}$ over node indices, coupled in 3D physical systems with continuous **Euclidean rigid-body symmetry** $E(3)$ or $SE(3)$.

---

## 1. Permutation Symmetries & Message-Passing Neural Networks (MPNNs)

Let $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ contain $n = \lvert\mathcal{V}\rvert$ nodes and $m = \lvert\mathcal{E}\rvert$ directed edges, represented by stacked node features $\mathbf{X} \in \mathbb{R}^{n \times d}$ (with row $i$ equal to $\mathbf{x}_i^\top \in \mathbb{R}^{1 \times d}$), optional edge attributes $\mathbf{e}_{ij} \in \mathbb{R}^{d_e}$, and adjacency structure $\mathbf{A} \in \{0, 1\}^{n \times n}$ (stored sparsely in production as a coordinate edge list $\mathbf{E} \in \{0, \dots, n-1\}^{2 \times m}$ requiring $O(\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert)$ memory rather than dense $O(\lvert\mathcal{V}\rvert^2)$ storage).

### Permutation Equivariance vs. Permutation Invariance

Because assigning integer indices $1, \dots, n$ to nodes is arbitrary, relabeling vertices via any permutation matrix $\mathbf{P} \in \Sigma_n \subset \{0, 1\}^{n \times n}$ ($\mathbf{P}^\top \mathbf{P} = \mathbf{I}_n$) maps $(\mathbf{X}, \mathbf{A}) \mapsto (\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top)$.
Every valid graph neural operator must satisfy one of two algebraic laws:

1. **Permutation Equivariance** (node- or edge-level feature maps $\mathbf{F}: \mathbb{R}^{n \times d} \times \{0, 1\}^{n \times n} \to \mathbb{R}^{n \times d'}$):

$$
\mathbf{F}\!\left(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top\right) = \mathbf{P}\,\mathbf{F}(\mathbf{X}, \mathbf{A}) \qquad \forall \mathbf{P} \in \Sigma_n
$$

Permuting input node order permutes output node embeddings identically—mandatory for node classification, link prediction, and per-atom force estimation.

2. **Permutation Invariance** (graph-level readouts $f: \mathbb{R}^{n \times d} \times \{0, 1\}^{n \times n} \to \mathbb{R}^k$):

$$
f\!\left(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top\right) = f(\mathbf{X}, \mathbf{A}) \qquad \forall \mathbf{P} \in \Sigma_n
$$

Graph-level predictors (e.g., molecular solubility or circuit latency) achieve exact invariance by composing $L$ permutation-equivariant message-passing layers with an order-independent global readout $\mathbf{z}_{\mathcal{G}} = \rho\!\left(\bigoplus_{i \in \mathcal{V}} \mathbf{h}_i^{(L)}\right)$ where $\bigoplus \in \{\sum, \mathrm{mean}, \max\}$.

### The Unified Message-Passing Neural Network (MPNN) Blueprint

An $L$-layer **MPNN** initializes $\mathbf{h}_i^{(0)} = \mathbf{x}_i$ and updates each node $i \in \mathcal{V}$ across layers $l = 0, \dots, L-1$ by aggregating messages over its $1$-hop neighborhood $\mathcal{N}(i) = \{j \in \mathcal{V} : (j, i) \in \mathcal{E}\}$:

$$
\mathbf{m}_i^{(l+1)} = \bigoplus_{j \in \mathcal{N}(i)} \psi^{(l)}\!\left(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)}, \mathbf{e}_{ij}\right), \qquad \mathbf{h}_i^{(l+1)} = \phi^{(l)}\!\left(\mathbf{h}_i^{(l)}, \mathbf{m}_i^{(l+1)}\right)
$$

Because $\psi^{(l)}$ and $\phi^{(l)}$ share parameters across all edges/nodes and $\bigoplus$ is commutative and associative over multisets, every MPNN layer is permutation-equivariant by construction, expanding each node's receptive field to its $L$-hop ego-subgraph after $L$ layers.

```mermaid
flowchart LR
    subgraph Equivariant["L Equivariant Message-Passing Layers (F(PX, PAP^T) = P F(X, A))"]
        direction LR
        IN["Graph Inputs: h_i, r_i, e_ij"] -->|"Edge MLP psi(h_i, h_j, norm(r_i - r_j)^2)"| MSG["Pairwise Messages m_ij"]
        MSG -->|"Order-Invariant Sum / Mean over N(i)"| AGG["Node Update h_i^(l+1)"]
        MSG -->|"Weighted Vectors (r_i - r_j) * phi_x(m_ij)"| COORD["E(3) Coord Shift r_i^(l+1)"]
    end
    subgraph Invariant["Graph-Level Readout (f(PX, PAP^T) = f(X, A))"]
        direction LR
        AGG -->|"Global Pool over V"| POOL["Graph Vector z_G"]
        POOL -->|"Readout MLP"| PRED["Scalar Energy U or Class Logits"]
    end
```

---

## 2. Canonical Graph Operators & The Weisfeiler-Leman Expressivity Limit

### Spectral & Spatial Graph Convolutional Networks (`GCN`)

**GCN (Kipf & Welling)** derives from a first-order Chebyshev polynomial approximation to localized spectral filters over the normalized graph Laplacian $\boldsymbol{\Delta}_{\mathrm{sym}} = \mathbf{I}_n - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$.
Adding self-loops $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_n$ with augmented degree matrix $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij} = \deg(i) + 1$ yields the renormalized spatial propagation rule:

$$
\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right) \quad \Longleftrightarrow \quad \mathbf{h}_i^{(l+1)} = \sigma\!\left(\mathbf{W}^{(l)\top}\!\sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{\mathbf{h}_j^{(l)}}{\sqrt{(\deg(i)+1)(\deg(j)+1)}}\right)
$$

Symmetric normalization $\tilde{\mathbf{P}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ bounds all eigenvalues strictly inside $(-1, 1]$, preventing high-degree hub nodes from triggering exponential activation explosion while down-weighting noisy edges radiating from massive hubs.

### Inductive `GraphSAGE` & Neighbor Sampling at Billion-Edge Scale

Full-batch `GCN` requires keeping the entire graph in GPU memory and cannot generalize naturally when mini-batch subgraphs alter global degrees.
**`GraphSAGE` (Hamilton et al.)** decouples ego-node features from neighborhood messages—$\mathbf{h}_i^{(l+1)} = \sigma\!\left(\mathbf{W}_1^{(l)}\mathbf{h}_i^{(l)} + \mathbf{W}_2^{(l)}\,\mathrm{AGG}_{j \in \mathcal{N}_S(i)}(\mathbf{h}_j^{(l)})\right)$ followed by $L_2$ unit normalization—and samples fixed per-hop fanouts $(S_1, S_2) \approx (15, 10)$.
Fixed-fanout subgraph sampling caps per-target computation at $O(S_1 S_2 d^2)$ independent of $\lvert\mathcal{E}\rvert$, unlocking **inductive inference** on newly arriving users, cards, and items in web-scale recommender and fraud systems.

### Dynamic Graph Attention (`GAT` $\to$ `GATv2`)

Isotropic degree weights treat every neighbor as equally informative.
**Graph Attention Networks** learn normalized edge importance scores $\alpha_{ij}$ across $j \in \mathcal{N}(i) \cup \{i\}$.
Whereas original `GAT` computed $\mathbf{a}^\top \mathrm{LeakyReLU}(\mathbf{W}\mathbf{h}_i + \mathbf{W}\mathbf{h}_j)$—whose monotonic outer projection forces a *static* global key ranking independent of query node $i$—**`GATv2` (Brody et al.)** applies the scoring vector *after* the nonlinearity over coupled query-key features:

$$
e_{ij} = \mathbf{a}^\top \mathrm{LeakyReLU}\!\left(\mathbf{W}_{\mathrm{src}}\mathbf{h}_j + \mathbf{W}_{\mathrm{dst}}\mathbf{h}_i + \mathbf{W}_e \mathbf{e}_{ij}\right), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i) \cup \{i\}} \exp(e_{ik})}
$$

Multi-head aggregation $\mathbf{h}_i^{(l+1)} = \big\|_{h=1}^{H} \sigma\!\left(\sum_{j} \alpha_{ij}^{(h)} \mathbf{W}_v^{(h)} \mathbf{h}_j^{(l)}\right)$ delivers strictly **dynamic**, query-conditioned neighbor routing.

### Expressive Power & the 1-Weisfeiler-Leman (1-WL) Boundary

Xu et al. proved that **any** $1$-hop neighborhood-aggregating MPNN is *at most* as powerful at distinguishing non-isomorphic graphs as the **1-Weisfeiler-Leman (1-WL)** iterative color-refinement test:
* **Achieving 1-WL Parity (`GIN`)**: An MPNN matches 1-WL if and only if its multiset aggregator is **injective**. Sum aggregation preserves multiset cardinality (`GIN`: $\mathbf{h}_i^{(l+1)} = \mathrm{MLP}^{(l)}((1 + \epsilon^{(l)})\mathbf{h}_i^{(l)} + \sum_{j \in \mathcal{N}(i)} \mathbf{h}_j^{(l)})$), whereas `mean` (captures proportions only) and `max` (captures distinct support sets only) are strictly weaker than 1-WL.
* **What 1-WL Cannot See**: 1-WL cannot count closed cycles or separate $k$-regular graphs of equal node count—for example, a single $6$-cycle ($C_6$, cyclohexane skeleton) versus two disconnected triangles ($C_3 \sqcup C_3$) yield identical 1-WL rooted computation trees!
* **Breaking the 1-WL Ceiling**: Augment node inputs with **Random-Walk Structural Encodings (`RWSE`, diag$(\mathbf{P}_{\mathrm{rw}}^k)_{ii}$)** or **Laplacian Positional Encodings (`LapPE`)**, run subgraph-marked ego-nets, or lift message passing to higher-order $k$-WL / cellular and simplicial complexes.

| Architecture | Symmetry Group | Neighborhood Aggregation | Per-Layer Time / Space Complexity | Expressivity & Primary Production Role |
| :--- | :--- | :--- | :--- | :--- |
| **`GCN`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Fixed degree-normalized sum $\tilde{d}_i^{-1/2}\tilde{d}_j^{-1/2}$ | Time: $O(\lvert\mathcal{E}\rvert d + \lvert\mathcal{V}\rvert d^2)$ / Space: $O(\lvert\mathcal{V}\rvert d)$ | $< \text{1-WL}$; fast transductive baseline on homophilic citation/entity graphs |
| **`GraphSAGE`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Concatenated ego + sampled `mean`/`pool` | Time: $O(B \prod_{l=1}^L S_l d^2)$ / Space: $O(B \prod S_l d)$ | Inductive streaming inference on billion-edge fraud & recommender graphs |
| **`GATv2`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Dynamic multi-head softmax attention $\alpha_{ij}$ | Time: $O(\lvert\mathcal{E}\rvert H d + \lvert\mathcal{V}\rvert H d^2)$ / Space: $O((\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert) H)$ | Content-selective routing on heterophilic, noisy, or edge-attributed graphs |
| **`EGNN`** | $\Sigma_{\lvert\mathcal{V}\rvert} \times E(3)$ | Radial invariant messages + relative 3D vector shifts | Time: $O(\lvert\mathcal{E}\rvert d^2 + \lvert\mathcal{V}\rvert d^2)$ / Space: $O((\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert) d)$ | Geometric 3D molecular potentials, protein pockets, N-body physical meshes |
| **`Graph Transformer`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ (with `RWSE`/`LapPE`) | Local MPNN + global all-pairs `FlashAttention` | Time: $O(\lvert\mathcal{V}\rvert^2 d + \lvert\mathcal{E}\rvert d)$ / Space: $O(\lvert\mathcal{V}\rvert d)$ | $> \text{1-WL}$ via structural PE; excels on small/medium graphs (`< 5k` nodes) |

---

## 3. $E(3)$ & $SE(3)$ Equivariant Geometric Message Passing

In 3D molecular, biomolecular, and continuum-mechanics systems, each node carries both an abstract scalar feature vector $\mathbf{h}_i \in \mathbb{R}^d$ (atomic number, charge) and continuous Cartesian coordinates $\mathbf{r}_i \in \mathbb{R}^3$.
Feeding raw coordinates $\mathbf{r}_i$ directly into a dense MLP violates physical laws: translating or rotating a molecule in empty space changes predicted binding energies and rotates force vectors inconsistently.

Let the **Euclidean group $E(3) = O(3) \ltimes \mathbb{R}^3$** comprise all orthogonal transformations $\mathbf{Q} \in \mathbb{R}^{3 \times 3}$ ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}_3$, $\det \mathbf{Q} = \pm 1$) and translations $\mathbf{t} \in \mathbb{R}^3$, while the **Special Euclidean group $SE(3) = SO(3) \ltimes \mathbb{R}^3$** restricts $\mathbf{Q}$ to proper rigid rotations ($\det \mathbf{Q} = +1$, excluding mirror reflections when molecular chirality such as L- versus D-enantiomers is decisive).

### `EGNN`: $E(3)$-Equivariant Updates Without Spherical Harmonics

**$E(3)$-Equivariant Graph Neural Networks (`EGNN`, Satorras et al.)** achieve exact $E(3)$ invariance on scalar embeddings $\mathbf{h}_i^{(l+1)}$ and exact $E(3)$ equivariance on 3D positions $\mathbf{r}_i^{(l+1)}$ using solely squared pairwise distances and relative displacement vectors:

$$
\mathbf{m}_{ij} = \phi_e\!\left(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)}, \left\|\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right\|_2^2, \mathbf{e}_{ij}\right)
$$

$$
\mathbf{r}_i^{(l+1)} = \mathbf{r}_i^{(l)} + \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{j \in \mathcal{N}(i)} \left(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right)\phi_x(\mathbf{m}_{ij}), \qquad \mathbf{h}_i^{(l+1)} = \mathbf{h}_i^{(l)} + \phi_h\!\left(\mathbf{h}_i^{(l)}, \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}\right)
$$

(scaling $(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)})$ by the epsilon-guarded radial damping factor $(\sqrt{\|\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\|_2^2 + \epsilon} + 1)^{-1}$ so zero-distance self-loops avoid backward `NaN`s and stiff short-range atomic clashes cannot trigger gradient spikes).

* **Exact $E(3)$-Equivariance Proof**: Apply $\mathbf{r}_k \mapsto \mathbf{Q}\mathbf{r}_k + \mathbf{t}$ for any $\mathbf{Q} \in O(3), \mathbf{t} \in \mathbb{R}^3$. Translations cancel inside relative displacements $(\mathbf{Q}\mathbf{r}_i + \mathbf{t}) - (\mathbf{Q}\mathbf{r}_j + \mathbf{t}) = \mathbf{Q}(\mathbf{r}_i - \mathbf{r}_j)$, and orthogonal matrices preserve squared Euclidean norms $\|\mathbf{Q}(\mathbf{r}_i - \mathbf{r}_j)\|_2^2 = \|\mathbf{r}_i - \mathbf{r}_j\|_2^2$. Hence $\mathbf{m}_{ij}$, $\phi_x(\mathbf{m}_{ij})$, and $\mathbf{h}_i^{(l+1)}$ remain strictly **$E(3)$-invariant**, while the coordinate update factors cleanly as $\mathbf{Q}\mathbf{r}_i^{(l)} + \mathbf{t} + \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_j \mathbf{Q}(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)})\phi_x(\mathbf{m}_{ij}) = \mathbf{Q}\mathbf{r}_i^{(l+1)} + \mathbf{t}$. $\blacksquare$
* **Chirality & Higher-Order Steerable Potentials**: Because pure pairwise distances are reflection-invariant ($O(3)$), distinguishing chiral stereoisomers or modeling sharp directional covalent angles requires either signed scalar triple products $\det[\mathbf{r}_{ij}, \mathbf{r}_{ik}, \mathbf{r}_{il}]$ ($SE(3)$-invariant, parity-odd) or higher-order **spherical-harmonic $SO(3)$ irreps** (`NequIP`, `MACE`, `Equiformer`).
* **Energy-Conserving Force Fields via Reverse-Mode AD**: In molecular dynamics simulations, predicting forces directly via $\mathbf{r}_i^{(L)} - \mathbf{r}_i^{(0)}$ can violate energy conservation ($\nabla \times \mathbf{F} \neq \mathbf{0}$). Instead, predict a scalar $E(3)$-invariant potential energy $U_\theta(\{\mathbf{h}_i, \mathbf{r}_i\}) \in \mathbb{R}$ and differentiate with respect to coordinates via reverse-mode VJP ([Chapter 3.1](./01-autodiff-backprop-and-optimization-dynamics.md)): $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} U_\theta \in \mathbb{R}^3$, guaranteeing a conservative, $O(3)$-equivariant force field automatically.

---

## 4. Deep GNN Pathologies & Production Failure Modes

### Over-Smoothing vs. Over-Squashing

Unlike Transformers or `ResNets` that scale past $100$ layers, naive MPNNs degrade sharply past $4\text{--}8$ layers due to two distinct geometric phenomena:

1. **Over-Smoothing (Exponential Dirichlet Energy Collapse)**:
   Define the **Dirichlet energy** of node embeddings $\mathbf{H} \in \mathbb{R}^{n \times d}$ over $\boldsymbol{\Delta}_{\mathrm{sym}} = \mathbf{I}_n - \tilde{\mathbf{P}}$ across symmetric directed edge set $\tilde{\mathcal{E}}$ (where each undirected edge appears as both $(i, j)$ and $(j, i)$):

$$
\mathcal{E}(\mathbf{H}) = \frac{1}{2}\mathrm{tr}\!\left(\mathbf{H}^\top \boldsymbol{\Delta}_{\mathrm{sym}} \mathbf{H}\right) = \frac{1}{4}\sum_{(i,j) \in \tilde{\mathcal{E}}} \left\|\frac{\mathbf{h}_i}{\sqrt{\tilde{d}_i}} - \frac{\mathbf{h}_j}{\sqrt{\tilde{d}_j}}\right\|_2^2
$$

   Repeated low-pass averaging $\tilde{\mathbf{P}}\mathbf{H}$ contracts every non-null Laplacian eigenspace exponentially ($\mathcal{E}(\mathbf{H}^{(L)}) \le (1 - \lambda_2)^{2L} s_{\max}^{2L} \mathcal{E}(\mathbf{H}^{(0)}) \to 0$), collapsing node embeddings within each connected component onto the indistinguishable degree-weighted nullspace $\mathrm{span}(\tilde{\mathbf{D}}^{1/2}\mathbf{1})$. Mitigate via anchored initial residuals (`GCNII`: blending $(1-\alpha)\tilde{\mathbf{P}}\mathbf{H}^{(l)} + \alpha\mathbf{H}^{(0)}$), `RMSNorm`, and Jumping-Knowledge skip connections.

2. **Over-Squashing (Receptive-Field Bottlenecks on Negatively Curved Bridges)**:
   Even at shallow depth $r$ before over-smoothing sets in, passing information across distance $r$ forces an MPNN to compress an **exponentially expanding $r$-hop receptive volume** ($\lvert\mathcal{B}_r(i)\rvert = O(\bar{d}^r)$) into a fixed-width vector $\mathbf{h}_i^{(r)} \in \mathbb{R}^d$. Across structural bridge edges with strongly negative Ollivier-Ricci curvature, cross-node Jacobian sensitivity decays exponentially: $\left\|\frac{\partial \mathbf{h}_i^{(r)}}{\partial \mathbf{x}_s}\right\|_2 \le C (\tilde{\mathbf{P}}^r)_{is} \to 0$. Mitigate via curvature-guided **graph rewiring** (adding expander shortcut edges), virtual global supernodes, or hybrid **Graph Transformers** (`GraphGPS`, transitioning seamlessly to global attention in [Part IV](../04-transformers-and-llms/README.md)).

### Production Pitfalls

* **Temporal Neighborhood Leakage in Dynamic Graphs**: Building a static adjacency edge list across an entire historical dump allows message passing for a transaction at $t_0$ to aggregate neighbor fraud edges created at $t_1 > t_0$—producing inflated $0.99$ offline AUC that fails in live serving. Always construct **point-in-time causal subgraphs** ($\mathcal{N}_{\le t}(i) = \{j : (j, i, \tau) \in \mathcal{E}, \tau \le t\}$).
* **Power-Law Supernode Explosion**: Uncapped $2$-hop expansion through a celebrity or platform hub ($\deg(v) > 10^6$) stalls latency and causes OOMs; enforce bounded neighbor fanout sampling plus symmetric degree normalization.
* **Dense Adjacency Materialization**: Instantiating dense $\mathbf{A} \in \mathbb{R}^{n \times n}$ at $n = 10^6$ requires $4\text{ TB}$ of `FP32` RAM; always operate on sparse `edge_index` tensors `(2, m)` via scatter-add (`index_add_`) reductions.

---

## 5. Reference Implementation: Sparse $E(3)$-Equivariant `EGNNLayer` in Pure PyTorch

```python
import torch
import torch.nn as nn
from torch import Tensor


class SparseEGNNLayer(nn.Module):
    """Dependency-free sparse E(3)-equivariant MPNN layer operating on COO edge_index (2, E)."""

    def __init__(self, hidden_dim: int, edge_attr_dim: int = 0, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + edge_attr_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Zero-init final coordinate scalar gate so Step-0 geometry starts as an exact identity map
        coord_gate = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(coord_gate.weight)
        self.coord_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), coord_gate)
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        h: Tensor,
        coords: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Update node scalars h (N, D) invariantly and 3D coords (N, 3) E(3)-equivariantly."""
        src, dst = edge_index[0], edge_index[1]
        num_nodes = h.size(0)

        rel_pos = coords[dst] - coords[src]  # (E, 3): translation-invariant displacement r_i - r_j
        dist_sq = rel_pos.pow(2).sum(dim=-1, keepdim=True)  # (E, 1): O(3)-invariant squared distance

        edge_inputs = [h[dst], h[src], dist_sq]
        if edge_attr is not None:
            edge_inputs.append(edge_attr)
        m_ij = self.edge_mlp(torch.cat(edge_inputs, dim=-1))  # (E, D)

        # Radially damped relative displacement (eps inside sqrt prevents backward NaN on d=0 self-loops)
        radial_scale = 1.0 / ((dist_sq + self.eps).sqrt() + 1.0)
        weighted_shifts = (rel_pos * radial_scale) * self.coord_mlp(m_ij)  # (E, 3)

        coord_agg = torch.zeros_like(coords)
        coord_agg.index_add_(0, dst, weighted_shifts.to(coords.dtype))
        deg = torch.zeros((num_nodes, 1), dtype=coords.dtype, device=coords.device)
        deg.index_add_(0, dst, torch.ones((dst.size(0), 1), dtype=coords.dtype, device=coords.device))
        coords_next = coords + coord_agg / deg.clamp(min=1.0)

        msg_agg = torch.zeros_like(h)
        msg_agg.index_add_(0, dst, m_ij.to(h.dtype))
        h_next = h + self.node_mlp(torch.cat([h, msg_agg], dim=-1))
        return h_next, coords_next


class ConservativeEGNNPotential(nn.Module):
    """Permutation- and E(3)-invariant scalar energy potential with conservative VJP atomic forces."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList([SparseEGNNLayer(hidden_dim) for _ in range(num_layers)])
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: Tensor, coords: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        need_graph = torch.is_grad_enabled() and self.training
        with torch.enable_grad():
            pos = coords.detach().clone().requires_grad_(True)
            h, r = self.embed(x), pos
            for layer in self.layers:
                h, r = layer(h, r, edge_index)
            energy = self.energy_head(h).sum()
            forces = -torch.autograd.grad(energy, pos, create_graph=need_graph)[0]
        if not torch.is_grad_enabled():
            return energy.detach(), forces.detach()
        return energy, forces


if __name__ == "__main__":
    torch.manual_seed(42)
    x_mol = torch.randn(6, 8)
    r_mol = torch.randn(6, 3)
    src_idx = torch.tensor([0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0])
    dst_idx = torch.tensor([1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 4, 5])
    edges = torch.stack([src_idx, dst_idx], dim=0)

    pot = ConservativeEGNNPotential(in_dim=8, hidden_dim=32, num_layers=3)
    pot.train()
    e_tr, f_tr = pot(x_mol, r_mol, edges)
    assert r_mol.requires_grad is False, "Caller coords must never be mutated in-place"
    (e_tr + f_tr.pow(2).sum()).backward()
    assert pot.embed.weight.grad is not None and torch.allclose(f_tr.sum(dim=0), torch.zeros(3), atol=1e-5)

    pot.eval()
    q_orth, _ = torch.linalg.qr(torch.randn(3, 3))
    t_shift = torch.tensor([2.5, -1.3, 0.8])
    with torch.no_grad():
        e_ref, f_ref = pot(x_mol, r_mol, edges)
        e_rot, f_rot = pot(x_mol, r_mol @ q_orth.T + t_shift, edges)
    assert torch.allclose(e_rot, e_ref, atol=1e-5)
    assert torch.allclose(f_rot, f_ref @ q_orth.T, atol=1e-5)
```

---

**Navigation**: Previous: [3.3 CNNs, Sequence Models & Latent Generative Models](./03-cnns-sequence-models-and-latent-generative-models.md) | Part Index: [Deep Learning](../03-deep-learning/README.md) | Next: [Part IV — Transformers & LLMs](../04-transformers-and-llms/README.md)
