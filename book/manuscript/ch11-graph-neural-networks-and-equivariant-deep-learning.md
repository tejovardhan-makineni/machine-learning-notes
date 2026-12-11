# Chapter 11: Graph Neural Networks and Geometric Equivariance

Consider two high-stakes engineering problems where grid tensors and one-dimensional token sequences fail outright. First, suppose a financial-crime platform must unmask coordinated money-laundering rings operating across a billion-edge real-time payment network. Accounts possess no natural spatial coordinates and no canonical ordering from $1$ to $n$: serializing vertices into an arbitrary sequence either severs multi-hop cyclic topology or forces a sequence model to expend exponential capacity memorizing up to $n!$ equivalent relabelings of the exact same fraud ring. Second, suppose a computational chemistry pipeline must predict three-dimensional interatomic force vectors $\mathbf{F}_i \in \mathbb{R}^3$ and binding energies $U \in \mathbb{R}$ for candidate drug ligands inside a protein pocket. Feeding raw Cartesian coordinates $(x_i, y_i, z_i)$ into a standard multi-layer perceptron violates Newtonian physics: translating the molecule by two angstroms or rotating the coordinate frame in empty space changes the network's predicted binding energy and fails to rotate its predicted force vectors consistently with the molecule.

**Geometric Deep Learning** resolves both failures from a single unifying principle: every layer must respect the exact algebraic symmetry group of its domain. Over a relational graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, node indices are arbitrary bookkeeping labels, demanding discrete **permutation symmetry** $\Sigma_n$ across all $n = \lvert\mathcal{V}\rvert$ vertices. When those vertices also inhabit three-dimensional physical space—atoms, protein residues, or finite-element continuum meshes—discrete index permutation must compose seamlessly with continuous **Euclidean rigid-body symmetry** $E(3)$ or chiral $SE(3)$. This chapter builds relational and physical graph architectures from first principles, characterizes their fundamental expressive and spectral limits, and implements a dependency-free sparse $E(3)$-equivariant layer in PyTorch.

## 11.1 Permutation Symmetries and the Message-Passing Blueprint

Let a directed or undirected graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ comprise $n = \lvert\mathcal{V}\rvert$ vertices and $m = \lvert\mathcal{E}\rvert$ directed edges, carrying stacked node features $\mathbf{X} \in \mathbb{R}^{n \times d}$ (whose $i$-th row is $\mathbf{x}_i^\top \in \mathbb{R}^{1 \times d}$), optional edge attributes $\mathbf{e}_{ij} \in \mathbb{R}^{d_e}$, and binary adjacency structure $\mathbf{A} \in \{0, 1\}^{n \times n}$. In production systems, $\mathbf{A}$ is never materialized densely: storing an $n \times n$ `FP32` matrix at $n = 10^6$ consumes $4\text{ TB}$ of RAM, whereas a sparse coordinate (`COO`) edge index $\mathbf{E} \in \{0, \dots, n-1\}^{2 \times m}$ scales linearly in $O(\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert)$ memory and streams directly through scatter-add reductions.

Relabeling the vertices of $\mathcal{G}$ corresponds to multiplying by an orthogonal permutation matrix $\mathbf{P} \in \Sigma_n \subset \{0, 1\}^{n \times n}$ ($\mathbf{P}^\top \mathbf{P} = \mathbf{I}_n$), mapping $(\mathbf{X}, \mathbf{A}) \mapsto (\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top)$. Every well-posed neural operator on graphs obeys one of two symmetry contracts depending on its output granularity. Node- and edge-level transformations $\mathbf{F}: \mathbb{R}^{n \times d} \times \{0, 1\}^{n \times n} \to \mathbb{R}^{n \times d'}$ must satisfy **permutation equivariance**, ensuring that permuting input rows permutes output embeddings identically—a strict requirement for account-level fraud scoring, link prediction, and per-atom force estimation:

$$
\mathbf{F}\!\left(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top\right) = \mathbf{P}\,\mathbf{F}(\mathbf{X}, \mathbf{A}) \qquad \forall\, \mathbf{P} \in \Sigma_n
$$

Whole-graph predictors $f: \mathbb{R}^{n \times d} \times \{0, 1\}^{n \times n} \to \mathbb{R}^k$—estimating molecular solubility, toxicity, or integrated-circuit timing slack—must satisfy **permutation invariance**, producing identical outputs regardless of vertex numbering:

$$
f\!\left(\mathbf{P}\mathbf{X}, \mathbf{P}\mathbf{A}\mathbf{P}^\top\right) = f(\mathbf{X}, \mathbf{A}) \qquad \forall\, \mathbf{P} \in \Sigma_n
$$

Graph-level architectures achieve exact invariance by stacking $L$ permutation-equivariant message-passing layers followed by an order-independent global multiset readout $\mathbf{z}_{\mathcal{G}} = \rho\!\left(\bigoplus_{i \in \mathcal{V}} \mathbf{h}_i^{(L)}\right)$ using a commutative, associative reduction $\bigoplus \in \{\sum, \mathrm{mean}, \max\}$ and readout MLP $\rho$.

An $L$-layer **Message-Passing Neural Network (`MPNN`)** initializes $\mathbf{h}_i^{(0)} = \mathbf{x}_i$ and updates each node $i \in \mathcal{V}$ across layers $l = 0, \dots, L-1$ by aggregating pairwise messages across its $1$-hop incoming neighborhood $\mathcal{N}(i) = \{j \in \mathcal{V} : (j, i) \in \mathcal{E}\}$:

$$
\mathbf{m}_i^{(l+1)} = \bigoplus_{j \in \mathcal{N}(i)} \psi^{(l)}\!\left(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)}, \mathbf{e}_{ij}\right), \qquad \mathbf{h}_i^{(l+1)} = \phi^{(l)}\!\left(\mathbf{h}_i^{(l)}, \mathbf{m}_i^{(l+1)}\right)
$$

Because message network $\psi^{(l)}$ and node-update network $\phi^{(l)}$ share weights across every edge and vertex while $\bigoplus$ is order-invariant over neighbor multisets, every `MPNN` layer is permutation-equivariant by construction. Stacking $L$ layers expands node $i$'s receptive field to its $L$-hop ego-subgraph.

```mermaid
flowchart LR
    subgraph Equivariant["L Equivariant Message-Passing Layers: F(PX, PAP^T) = P F(X, A)"]
        direction LR
        IN["Inputs: Scalars h_i, Coords r_i, Edges e_ij"] -->|"Edge MLP psi(h_i, h_j, norm(r_i - r_j)^2)"| MSG["Invariant Messages m_ij"]
        MSG -->|"Commutative Sum or Mean over N(i)"| AGG["Updated Node Scalars h_i^(l+1)"]
        MSG -->|"Vector Shift (r_i - r_j) * phi_x(m_ij)"| COORD["E(3) Equivariant Coords r_i^(l+1)"]
    end
    subgraph Invariant["Invariant Graph Readout: f(PX, PAP^T) = f(X, A)"]
        direction LR
        AGG -->|"Global Multiset Pool over V"| POOL["Graph Embedding z_G"]
        POOL -->|"Readout MLP rho"| PRED["Potential Energy U or Risk Logit"]
    end
```

## 11.2 Canonical Graph Operators and the 1-WL Expressivity Ceiling

Different choices of neighborhood weighting and aggregation yield the workhorse operators of modern graph learning. **Graph Convolutional Networks (`GCN`)** originate from localized spectral filtering on the symmetrically normalized graph Laplacian $\boldsymbol{\Delta}_{\mathrm{sym}} = \mathbf{I}_n - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} = \mathbf{U}\boldsymbol{\Lambda}\mathbf{U}^\top$. Truncating a Chebyshev polynomial spectral filter to first order around $\lambda_{\max} \approx 2$ yields $\mathbf{g}_\theta \star \mathbf{x} \approx \theta_0 \mathbf{x} - \theta_1 \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}\mathbf{x}$; tying $\theta = \theta_0 = -\theta_1$ gives $\theta(\mathbf{I}_n + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2})\mathbf{x}$, whose spectrum $[0, 2]$ would still amplify signals across deep stacks. Kipf and Welling introduced the **renormalization trick**, replacing $\mathbf{I}_n + \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ with self-loop adjacency $\tilde{\mathbf{A}} = \mathbf{A} + \mathbf{I}_n$ and augmented degree matrix $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij} = \deg(i) + 1$:

$$
\mathbf{H}^{(l+1)} = \sigma\!\left(\tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}\mathbf{H}^{(l)}\mathbf{W}^{(l)}\right) \quad \Longleftrightarrow \quad \mathbf{h}_i^{(l+1)} = \sigma\!\left(\mathbf{W}^{(l)\top}\!\sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{\mathbf{h}_j^{(l)}}{\sqrt{(\deg(i)+1)(\deg(j)+1)}}\right)
$$

Symmetric normalization $\tilde{\mathbf{P}} = \tilde{\mathbf{D}}^{-1/2}\tilde{\mathbf{A}}\tilde{\mathbf{D}}^{-1/2}$ confines all eigenvalues strictly to $(-1, 1]$, preventing high-degree hub vertices from triggering exponential norm explosion across layers while naturally attenuating noisy edges radiating from massive hubs.

Full-graph `GCN` evaluation requires holding the entire graph topology in accelerator memory and relies on global node degrees that shift whenever subgraphs are mini-batched. **`GraphSAGE`** unlocks inductive web-scale deployment by decoupling the ego-vertex projection from neighborhood aggregation over uniformly sampled fixed-size neighbor subsets $\mathcal{N}_S(i) \subset \mathcal{N}(i)$:

$$
\tilde{\mathbf{h}}_i^{(l+1)} = \sigma\!\left(\mathbf{W}_1^{(l)}\mathbf{h}_i^{(l)} + \mathbf{W}_2^{(l)}\,\mathrm{AGG}_{j \in \mathcal{N}_S(i)}\!\left(\mathbf{h}_j^{(l)}\right)\right), \qquad \mathbf{h}_i^{(l+1)} = \frac{\tilde{\mathbf{h}}_i^{(l+1)}}{\left\|\tilde{\mathbf{h}}_i^{(l+1)}\right\|_2 + \epsilon}
$$

Sampling fixed per-hop fanouts $(S_1, S_2) \approx (15, 10)$ caps the $2$-hop computation tree of each mini-batch target node at $1 + S_1 + S_1 S_2 = 166$ vertices—bounding compute at $O(S_1 S_2 d^2)$ independent of $\lvert\mathcal{E}\rvert$, preventing out-of-memory stalls on power-law supernodes ($\deg(v) > 10^6$), and enabling real-time inductive scoring on newly created accounts or catalog items.

When neighbors differ drastically in task relevance—such as one mule transfer hidden among hundreds of routine retail purchases—isotropic degree weights blur critical signals. **Graph Attention Networks** learn content-dependent softmax weights $\alpha_{ij}$ over $j \in \mathcal{N}(i) \cup \{i\}$. Notably, the original `GAT` formulation $\mathbf{a}^\top \mathrm{LeakyReLU}(\mathbf{W}\mathbf{h}_i + \mathbf{W}\mathbf{h}_j)$ collapses the linear scoring vector $\mathbf{a}$ and monotonic activation in a way that enforces **static attention**: the highest-scoring neighbor $\arg\max_j \alpha_{ij}$ is identical for every query node $i$! **`GATv2`** restores genuine query-conditioned **dynamic attention** by applying $\mathbf{a}$ *after* the nonlinearity over coupled source, destination, and edge projections:

$$
e_{ij} = \mathbf{a}^\top \mathrm{LeakyReLU}\!\left(\mathbf{W}_{\mathrm{src}}\mathbf{h}_j + \mathbf{W}_{\mathrm{dst}}\mathbf{h}_i + \mathbf{W}_e \mathbf{e}_{ij}\right), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i) \cup \{i\}} \exp(e_{ik})}
$$

Concatenating $H$ independent attention heads $\mathbf{h}_i^{(l+1)} = \big\|_{h=1}^{H} \sigma\!\left(\sum_j \alpha_{ij}^{(h)} \mathbf{W}_v^{(h)} \mathbf{h}_j^{(l)}\right)$ stabilizes training and routes heterophilic or edge-attributed signals selectively.

How expressive can *any* $1$-hop neighborhood-aggregating `MPNN` become? Xu et al. proved that standard message passing is at most as powerful at distinguishing non-isomorphic graphs as the classical **1-Weisfeiler-Leman (1-WL)** iterative color-refinement test. Reaching 1-WL parity requires an **injective** multiset aggregator: `sum` aggregation preserves exact multiset multiplicity—formalized in the **Graph Isomorphism Network (`GIN`)** update $\mathbf{h}_i^{(l+1)} = \mathrm{MLP}^{(l)}\!\left((1 + \epsilon^{(l)})\mathbf{h}_i^{(l)} + \sum_{j \in \mathcal{N}(i)} \mathbf{h}_j^{(l)}\right)$—whereas `mean` (which conflates $\{\!\{a, b\}\!\}$ with $\{\!\{a, a, b, b\}\!\}$, capturing proportions only) and `max` (which collapses duplicates to distinct set support) are strictly weaker than 1-WL. Even injective `GIN`, however, inherits 1-WL's blind spots: 1-WL cannot count closed cycles or separate $k$-regular graphs of equal vertex count. Breaking the 1-WL ceiling without incurring $O(n^k)$ higher-order $k$-WL tensor costs requires breaking node anonymity via **Random-Walk Structural Encodings (`RWSE`)** $\mathbf{p}_i^{\mathrm{RW}} = [(\mathbf{P}_{\mathrm{rw}})_{ii}, (\mathbf{P}_{\mathrm{rw}}^2)_{ii}, \dots, (\mathbf{P}_{\mathrm{rw}}^K)_{ii}]^\top$ (where $\mathbf{P}_{\mathrm{rw}} = \mathbf{D}^{-1}\mathbf{A}$), **Laplacian Positional Encodings (`LapPE`)**, or hybrid **Graph Transformers** (`GraphGPS`).

| Architecture | Symmetry Group | Neighborhood Aggregation | Per-Layer Time / Space Complexity | Expressivity & Primary Production Role |
| :--- | :--- | :--- | :--- | :--- |
| **`GCN`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Fixed degree-normalized sum $\tilde{d}_i^{-1/2}\tilde{d}_j^{-1/2}$ | Time: $O(\lvert\mathcal{E}\rvert d + \lvert\mathcal{V}\rvert d^2)$ / Space: $O(\lvert\mathcal{V}\rvert d)$ | $< \text{1-WL}$; fast baseline on homophilic entity/citation graphs |
| **`GraphSAGE`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Ego concat + sampled fanout `mean`/`pool` | Time: $O(B \prod_{l=1}^L S_l d^2)$ / Space: $O(B \prod S_l d)$ | Inductive streaming inference on billion-edge fraud & recsys graphs |
| **`GATv2`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Dynamic query-key softmax attention $\alpha_{ij}$ | Time: $O(\lvert\mathcal{E}\rvert H d + \lvert\mathcal{V}\rvert H d^2)$ / Space: $O((\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert) H)$ | Selective neighbor routing on heterophilic, edge-rich graphs |
| **`GIN`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ equivariant | Injective multiset sum + $\mathrm{MLP}$ | Time: $O(\lvert\mathcal{E}\rvert d + \lvert\mathcal{V}\rvert d^2)$ / Space: $O(\lvert\mathcal{V}\rvert d)$ | $= \text{1-WL}$ ceiling; structural molecular/subgraph classification |
| **`EGNN`** | $\Sigma_{\lvert\mathcal{V}\rvert} \times E(3)$ | Radial invariant messages + 3D vector shifts | Time: $O((\lvert\mathcal{E}\rvert + \lvert\mathcal{V}\rvert) d^2)$ / Space: $O((\lvert\mathcal{V}\rvert + \lvert\mathcal{E}\rvert) d)$ | 3D molecular potentials, protein pockets, physical N-body meshes |
| **`GraphGPS`** | $\Sigma_{\lvert\mathcal{V}\rvert}$ (`RWSE`/`LapPE`) | Local `MPNN` + global all-pairs `FlashAttention` | Time: $O(\lvert\mathcal{V}\rvert^2 d + \lvert\mathcal{E}\rvert d)$ / Space: $O(\lvert\mathcal{V}\rvert d)$ | $> \text{1-WL}$ via structural PE; excels on small/medium graphs ($< 5\text{k}$ nodes) |

## 11.3 E(3)-Equivariant Geometric Message Passing and Force Fields

In three-dimensional molecular and physical systems, each vertex carries both invariant scalar attributes $\mathbf{h}_i \in \mathbb{R}^d$ (atomic number, partial charge) and continuous spatial coordinates $\mathbf{r}_i \in \mathbb{R}^3$. The **Euclidean group $E(3) = O(3) \ltimes \mathbb{R}^3$** comprises all orthogonal transformations $\mathbf{Q} \in \mathbb{R}^{3 \times 3}$ ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}_3, \det \mathbf{Q} = \pm 1$) composed with translations $\mathbf{t} \in \mathbb{R}^3$; restricting $\det \mathbf{Q} = +1$ yields the chiral **Special Euclidean group $SE(3) = SO(3) \ltimes \mathbb{R}^3$**, which excludes mirror reflections when distinguishing L- versus D-enantiomers is chemically decisive.

**$E(3)$-Equivariant Graph Neural Networks (`EGNN`)** achieve exact $E(3)$ invariance on scalar embeddings $\mathbf{h}_i^{(l+1)}$ and exact $E(3)$ equivariance on spatial positions $\mathbf{r}_i^{(l+1)}$ without expensive Clebsch-Gordan spherical-harmonic tensor products, relying solely on squared pairwise Euclidean distances and relative displacement vectors:

$$
\mathbf{m}_{ij} = \phi_e\!\left(\mathbf{h}_i^{(l)}, \mathbf{h}_j^{(l)}, \left\|\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right\|_2^2, \mathbf{e}_{ij}\right)
$$

$$
\mathbf{r}_i^{(l+1)} = \mathbf{r}_i^{(l)} + \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{j \in \mathcal{N}(i)} \left(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right)\phi_x(\mathbf{m}_{ij}), \qquad \mathbf{h}_i^{(l+1)} = \mathbf{h}_i^{(l)} + \phi_h\!\left(\mathbf{h}_i^{(l)}, \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}\right)
$$

To verify exact $E(3)$ equivariance, apply $\mathbf{r}_k \mapsto \mathbf{Q}\mathbf{r}_k + \mathbf{t}$ for arbitrary $\mathbf{Q} \in O(3)$ and $\mathbf{t} \in \mathbb{R}^3$. Translations cancel inside every relative vector $(\mathbf{Q}\mathbf{r}_i + \mathbf{t}) - (\mathbf{Q}\mathbf{r}_j + \mathbf{t}) = \mathbf{Q}(\mathbf{r}_i - \mathbf{r}_j)$, and orthogonality preserves squared Euclidean norms $\|\mathbf{Q}(\mathbf{r}_i - \mathbf{r}_j)\|_2^2 = (\mathbf{r}_i - \mathbf{r}_j)^\top \mathbf{Q}^\top \mathbf{Q}(\mathbf{r}_i - \mathbf{r}_j) = \|\mathbf{r}_i - \mathbf{r}_j\|_2^2$. Consequently, $\mathbf{m}_{ij}$, scalar gate $\phi_x(\mathbf{m}_{ij}) \in \mathbb{R}$, and $\mathbf{h}_i^{(l+1)}$ remain strictly **$E(3)$-invariant**, while linearity of $\mathbf{Q}$ factors directly through the coordinate update:

$$
\mathbf{Q}\mathbf{r}_i^{(l)} + \mathbf{t} + \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{j \in \mathcal{N}(i)} \mathbf{Q}\!\left(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right)\phi_x(\mathbf{m}_{ij}) = \mathbf{Q}\!\left(\mathbf{r}_i^{(l)} + \frac{1}{\lvert\mathcal{N}(i)\rvert}\sum_{j \in \mathcal{N}(i)} \left(\mathbf{r}_i^{(l)} - \mathbf{r}_j^{(l)}\right)\phi_x(\mathbf{m}_{ij})\right) + \mathbf{t} = \mathbf{Q}\mathbf{r}_i^{(l+1)} + \mathbf{t}
$$

Two physical subtleties govern production force-field deployments. First, because pairwise distances are reflection-invariant ($O(3)$), resolving chiral stereocenters or stiff covalent torsion angles requires either parity-odd signed scalar triple products $\chi_{ijkl} = \det[\mathbf{r}_j - \mathbf{r}_i,\, \mathbf{r}_k - \mathbf{r}_i,\, \mathbf{r}_l - \mathbf{r}_i]$ ($SE(3)$-invariant, flipping sign under improper reflections $\det \mathbf{Q} = -1$) or higher-order steerable $SO(3)$ spherical-harmonic irreps (`NequIP`, `MACE`, `Equiformer`). Second, predicting interatomic forces directly as coordinate displacements $\hat{\mathbf{F}}_i = \mathbf{r}_i^{(L)} - \mathbf{r}_i^{(0)}$ produces a non-conservative vector field ($\nabla \times \hat{\mathbf{F}} \neq \mathbf{0}$) whose closed-loop work drifts catastrophically during molecular dynamics integration. Instead, neural potentials pool final invariant node scalars into a global scalar potential energy $U_\theta(\{\mathbf{h}_i, \mathbf{r}_i\}) \in \mathbb{R}$ and obtain forces via reverse-mode automatic differentiation (Chapter 8):

$$
U_\theta(\{\mathbf{h}_i, \mathbf{r}_i\}) = \sum_{i \in \mathcal{V}} \psi_{\mathrm{energy}}\!\left(\mathbf{h}_i^{(L)}\right), \qquad \mathbf{F}_i = -\nabla_{\mathbf{r}_i} U_\theta(\{\mathbf{h}_i, \mathbf{r}_i\}) \in \mathbb{R}^3
$$

guaranteeing an exact, curl-free conservative force field that inherits $O(3)$-equivariance and linear-momentum conservation automatically by the chain rule.

## 11.4 Deep GNN Pathologies: Over-Smoothing, 1-WL Blindness, and Over-Squashing

Unlike residual ConvNets or Transformers that scale past a hundred layers, naive `MPNN` stacks degrade sharply past $4\text{--}8$ hops due to two distinct geometric bottlenecks. The first is **over-smoothing**, quantified via the **Dirichlet energy** of node embeddings $\mathbf{H} \in \mathbb{R}^{n \times d}$ across the augmented normalized Laplacian $\boldsymbol{\Delta}_{\mathrm{sym}} = \mathbf{I}_n - \tilde{\mathbf{P}}$ over symmetric directed edge set $\tilde{\mathcal{E}}$ (where each undirected edge appears in both orientations $(i, j)$ and $(j, i)$):

$$
\mathcal{E}(\mathbf{H}) = \frac{1}{2}\mathrm{tr}\!\left(\mathbf{H}^\top \boldsymbol{\Delta}_{\mathrm{sym}} \mathbf{H}\right) = \frac{1}{4}\sum_{(i,j) \in \tilde{\mathcal{E}}} \left\|\frac{\mathbf{h}_i}{\sqrt{\tilde{d}_i}} - \frac{\mathbf{h}_j}{\sqrt{\tilde{d}_j}}\right\|_2^2
$$

Repeated low-pass averaging $\tilde{\mathbf{P}}\mathbf{H}$ contracts every non-trivial Laplacian eigenspace exponentially according to $\mathcal{E}(\mathbf{H}^{(L)}) \le (1 - \lambda_2)^{2L} s_{\max}^{2L} \mathcal{E}(\mathbf{H}^{(0)}) \to 0$ (where $\lambda_2 > 0$ is the spectral gap and $s_{\max}$ bounds weight singular values), collapsing all vertices within a connected component onto the uninformative degree-scaled nullspace $\mathrm{span}(\tilde{\mathbf{D}}^{1/2}\mathbf{1})$. Standard adjacent-layer residuals $\mathbf{H}^{(l)} + \tilde{\mathbf{P}}\mathbf{H}^{(l)}\mathbf{W}^{(l)}$ merely slow this decay because the random walk still mixes asymptotically toward the stationary distribution. **`GCNII`** prevents Dirichlet collapse even at $L = 64$ layers by anchoring every update directly to Layer-0 representations alongside identity weight mapping:

$$
\mathbf{H}^{(l+1)} = \sigma\!\left(\left((1 - \alpha_l)\tilde{\mathbf{P}}\mathbf{H}^{(l)} + \alpha_l \mathbf{H}^{(0)}\right)\left((1 - \beta_l)\mathbf{I}_d + \beta_l \mathbf{W}^{(l)}\right)\right), \qquad \alpha_l \in [0.1, 0.2]
$$

guaranteeing a permanent non-zero floor on node-specific high-frequency energy regardless of depth.

### Worked Numerical Example 11.1 — 1-WL Cycle Blindness (`RWSE`) and Exponential Dirichlet Decay

A concrete numerical comparison between a $6$-carbon cyclohexane ring ($C_6$) and two disconnected $3$-carbon cyclopropane triangles ($C_3 \sqcup C_3$) illustrates both the **1-WL expressivity limit** and **Dirichlet energy decay** simultaneously. Every atom in both $6$-vertex graphs begins with identical carbon features $c^{(0)}$ and identical degree $2$. At layer $l = 1$, every vertex in $C_6$ and every vertex in $C_3 \sqcup C_3$ aggregates the exact same neighbor multiset $\{\!\{c^{(0)}, c^{(0)}\}\!\}$, mapping all twelve vertices to the same color $c^{(1)}$. By induction, *every* 1-WL `MPNN` (`GCN`, `GATv2`, and injective `GIN`) computes identical node vectors and identical graph readouts $6\mathbf{h}^{(L)}$ for $C_6$ and $C_3 \sqcup C_3$ at arbitrary depth $L$! Appending a $3$-step Random-Walk Structural Encoding $\mathrm{RWSE}_3(i) = (\mathbf{P}_{\mathrm{rw}}^3)_{ii}$ breaks the tie at Layer 0: on each triangle $C_3$, a uniform walker ($\mathbf{P}_{\mathrm{rw}} = \mathbf{D}^{-1}\mathbf{A}$, transition probability $1/2$ per neighbor) returns to its starting vertex in $3$ steps along two directed cycles ($i \to j \to k \to i$ and $i \to k \to j \to i$), yielding $(\mathbf{P}_{\mathrm{rw}}^3)_{ii} = \left(\frac{1}{2}\right)^3 + \left(\frac{1}{2}\right)^3 = 0.25$, whereas bipartite $C_6$ admits zero odd-length closed walks, yielding $(\mathbf{P}_{\mathrm{rw}}^3)_{ii} = 0.00$ everywhere. Now track Dirichlet decay on $C_6$ under unit-norm linear `GCN` propagation $\mathbf{h}^{(l)} = \tilde{\mathbf{P}}\mathbf{h}^{(l-1)}$. With self-loops, $\tilde{d}_i = 3$ and circulant $\tilde{\mathbf{P}}$ has eigenvalues $\mu_k = \frac{1 + 2\cos(2\pi k / 6)}{3} \in \{1,\, \frac{2}{3},\, 0,\, -\frac{1}{3},\, 0,\, \frac{2}{3}\}$, giving spectral gap $\lambda_2 = 1 - \frac{2}{3} = \frac{1}{3}$. Initializing $C_6$ with the smooth dipole signal $\mathbf{h}^{(0)} = [1,\, 0.5,\, -0.5,\, -1,\, -0.5,\, 0.5]^\top$ ($\|\mathbf{h}^{(0)}\|_2^2 = 3.0$, pure $k = 1$ eigenmode with $\mu_1 = 2/3$) starts at $\mathcal{E}(\mathbf{h}^{(0)}) = \frac{1}{2}\lambda_2 \|\mathbf{h}^{(0)}\|_2^2 = \frac{1}{2}\left(\frac{1}{3}\right)(3.0) = 0.50$. After just $L = 8$ layers, $\mathcal{E}(\mathbf{h}^{(8)}) = (2/3)^{16} \mathcal{E}(\mathbf{h}^{(0)}) = \frac{65{,}536}{43{,}046{,}721} \times 0.50 \approx 0.000761$—erasing $99.85\%$ of inter-node signal contrast!

The second pathology, **over-squashing**, strikes even at shallow depth $r$ before features smooth out: routing long-range signals across $r$ hops forces an `MPNN` to compress an exponentially growing receptive ball ($\lvert\mathcal{B}_r(i)\rvert = O(\bar{d}^r)$) through a fixed-width vector $\mathbf{h}_i^{(r)} \in \mathbb{R}^d$. Across structural bottleneck bridges exhibiting strongly negative Ollivier-Ricci curvature, cross-node Jacobian sensitivity decays exponentially as $\left\|\frac{\partial \mathbf{h}_i^{(r)}}{\partial \mathbf{x}_s}\right\|_2 \le C (\tilde{\mathbf{P}}^r)_{is} \to 0$. Graph rewiring, virtual global supernodes, and all-pairs global self-attention (`GraphGPS`) eliminate structural bottlenecks by creating direct $O(1)$-hop communication paths.

Listing 11.1 implements `SparseEGNNLayer` and `ConservativeEGNNPotential` directly over `COO` edge lists `(2, E)`, scaling relative displacements by the normalized radial damping factor $(\sqrt{\|\mathbf{r}_i - \mathbf{r}_j\|_2^2 + \epsilon} + 1)^{-1}$ (so zero-distance self-loops never trigger $0^{-1/2}$ backward `NaN`s in `sqrt` and short-range atomic clashes cannot explode step updates) alongside a zero-initialized coordinate scalar gate so geometric updates start as an exact identity map at Step 0.

### Listing 11.1 — Dependency-Free Sparse E(3)-Equivariant Message-Passing Layer and Conservative Force Potential

```python
import torch
import torch.nn as nn
from torch import Tensor


class SparseEGNNLayer(nn.Module):
    """Sparse E(3)-equivariant MPNN layer operating on COO edge_index of shape (2, E)."""

    def __init__(self, hidden_dim: int, edge_attr_dim: int = 0, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + 1 + edge_attr_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        # Zero-initialize final coordinate gate so Step-0 geometry begins as an exact identity map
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

        rel_pos = coords[dst] - coords[src]  # (E, 3): translation-invariant r_i - r_j
        dist_sq = rel_pos.pow(2).sum(dim=-1, keepdim=True)  # (E, 1): O(3)-invariant ||r_i - r_j||^2

        edge_inputs = [h[dst], h[src], dist_sq]
        if edge_attr is not None:
            edge_inputs.append(edge_attr)
        m_ij = self.edge_mlp(torch.cat(edge_inputs, dim=-1))

        # Add eps inside sqrt to prevent infinite VJP derivative at d = 0; damp short-range clashes
        radial_scale = 1.0 / ((dist_sq + self.eps).sqrt() + 1.0)
        weighted_shifts = (rel_pos * radial_scale) * self.coord_mlp(m_ij)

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

> **Production Postmortem — Future-Edge Neighborhood Leakage in Dynamic Fraud Graphs:** A real-time payment risk team trained a two-hop `GraphSAGE` detector over accounts, devices, and merchants that achieved $0.992$ `ROC-AUC` and $0.91$ `PR-AUC` across temporal holdout splits—only to collapse to $0.34$ `PR-AUC` with $420\text{ ms}$ p99 latency timeouts during shadow deployment. Shadow-traffic tracing pinpointed both the accuracy drop and the latency tail to the graph storage layer: although target transaction labels had been split chronologically at cutoff $T_{\mathrm{split}}$ (Chapter 3), the offline ETL job materialized a single static `edge_index` across the entire $90$-day historical warehouse dump, allowing day-$12$ training queries to traverse shared-device and mule-payout edges that were not created until day $45$! Online, requests touching a major marketplace settlement supernode ($\deg > 4.2 \times 10^6$) pulled the entire uncapped adjacency list into Python memory before subsampling. Enforcing strict point-in-time causal edge filtering $\mathcal{N}_{\le t}(i) = \{j : (j, i, \tau) \in \mathcal{E},\, \tau \le t\}$ inside an indexed temporal graph store alongside stratified Rust/C++ fanout caps $(S_1, S_2) = (15, 10)$ aligned offline and live `PR-AUC` within $0.004$ at $14\text{ ms}$ p99 latency.

## Key Engineering Takeaways

1. **Separate equivariant node layers from invariant graph readouts:** Build node/force predictors exclusively from permutation-equivariant (and $E(3)$-equivariant) message-passing layers over sparse `COO` edge lists, reserving commutative global pooling ($\sum, \mathrm{mean}, \max$) for invariant graph-level targets.
2. **Match aggregator injectivity and structural encodings to topological goals:** Use `GraphSAGE` fixed-fanout sampling for billion-edge inductive streaming, `GATv2` dynamic attention for noisy heterophilic edges, and `GIN` sum aggregation augmented with `RWSE`/`LapPE` whenever cycle counting beyond 1-WL is required.
3. **Differentiate scalar potentials for conservative physical forces:** Obtain molecular force vectors via reverse-mode VJP $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} U_\theta$ of an $E(3)$-invariant energy head inside `torch.enable_grad()` rather than direct vector regression, and damp radial shifts with $(\sqrt{\|\mathbf{r}_i - \mathbf{r}_j\|_2^2 + \epsilon} + 1)^{-1}$ to prevent self-loop backward `NaN`s.
4. **Defeat over-smoothing, over-squashing, and temporal edge leakage:** Anchor deep stacks with initial residuals (`GCNII`), relieve negative-curvature bridge bottlenecks via rewiring or global attention, and enforce strict causal timestamp filtering ($\tau \le t$) on every sampled edge in dynamic graphs.

What happens when we relax sparse graph adjacency completely, allowing every element in a set or sequence to dynamically construct content-addressed edges to every other element in $O(1)$ graph hops while injecting relative position geometrically? A fully connected dynamic `GAT`-style operator over tokenized sequences *is* the Transformer—opening Part IV, where attention, KV-cache physics, 5D pretraining meshes, and verifiable-reward RL power modern Large Language Models.

## Exercises

**Exercise 11.1 (Static GAT Collapse vs. Dynamic GATv2 Expressivity):** Consider bipartite candidate keys $\{\mathbf{h}_1, \dots, \mathbf{h}_K\} \subset \mathbb{R}^d$ queried by nodes $\{\mathbf{h}_1, \dots, \mathbf{h}_K\}$ under single-head original `GAT` scoring $e_{ij}^{\mathrm{GAT}} = \mathbf{a}^\top \mathrm{LeakyReLU}(\mathbf{W}_q \mathbf{h}_i + \mathbf{W}_k \mathbf{h}_j)$ with negative slope $\gamma \in (0, 1]$ and vector $\mathbf{a} \in \mathbb{R}^{d'}$. (a) Prove that when $\gamma = 1$ (linear activation) or when all coordinates of $\mathbf{a} \neq \mathbf{0}$ are non-negative and one key $\mathbf{h}_{j^*}$ componentwise dominates $\mathbf{W}_k \mathbf{h}_{j^*} > \mathbf{W}_k \mathbf{h}_j$ ($\forall j \neq j^*$), $\arg\max_{j} e_{ij}^{\mathrm{GAT}}$ is independent of query $\mathbf{h}_i$ (incapable of representing the identity matching $i \mapsto i$ for $K \ge 2$). (b) Construct explicit weight matrices $(\mathbf{a}, \mathbf{W}_{\mathrm{src}}, \mathbf{W}_{\mathrm{dst}})$ for `GATv2` ($e_{ij} = \mathbf{a}^\top \mathrm{LeakyReLU}(\mathbf{W}_{\mathrm{src}}\mathbf{h}_j + \mathbf{W}_{\mathrm{dst}}\mathbf{h}_i)$ with $\gamma = 0.01$) over orthonormal one-hot node vectors $\mathbf{h}_i = \mathbf{e}_i \in \mathbb{R}^K$ such that $\arg\max_{j \in \{1,\dots,K\}} e_{ij} = i$ uniquely for every query $i$.

**Exercise 11.2 (Conservative E(3)-Equivariant Force Fields via Reverse-Mode VJP):** Let $U_\theta(\mathbf{R}): \mathbb{R}^{n \times 3} \to \mathbb{R}$ be a smooth $E(3)$-invariant potential energy network satisfying $U_\theta(\mathbf{R}\mathbf{Q}^\top + \mathbf{1}\mathbf{t}^\top) = U_\theta(\mathbf{R})$ for all $\mathbf{Q} \in O(3)$ and $\mathbf{t} \in \mathbb{R}^3$ (where row $i$ of $\mathbf{R}$ is $\mathbf{r}_i^\top$), and define atomic forces $\mathbf{F}_i(\mathbf{R}) = -\nabla_{\mathbf{r}_i} U_\theta(\mathbf{R}) \in \mathbb{R}^3$. (a) Differentiate the invariance identity with respect to $\mathbf{R}$ to prove rigorously that $\mathbf{F}_i(\mathbf{R}\mathbf{Q}^\top + \mathbf{1}\mathbf{t}^\top) = \mathbf{Q}\mathbf{F}_i(\mathbf{R})$ ($O(3)$-equivariance and translation invariance). (b) Differentiate the translation invariance identity $U_\theta(\mathbf{R} + \mathbf{1}\mathbf{t}^\top) = U_\theta(\mathbf{R})$ at $\mathbf{t} = \mathbf{0}$ to prove exact conservation of total linear momentum ($\sum_{i=1}^n \mathbf{F}_i(\mathbf{R}) = \mathbf{0}$).

**Exercise 11.3 (Over-Squashing Jacobian Bound Across a Dumbbell Bridge):** Consider a "dumbbell" molecular graph formed by two cliques $K_m^{(A)}$ and $K_m^{(B)}$ of $m = 10$ vertices each, joined by a single bridge edge $(u, v)$ connecting $u \in K_m^{(A)}$ to $v \in K_m^{(B)}$. Under linear mean-aggregation message passing $\mathbf{H}^{(l+1)} = \mathbf{P}_{\mathrm{rw}}\mathbf{H}^{(l)} \mathbf{W}^{(l)}$ where $\mathbf{P}_{\mathrm{rw}} = \mathbf{D}^{-1}\mathbf{A}$ and $\|\mathbf{W}^{(l)}\|_2 \le 1$ (no self-loops): (a) Compute the exact $2$-hop propagation weight $(\mathbf{P}_{\mathrm{rw}}^2)_{v, s}$ from a non-bridge source vertex $s \in K_m^{(A)} \setminus \{u\}$ to destination $v \in K_m^{(B)}$, and the $3$-hop weight $(\mathbf{P}_{\mathrm{rw}}^3)_{w, s}$ to a non-bridge target $w \in K_m^{(B)} \setminus \{v\}$. (b) Upper-bound the cross-clique Jacobian norm $\left\|\frac{\partial \mathbf{h}_w^{(3)}}{\partial \mathbf{x}_s}\right\|_2$ numerically for $m = 10$, and calculate how adding one virtual global supernode connected to all $2m$ vertices alters the minimum shortest-path distance and $2$-hop propagation weight $(\mathbf{P}_{\mathrm{super}}^2)_{w, s}$ between $s$ and $w$.
