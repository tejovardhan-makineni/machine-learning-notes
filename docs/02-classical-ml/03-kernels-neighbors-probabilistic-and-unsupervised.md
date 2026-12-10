# Chapter 2.3: Kernels, Neighbors, Probabilistic Models & Unsupervised Learning

Beyond parametric hyperplanes and axis-aligned trees lies geometric, kernelized, generative, and unsupervised machine learning: algorithms governed by pairwise distance metrics, Reproducing Kernel Hilbert Spaces (RKHS), Bayes class-conditional densities, manifold clustering, low-rank spectral projections, anomaly isolation, and collaborative matrix factorization.

---

## 1. Distance Geometry & The Curse of Dimensionality

Instance-based, kernel, and clustering learners depend directly on the geometry of metric spaces $(\mathbb{R}^d, \mathrm{dist})$:
- **Minkowski $L_p$ Metric:** $d_p(\mathbf{x}, \mathbf{z}) = \left(\sum_{j=1}^d |x_j - z_j|^p\right)^{1/p}$ ($p=2$ isotropic Euclidean; $p=1$ axis-sum Manhattan; $p \to \infty$ worst-coordinate Chebyshev).
- **Cosine Dissimilarity:** $d_{\cos}(\mathbf{x}, \mathbf{z}) = 1 - \frac{\mathbf{x}^\top \mathbf{z}}{\|\mathbf{x}\|_2 \|\mathbf{z}\|_2}$, measuring angular separation invariant to positive vector rescaling (equals $\frac{1}{2}\|\tilde{\mathbf{x}} - \tilde{\mathbf{z}}\|_2^2$ on $L_2$-unit-normalized embeddings).
- **Mahalanobis Distance:** $d_{\mathbf{\Sigma}}(\mathbf{x}, \mathbf{z}) = \sqrt{(\mathbf{x} - \mathbf{z})^\top \mathbf{\Sigma}^{-1}(\mathbf{x} - \mathbf{z})}$, applying whitening $\mathbf{\Sigma}^{-1/2}$ so correlated elliptical contours become isotropic unit spheres.

### High-Dimensional Distance Concentration
Low-dimensional geometric intuition collapses rapidly as ambient dimension $d \to \infty$ (**Curse of Dimensionality**):
1. **Exponential Volume Depletion & Shell Concentration:** Required grid samples to maintain fixed local resolution $\delta$ scale exponentially as $(1/\delta)^d$. Meanwhile, the inscribed hypersphere-to-hypercube volume ratio $\frac{\pi^{d/2}}{2^d \Gamma(d/2 + 1)} \to 0$ ($\approx 1.6 \times 10^{-8}$ at $d = 35$), and $1 - (1 - \epsilon)^d \to 1$ of a ball's volume concentrates inside its thin $\epsilon$-outer shell.
2. **Relative Distance Contrast Collapse (Beyer et al., 1999):** For i.i.d. coordinates with finite moments, the relative difference between the farthest and nearest point to any query shrinks to zero in probability:

$$
\lim_{d \to \infty} \mathbb{P}\!\left( \frac{D_{\max}^{(d)} - D_{\min}^{(d)}}{D_{\min}^{(d)}} \le \epsilon \right) = 1 \qquad \forall \epsilon > 0
$$

Consequently, raw Euclidean distances over unreduced high-$d$ feature tables degrade toward uniform noise unless data concentrates near a low-dimensional **intrinsic manifold** ($d_{\mathrm{int}} \ll d$) extracted via representation learning or spectral projection.

---

## 2. KNN, Log-Space Naive Bayes & Kernel Support Vector Machines

### $k$-Nearest Neighbors (KNN)
KNN estimates local class posteriors $\hat{P}(Y = c \mid \mathbf{x}) = \frac{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i \mathbb{I}[y_i = c]}{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i}$ (uniform $w_i = 1$ or inverse-distance $w_i = 1 / (d(\mathbf{x}, \mathbf{x}_i) + \epsilon)$). Small $k$ ($k=1$) yields jagged Voronoi cells with minimal bias and high noise variance, whereas $k \to n$ collapses to the global prior (Stone's theorem guarantees asymptotic Bayes-risk consistency as $k \to \infty$ with $k/n \to 0$). Because brute-force $O(nd)$ query scans bottleneck online APIs, production retrieval uses graph-based **HNSW** ($O(\log n)$ hops) or product-quantized **IVF-PQ** Approximate Nearest Neighbor (ANN) indexes.

### Naive Bayes, Laplace Smoothing & Log-Sum-Exp Posteriors
Assuming conditional feature independence given class $y = c \in \{1, \dots, K\}$, $P(\mathbf{x} \mid y = c) = \prod_{j=1}^d P(x_j \mid y = c)$ reduces density estimation from $O(K \cdot 2^d)$ to $O(Kd)$ parameters, enabling $O(nd)$ single-pass streaming fits that excel in tiny-$n$ or ultra-high-$d$ lexical regimes (Ng & Jordan, 2001):
- **Gaussian Naive Bayes:** Models continuous $x_j \mid y=c \sim \mathcal{N}(\mu_{cj}, \sigma_{cj}^2 + \epsilon_{\mathrm{var}})$ (inducing quadratic—or with tied variances, linear—log-odds boundaries).
- **Multinomial Naive Bayes:** Models count vectors $\mathbf{x} \in \mathbb{N}_0^V$ with **Laplace / Lidstone Dirichlet smoothing** ($\alpha > 0$) so an out-of-vocabulary or unseen class-token pair ($N_{cj} = 0$) never forces the product likelihood to zero:

$$
\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{\sum_{v=1}^V N_{cv} + \alpha V}, \qquad \ell_c(\mathbf{x}) = \log \hat{\pi}_c + \sum_{j=1}^V x_j \log \hat{\theta}_{cj}
$$

To prevent floating-point underflow ($\prod_{j=1}^{500} 0.05 = 0.0$ in `float64`), normalized posteriors are computed exclusively in log-space via **Log-Sum-Exp**: $\log P(y = c \mid \mathbf{x}) = \ell_c(\mathbf{x}) - \mathrm{LSE}\big(\boldsymbol{\ell}(\mathbf{x})\big)$. Because correlated features get counted multiple times, Naive Bayes pushes probabilities artificially close to $0$ and $1$—always apply Platt/Isotonic calibration if probability magnitudes matter.

### Hard- & Soft-Margin SVM: Primal, Dual, KKT Sparsity & Mercer's Theorem
For binary targets $y_i \in \{-1, +1\}$ and feature map $\phi: \mathbb{R}^d \to \mathcal{H}$, a separating hyperplane $\langle \mathbf{w}, \phi(\mathbf{x})\rangle + b = 0$ with canonical margin constraints $y_i(\langle \mathbf{w}, \phi(\mathbf{x}_i)\rangle + b) \ge 1$ achieves geometric margin $\frac{2}{\|\mathbf{w}\|_2}$ (the **Hard-Margin SVM** minimizes $\frac{1}{2}\|\mathbf{w}\|_2^2$, infeasible whenever classes overlap). Introducing non-negative slack variables $\xi_i \ge 0$ yields the **Soft-Margin SVM Primal**:

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \;\; \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^n \xi_i \qquad \text{s.t.} \quad y_i\big(\langle \mathbf{w}, \phi(\mathbf{x}_i)\rangle + b\big) \ge 1 - \xi_i, \;\; \xi_i \ge 0
$$

Eliminating $\xi_i = \max\big(0, 1 - y_i f(\mathbf{x}_i)\big)$ reveals exact equivalence to $L_2$-regularized **Hinge Loss**. Forming the Lagrangian with dual multipliers $\alpha_i \ge 0, \mu_i \ge 0$ and enforcing primal stationarity ($\mathbf{w} = \sum_{i=1}^n \alpha_i y_i \phi(\mathbf{x}_i)$, $\sum_{i=1}^n \alpha_i y_i = 0$, $\alpha_i + \mu_i = C$) eliminates $\mathbf{w}$ and $\phi$ entirely in favor of kernel inner products $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j)\rangle_{\mathcal{H}}$:

$$
\max_{\boldsymbol{\alpha} \in \mathbb{R}^n} \;\; \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \qquad \text{s.t.} \quad 0 \le \alpha_i \le C, \;\; \sum_{i=1}^n \alpha_i y_i = 0
$$

- **KKT Complementary Slackness & Support Vectors:** Primal-dual optimality enforces $\alpha_i\big[y_i f(\mathbf{x}_i) - 1 + \xi_i\big] = 0$ and $(C - \alpha_i)\xi_i = 0$, partitioning training data into three regimes:
  1. $\alpha_i = 0$: Strictly outside the margin ($y_i f(\mathbf{x}_i) > 1, \xi_i = 0$)—**dropped completely** from test-time scoring $f(\mathbf{x}) = \sum_{i \in \mathcal{S}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$.
  2. $0 < \alpha_i < C$: **Free Support Vectors** lying *exactly* on the margin boundary $y_i f(\mathbf{x}_i) = 1$ ($\xi_i = 0$, used to solve for intercept $b$).
  3. $\alpha_i = C$: **Bounded Support Vectors** inside the margin ($0 < \xi_i \le 1$) or misclassified ($\xi_i > 1$).
- **Mercer's Theorem & Common Kernels:** Symmetric $K: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ corresponds to a valid RKHS inner product if and only if every finite Gram matrix $\mathbf{K}_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$ is **Positive Semi-Definite** ($\mathbf{K} \succeq \mathbf{0}$).

| Mercer Kernel | Mathematical Definition $K(\mathbf{x}, \mathbf{z})$ | Implicit Feature Dimension | Key Hyperparameters & Inductive Bias |
| :--- | :--- | :--- | :--- |
| **Linear** | $\mathbf{x}^\top \mathbf{z}$ | $d$ (original space) | $C$ only; fast primal solver for sparse high-$d$ text/genomics. |
| **Polynomial** | $(\gamma\,\mathbf{x}^\top \mathbf{z} + r)^p$ | $\binom{d + p}{p}$ monomials | Degree $p$, coef $r$; explicit degree-$p$ feature conjunctions. |
| **Gaussian RBF** | $\exp\!\big(-\gamma \lVert\mathbf{x} - \mathbf{z}\rVert_2^2\big)$ | $\infty$ (smooth $C^\infty$ RKHS) | Bandwidth $\gamma$: large $\gamma$ overfits spiky islands; small $\gamma \to$ linear. |
| **Laplacian / Matérn-1/2** | $\exp\!\big(-\gamma \lVert\mathbf{x} - \mathbf{z}\rVert_2\big)$ | $\infty$ (rougher $C^0$ paths) | Captures non-smooth physical/spatial processes better than Gaussian RBF. |

---

## 3. Clustering & Dimensionality Reduction

| Unsupervised Method | Time / RAM Complexity | Core Geometric Assumption | Critical Knobs | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means / K-Means++** | $O(nkdi)$, $O((n+k)d)$ | Isotropic equal-radius convex spheres | Cluster count $k$ | Splits elongated/non-convex clusters; mean pulled by outliers |
| **Hierarchical (Ward)** | $O(n^2 \log n)$, $O(n^2)$ | Nested variance-minimizing dendrogram | Linkage, cut height | $O(n^2)$ distance matrix exhausts RAM above $n \approx 5 \times 10^4$ |
| **DBSCAN / HDBSCAN** | $O(n\log n)$ low-$d$; $O(n^2)$ high-$d$ | Contiguous high-density valleys + noise | `min_samples` (+ $\varepsilon$) | Fixed-$\varepsilon$ DBSCAN fails across varying cluster densities |
| **SVD-PCA** | $O(ndk)$ randomized SVD | Orthogonal linear variance subspace | Rank $k$ / var ratio | Cannot unroll curved nonlinear manifolds; scale-sensitive |
| **t-SNE / UMAP** | $O(n \log n)$ via ANN / trees | Local conditional / fuzzy simplicial graph | `perplexity` / `n_neighbors` | **Global inter-cluster distances & visual cluster areas are meaningless** |

- **K-Means++ ($O(nkdi)$):** Lloyd's coordinate descent alternates Voronoi assignment and centroid averaging on non-convex inertia $J = \sum_{c=1}^k \sum_{\mathbf{x}_i \in C_c} \|\mathbf{x}_i - \boldsymbol{\mu}_c\|_2^2$. **K-Means++** samples each new seed centroid with probability proportional to squared distance $D(\mathbf{x})^2$ from existing seeds, guaranteeing $O(\log k)$-competitive expected inertia.
- **DBSCAN & HDBSCAN:** Chains **core points** ($|N_\varepsilon(\mathbf{x})| \ge \text{MinPts}$) via density reachability into arbitrary non-convex shapes while assigning isolated outliers explicit noise label `-1` without requiring $k$. **HDBSCAN** eliminates the brittle global radius $\varepsilon$ by building a mutual-reachability Minimum Spanning Tree and extracting clusters with maximal stability across all density thresholds.
- **PCA via Thin SVD vs. t-SNE / UMAP:** On centered $\mathbf{X}_c \in \mathbb{R}^{n \times d}$, maximizing projected variance $\max_{\mathbf{V}_k^\top \mathbf{V}_k = \mathbf{I}_k} \mathrm{Tr}(\mathbf{V}_k^\top \hat{\mathbf{\Sigma}}\mathbf{V}_k)$ is mathematically identical (by $\mathrm{Tr}(\mathbf{X}_c^\top\mathbf{X}_c) = \|\mathbf{X}_c \mathbf{V}_k\|_F^2 + \|\mathbf{X}_c - \mathbf{X}_c\mathbf{V}_k\mathbf{V}_k^\top\|_F^2$) to **minimizing Frobenius reconstruction error**, solved directly by the top-$k$ right singular vectors of $\mathbf{X}_c = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$. For 2D human visualization, **t-SNE** matches high-$d$ Gaussian conditionals to heavy-tailed Student-$t_1$ 2D affinities $(1 + \|\mathbf{y}_i - \mathbf{y}_j\|_2^2)^{-1}$ to overcome volume crowding, while **UMAP** optimizes fuzzy topological cross-entropy much faster with out-of-sample `.transform()` support—but **never run downstream clustering on 2D t-SNE embeddings**, which distort global topology and hallucinate clumps at small perplexity!

```mermaid
flowchart TD
    A["Unlabeled Feature Matrix X (n x d)"] --> B{"Objective: Representation or Partitioning?"}
    B -->|"Dimensionality Reduction"| C{"Downstream Consumer?"}
    C -->|"ML Feature Pipeline / Denoising / Decorrelation"| D["Standardize -> Thin SVD-PCA (Keep 90-99% Variance)"]
    C -->|"2D Human Visual Inspection Only"| E["PCA to 50-D -> UMAP or t-SNE (Sweep n_neighbors / perplexity)"]
    B -->|"Cluster Partitioning"| F{"Known k & Isotropic Convex Clusters?"}
    F -->|"Yes, Large Scale"| G["Standardize / Whiten -> K-Means++ (Silhouette & Stability Check)"]
    F -->|"No: Unknown k, Noise Outliers, Non-Convex Shapes"| H["PCA to d <= 30 -> HDBSCAN (or DBSCAN if Uniform Density)"]
```

---

## 4. Anomaly Detection & Collaborative Matrix Factorization

### Isolation Forest Path-Length Math, Mahalanobis & One-Class SVM

Rather than estimating normal data density in high dimensions (which degrades under distance concentration), **Isolation Forest** (Liu et al., 2008) builds $T$ random binary partition trees over subsamples of size $\psi$ (typically $\psi = 256$). Because anomalies are *few and extremal*, random axis-parallel cuts isolate them near the root ($h(\mathbf{x}) \ll c(\psi)$). Normalizing expected root-to-leaf path length $\mathbb{E}[h(\mathbf{x})]$ by the average unsuccessful Binary Search Tree search depth $c(\psi)$ yields a bounded anomaly score in $(0, 1]$:

$$
c(\psi) = 2 H_{\psi - 1} - \frac{2(\psi - 1)}{\psi}, \qquad s(\mathbf{x}, \psi) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(\psi)}} \in (0, 1]
$$

where $H_m = \sum_{i=1}^m \frac{1}{i} \approx \ln m + 0.5772$ is the $m$-th harmonic number. Scores $s(\mathbf{x}, \psi) \to 1$ flag clear anomalies, $s \approx 0.5$ indicates indistinguishable normal density, and training runs in linear $O(T \psi \log \psi)$ time with tiny memory.

| Anomaly Detector | Core Geometry | Best Operating Regime | Primary Blind Spot |
| :--- | :--- | :--- | :--- |
| **Isolation Forest** | Random axis-aligned hyper-rectangle depth | High-throughput heterogeneous tabular data ($n > 10^4$, $d \le 500$) | Axis-parallel cuts can miss anomalies nestled along diagonal correlation valleys |
| **Robust Mahalanobis** | Minimum Covariance Determinant (MCD) ellipsoid | Clean low-dimensional continuous telemetry ($d \le 40$) | Assumes unimodal elliptical normality; $O(d^3)$ covariance inversion |
| **One-Class SVM** | Kernelized half-space separating origin in RKHS | Compact nonlinear manifold support ($n \le 2 \times 10^4$, clean normal train set) | Sensitive to RBF bandwidth $\gamma$, outlier contamination $\nu$, and feature scaling |

### Collaborative Filtering Matrix Factorization

Given sparse user-item ratings $\{r_{ui} : (u, i) \in \Omega\}$, latent factor models learn user/item biases and rank-$k$ embeddings $\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^k$ strictly over observed pairs $\Omega$:

$$
\min_{\mathbf{P}, \mathbf{Q}, \mathbf{b}} \sum_{(u,i) \in \Omega} \big(r_{ui} - \mu - b_u - b_i - \mathbf{p}_u^\top \mathbf{q}_i\big)^2 + \lambda \sum_u \big(\|\mathbf{p}_u\|_2^2 + b_u^2\big) + \lambda \sum_i \big(\|\mathbf{q}_i\|_2^2 + b_i^2\big)
$$

Never fill unobserved entries with `0` and run dense SVD; optimize over $\Omega$ via SGD or parallel **Alternating Least Squares (ALS)** (fixing $\mathbf{Q}$ makes solving for every $\mathbf{p}_u$ an embarrassingly parallel $k \times k$ Ridge regression, extending seamlessly to Hu-Koren-Volinsky confidence-weighted implicit feedback).

---

## 5. Reference Implementation: SVD-PCA, K-Means++ & Log-Space Multinomial NB

```python
import numpy as np


def svd_pca(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Centered Thin-SVD PCA returning (projected_Z_k, principal_axes_V_k, explained_variance_ratio)."""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(Xc, full_matrices=False)
    var = (s**2) / max(X.shape[0] - 1, 1)
    return u[:, :k] * s[:k], vt[:k], var[:k] / np.sum(var)


def kmeans_plusplus(X: np.ndarray, k: int, max_iter: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray, float]:
    """D^2-seeded K-Means++ returning (centroids, cluster_labels, final_inertia)."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float64)
    centroids[0] = X[int(rng.integers(0, n))]

    min_d2 = np.sum((X - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        probs = min_d2 / max(float(np.sum(min_d2)), 1e-15)
        centroids[c] = X[int(rng.choice(n, p=probs))]
        min_d2 = np.minimum(min_d2, np.sum((X - centroids[c]) ** 2, axis=1))

    labels = np.full(n, -1, dtype=np.int64)
    for _ in range(max_iter):
        d2 = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        nxt = np.argmin(d2, axis=1)
        if np.array_equal(nxt, labels):
            break
        labels = nxt
        for c in range(k):
            pts = X[labels == c]
            centroids[c] = np.mean(pts, axis=0) if len(pts) > 0 else X[int(rng.integers(0, n))]
    return centroids, labels, float(np.sum((X - centroids[labels]) ** 2))


def multinomial_nb_log_proba(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Laplace-smoothed Multinomial Naive Bayes returning exact log-posteriors via Log-Sum-Exp."""
    classes = np.unique(y_train)
    n_vocab = X_train.shape[1]
    log_priors = np.zeros(len(classes))
    log_theta = np.zeros((len(classes), n_vocab))
    for idx, c in enumerate(classes):
        Xc = X_train[y_train == c]
        log_priors[idx] = np.log(len(Xc) / len(X_train))
        counts = np.sum(Xc, axis=0) + alpha
        log_theta[idx] = np.log(counts / np.sum(counts))

    joint_log = X_test @ log_theta.T + log_priors[None, :]
    c_max = np.max(joint_log, axis=1, keepdims=True)
    lse = c_max + np.log(np.sum(np.exp(joint_log - c_max), axis=1, keepdims=True))
    return joint_log - lse


def als_matrix_factorization(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    ratings: np.ndarray,
    n_users: int,
    n_items: int,
    rank: int = 8,
    reg_lambda: float = 0.1,
    n_epochs: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Alternating Least Squares (ALS) collaborative filtering strictly over observed pairs Omega."""
    rng = np.random.default_rng(seed)
    mu = float(np.mean(ratings))
    centered = ratings - mu
    P = 0.1 * rng.standard_normal((n_users, rank))
    Q = 0.1 * rng.standard_normal((n_items, rank))
    eye_k = reg_lambda * np.eye(rank)

    for _ in range(n_epochs):
        for u in range(n_users):
            mask = user_ids == u
            if np.any(mask):
                Qu = Q[item_ids[mask]]
                P[u] = np.linalg.solve(Qu.T @ Qu + eye_k, Qu.T @ centered[mask])
        for i in range(n_items):
            mask = item_ids == i
            if np.any(mask):
                Pi = P[user_ids[mask]]
                Q[i] = np.linalg.solve(Pi.T @ Pi + eye_k, Pi.T @ centered[mask])

    preds = mu + np.sum(P[user_ids] * Q[item_ids], axis=1)
    rmse = float(np.sqrt(np.mean((ratings - preds) ** 2)))
    return P, Q, rmse


if __name__ == "__main__":
    rng = np.random.default_rng(19)
    blobs = np.vstack([rng.normal(-3.0, 0.6, (80, 6)), rng.normal(3.0, 0.6, (80, 6))])
    z2, vk, evr = svd_pca(blobs, k=2)
    _, km_labels, _ = kmeans_plusplus(z2, k=2)
    log_p = multinomial_nb_log_proba(rng.poisson(2, (60, 10)), np.repeat([0, 1], 30), rng.poisson(2, (8, 10)))
    u_idx, i_idx = rng.integers(0, 12, 90), rng.integers(0, 10, 90)
    _, _, als_rmse = als_matrix_factorization(u_idx, i_idx, rng.uniform(1.0, 5.0, 90), 12, 10, rank=4)
    assert evr[0] > 0.85 and len(np.unique(km_labels)) == 2 and np.allclose(np.sum(np.exp(log_p), axis=1), 1.0)
    assert als_rmse < 1.5
```

---

## 6. Production Failure Modes in Geometric & Unsupervised Systems

- **Unscaled Coordinates Destroying Euclidean & Kernel Geometry:** If `annual_spend` spans $[0, 10^5]$ and `login_rate` spans $[0, 1]$, `annual_spend` accounts for $>99.9999\%$ of $\|\mathbf{x} - \mathbf{z}\|_2^2$ and $\mathrm{Tr}(\hat{\mathbf{\Sigma}})$, reducing KNN, RBF-SVM, K-Means, and PCA1 to 1D spend bucketers. Always fit robust or z-score scaling inside the training split first.
- **RBF-SVM Cubic Training Wall & Linear Support-Vector Latency:** Exact kernel SVMs require $O(n^2)$ Gram evaluations and up to $O(n^3)$ QP time while retaining $n_{\mathrm{SV}} = \Theta(n)$ support vectors on noisy classes ($O(n_{\mathrm{SV}} d)$ serving cost per query!). Above $n \approx 30{,}000$, approximate the RBF kernel in $O(nD)$ via **Random Fourier Features** ($\mathbf{z}(\mathbf{x}) = \sqrt{2/D}\cos(\mathbf{W}\mathbf{x} + \mathbf{b})$, $\mathbf{W}_{ij} \sim \mathcal{N}(0, 2\gamma)$) + Linear SVM, or use GBDTs.
- **Cold-Start Collapse in Pure Matrix Factorization:** Collaborative filtering embeddings $\mathbf{p}_u, \mathbf{q}_i$ have zero gradient signal for brand-new users or newly cataloged items ($(u, \cdot) \notin \Omega$), reverting purely to global bias $\mu$. Pair collaborative factors with content/metadata side features (hybrid two-tower or factorization machines) plus bandit exploration for cold-start traffic.

---

**Navigation:** Previous: [Chapter 2.2: Trees, Ensembles & Gradient Boosting](./02-trees-ensembles-and-gradient-boosting.md) | Part Index: [Part II: Classical Machine Learning](../02-classical-ml/README.md) | Next: [Chapter 2.4: Evaluation, Calibration, Fairness & Time Series](./04-evaluation-calibration-fairness-and-time-series.md)
