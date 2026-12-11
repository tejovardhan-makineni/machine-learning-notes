# Chapter 6: Kernel Methods, Probabilistic Clustering, and Manifold Geometry

In three dimensions, an inscribed sphere of radius $R = 1$ fills $\frac{4\pi / 3}{8} \approx 52.4\%$ of its bounding cube $[-1, 1]^3$. Raise the ambient dimension to $d = 20$ and that ratio shrinks to $2.5 \times 10^{-8}$; by $d = 35$, the inscribed hypersphere occupies just $\frac{\pi^{d/2}}{2^d \Gamma(d/2 + 1)} \approx 9.7 \times 10^{-18}$ of the hypercube's volume—less than ten parts per quintillion—while virtually all of the hypercube's mass migrates into $2^{35}$ distant corners and $1 - (1 - \epsilon)^d$ of the ball's own volume crowds into a razor-thin outer $\epsilon$-shell. Low-dimensional spatial intuition fails abruptly once feature tables or embeddings exceed a few dozen coordinates. Every algorithm examined in this chapter—nearest-neighbor retrieval, Support Vector Machine kernel duals, Gaussian Process posteriors, Expectation-Maximization mixture clustering, spectral and topological projections, anomaly isolation, and collaborative matrix factorization—either exploits metric and inner-product structure carefully or collapses when ambient dimensionality swamps intrinsic signal.

## 6.1 Metric Spaces and High-Dimensional Distance Concentration

Instance-based learners, kernel machines, and clustering algorithms operate directly on pairwise distances or inner products over $(\mathbb{R}^d, \mathrm{dist})$, making the choice of metric an explicit structural prior. The **Minkowski $L_p$ metric** $d_p(\mathbf{x}, \mathbf{z}) = \left(\sum_{j=1}^d |x_j - z_j|^p\right)^{1/p}$ spans isotropic Euclidean geometry ($p = 2$), axis-additive Manhattan distance ($p = 1$, which resists single-coordinate outliers), and worst-coordinate Chebyshev distance ($p \to \infty$). On high-dimensional text or dense neural embeddings where vector direction carries semantic meaning while magnitude reflects document length, **cosine dissimilarity** $d_{\cos}(\mathbf{x}, \mathbf{z}) = 1 - \frac{\mathbf{x}^\top \mathbf{z}}{\|\mathbf{x}\|_2 \|\mathbf{z}\|_2}$ enforces positive scale invariance—and equals $\frac{1}{2}\|\tilde{\mathbf{x}} - \tilde{\mathbf{z}}\|_2^2$ whenever vectors are $L_2$-normalized ($\tilde{\mathbf{x}} = \mathbf{x} / \|\mathbf{x}\|_2$). On correlated continuous telemetry with positive-definite covariance $\boldsymbol{\Sigma}$, **Mahalanobis distance** $d_{\boldsymbol{\Sigma}}(\mathbf{x}, \mathbf{z}) = \sqrt{(\mathbf{x} - \mathbf{z})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x} - \mathbf{z})}$ applies linear whitening $\boldsymbol{\Sigma}^{-1/2}$ so tilted elliptical level sets become isotropic unit spheres. Unlike axis-aligned decision trees (Chapter 5), every metric above is acutely sensitive to raw coordinate units: if `annual_spend` spans $[0, 10^5]$ while `login_rate` spans $[0, 1]$, `annual_spend` contributes over $99.9999\%$ of $\|\mathbf{x} - \mathbf{z}\|_2^2$, forcing mandatory fold-safe `StandardScaler` or `RobustScaler` normalization prior to fitting.

Even after standardization, increasing ambient dimension $d$ triggers **relative distance contrast collapse** (Beyer et al., 1999). Whenever coordinates have independent or weakly correlated fluctuations with finite moments, the Law of Large Numbers concentrates squared Euclidean distance tightly around its expectation while relative spread vanishes:

$$
\lim_{d \to \infty} \mathbb{P}\!\left( \frac{D_{\max}^{(d)} - D_{\min}^{(d)}}{D_{\min}^{(d)}} \le \epsilon \right) = 1 \qquad \forall \epsilon > 0
$$

Maintaining fixed local grid resolution $\delta$ across $[0, 1]^d$ requires $(1/\delta)^d$ training points (**exponential sample depletion**), and equidistant neighbors become statistically indistinguishable from distant strangers. Non-parametric **k-Nearest Neighbors (KNN)**—which estimates local class posteriors $\hat{P}(Y = c \mid \mathbf{x}) = \frac{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i \mathbb{I}[y_i = c]}{\sum_{i \in \mathcal{N}_k(\mathbf{x})} w_i}$ using uniform ($w_i = 1$) or inverse-distance weights ($w_i = (d(\mathbf{x}, \mathbf{x}_i) + \epsilon)^{-1}$), trading high-variance $k = 1$ Voronoi tessellations against high-bias $k \to n$ prior averaging under Stone's consistency condition ($k \to \infty, k/n \to 0$)—succeeds in high dimensions *only* when observations concentrate near a low-dimensional **intrinsic manifold** ($d_{\mathrm{int}} \ll d$). Because brute-force $O(nd)$ query scans violate online latency budgets at scale, production vector retrieval pairs low-dimensional metric embeddings with Hierarchical Navigable Small World (`HNSW`, $O(\log n)$ graph hops) or Product-Quantized Inverted File (`IVF-PQ`) Approximate Nearest Neighbor indexes (Chapter 15).

## 6.2 Log-Space Naive Bayes, Mercer Kernel SVMs, and Gaussian Processes

When training samples $n$ are scarce relative to vocabulary or feature width $d$, **Naive Bayes** side-steps high-dimensional density estimation by factoring class-conditional likelihoods across conditionally independent coordinates: $P(\mathbf{x} \mid y = c) = \prod_{j=1}^d P(x_j \mid y = c)$ for $c \in \{1, \dots, K\}$. Compressing joint tabular parameters from $O(K \cdot 2^d)$ down to $O(Kd)$ yields an $O(nd)$ single-pass streaming estimator whose rapid $O(\log d)$ statistical convergence often beats logistic regression in tiny-$n$ regimes before discriminative asymptotics take over (Ng & Jordan, 2001). Continuous columns use **Gaussian Naive Bayes** ($x_j \mid y = c \sim \mathcal{N}(\mu_{cj}, \sigma_{cj}^2 + \epsilon_{\mathrm{var}})$), whereas discrete token or event counts $\mathbf{x} \in \mathbb{N}_0^V$ use **Multinomial Naive Bayes** with Dirichlet **Laplace / Lidstone smoothing** ($\alpha > 0$) so unseen class-feature pairs ($N_{cj} = 0$) never annihilate the product likelihood:

$$
\hat{\theta}_{cj} = \frac{N_{cj} + \alpha}{\sum_{v=1}^V N_{cv} + \alpha V}, \qquad \ell_c(\mathbf{x}) = \ln \hat{\pi}_c + \sum_{j=1}^V x_j \ln \hat{\theta}_{cj}
$$

Multiplying hundreds of raw probabilities underflows IEEE-754 `float64` straight to `0.0` ($\prod_{j=1}^{500} 0.05 = 0.0$); normalized class posteriors must therefore be evaluated exclusively in log-space via the `Log-Sum-Exp` identity of Chapter 1, $\ln P(y = c \mid \mathbf{x}) = \ell_c(\mathbf{x}) - \mathrm{LSE}\big(\boldsymbol{\ell}(\mathbf{x})\big)$. Because correlated tokens get counted repeatedly, Naive Bayes pushes raw posteriors toward $0$ and $1$, requiring post-hoc probability calibration (Chapter 7) whenever probability magnitudes drive expected-value decisions.

At the opposite geometric extreme, **Support Vector Machines (SVMs)** construct maximum-margin separating hyperplanes inside an implicit, potentially infinite-dimensional **Reproducing Kernel Hilbert Space (RKHS)** $\mathcal{H}$ via feature map $\phi: \mathbb{R}^d \to \mathcal{H}$. Given binary labels $y_i \in \{-1, +1\}$, canonical margin scaling $y_i(\langle \mathbf{w}, \phi(\mathbf{x}_i)\rangle + b) \ge 1$ achieves geometric margin $2 / \|\mathbf{w}\|_2$. Allowing overlapping classes via slack variables $\xi_i \ge 0$ defines the **Soft-Margin SVM Primal** (equivalent to $L_2$-penalized Hinge Loss $\xi_i = \max(0, 1 - y_i f(\mathbf{x}_i))$):

$$
\min_{\mathbf{w}, b, \boldsymbol{\xi}} \;\; \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^n \xi_i \qquad \text{s.t.} \quad y_i\big(\langle \mathbf{w}, \phi(\mathbf{x}_i)\rangle + b\big) \ge 1 - \xi_i, \;\; \xi_i \ge 0
$$

Introducing non-negative Lagrange multipliers $\alpha_i, \mu_i \ge 0$ and enforcing primal stationarity ($\mathbf{w} = \sum_{i=1}^n \alpha_i y_i \phi(\mathbf{x}_i)$, $\sum_{i=1}^n \alpha_i y_i = 0$, and $\alpha_i + \mu_i = C$) eliminates $\mathbf{w}$ and $\phi$ completely in favor of pairwise kernel evaluations $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j)\rangle_{\mathcal{H}}$, yielding the concave quadratic **Wolfe Dual**:

$$
\max_{\boldsymbol{\alpha} \in \mathbb{R}^n} \;\; \sum_{i=1}^n \alpha_i - \frac{1}{2}\sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \qquad \text{s.t.} \quad 0 \le \alpha_i \le C, \;\; \sum_{i=1}^n \alpha_i y_i = 0
$$

Karush-Kuhn-Tucker (KKT) complementary slackness—$\alpha_i[y_i f(\mathbf{x}_i) - 1 + \xi_i] = 0$ and $(C - \alpha_i)\xi_i = 0$—induces **support vector sparsity**: (1) interior well-classified points ($y_i f(\mathbf{x}_i) > 1, \xi_i = 0$) have $\alpha_i = 0$ and vanish completely from test-time inference $f(\mathbf{x}) = \sum_{i \in \mathcal{S}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$; (2) **free support vectors** ($0 < \alpha_i < C$) sit exactly on the margin boundary $y_i f(\mathbf{x}_i) = 1$ ($\xi_i = 0$) and determine intercept $b$; and (3) **bounded support vectors** ($\alpha_i = C$) violate or fall inside the margin ($\xi_i > 0$). By **Mercer's Theorem**, a symmetric function $K(\mathbf{x}, \mathbf{z})$ defines a valid RKHS inner product (guaranteeing a convex dual QP) if and only if every finite Gram matrix $\mathbf{K}_{ij} = K(\mathbf{x}_i, \mathbf{x}_j)$ is Positive Semi-Definite ($\mathbf{K} \succeq \mathbf{0}$):

| Mercer Kernel | Mathematical Definition $K(\mathbf{x}, \mathbf{z})$ | Implicit RKHS Dimension | Mercer Positivity & Inductive Bias |
| :--- | :--- | :--- | :--- |
| **Linear** | $\mathbf{x}^\top \mathbf{z}$ | $d$ (primal space) | Always PSD; use $O(nd)$ primal solver on sparse high-$d$ text/genomics. |
| **Polynomial** | $(\gamma\,\mathbf{x}^\top \mathbf{z} + r)^p$ | $\binom{d + p}{p}$ monomials | Requires $\gamma > 0, r \ge 0, p \in \mathbb{N}$ for guaranteed PSD non-negative binomial weights. |
| **Gaussian RBF** | $\exp\!\big(-\gamma \lVert\mathbf{x} - \mathbf{z}\rVert_2^2\big)$ | $\infty$ ($C^\infty$ smooth) | PSD for $\gamma > 0$; large $\gamma$ memorizes spiky islands, small $\gamma \to$ linear. |
| **Laplacian (Matérn-1/2)** | $\exp\!\big(-\gamma \lVert\mathbf{x} - \mathbf{z}\rVert_2\big)$ | $\infty$ ($C^0$ rough paths) | PSD for $\gamma > 0$; models non-smooth spatial or physical transitions cleanly. |

Exact kernel SVMs hit an operational wall above $n \approx 30{,}000$: storing $\mathbf{K}$ requires $O(n^2)$ memory, dual QP solvers scale between $O(n^2)$ and $O(n^3)$, and noisy overlapping classes force $n_{\mathrm{SV}} = \Theta(n)$ support vectors ($O(n_{\mathrm{SV}} d)$ latency per query). Above that threshold, **Random Fourier Features (`RFF`)** (Rahimi & Recht, 2007) invoke Bochner's theorem to approximate shift-invariant RBF kernels explicitly via $\mathbf{z}(\mathbf{x}) = \sqrt{2 / D}\cos(\mathbf{W}\mathbf{x} + \mathbf{b}) \in \mathbb{R}^D$ with $\mathbf{W}_{ij} \sim \mathcal{N}(0, 2\gamma)$ and uniform random phase $\mathbf{b} \sim \mathcal{U}(0, 2\pi)^D$, satisfying $\mathbb{E}[\mathbf{z}(\mathbf{x})^\top \mathbf{z}(\mathbf{x}')] = \exp(-\gamma\|\mathbf{x} - \mathbf{x}'\|_2^2)$ while restoring $O(n D)$ training and $O(D)$ inference via a primal linear SVM.

When closed-form epistemic uncertainty matters more than scale, **Gaussian Processes (GPs)** place a non-parametric prior $f \sim \mathcal{GP}\big(0, K(\cdot, \cdot)\big)$ directly over function space under Gaussian observation noise $y_i = f(\mathbf{x}_i) + \epsilon_i$ ($\epsilon_i \sim \mathcal{N}(0, \sigma_n^2)$). Conditioning the joint multivariate Gaussian of training targets $\mathbf{y}$ and test value $f(\mathbf{x}_*)$ with query kernel vector $\mathbf{k}_* = [K(\mathbf{x}_1, \mathbf{x}_*), \dots, K(\mathbf{x}_n, \mathbf{x}_*)]^\top$ yields exact posterior predictive distribution $\mathcal{N}\big(\mu_*(\mathbf{x}_*), \sigma_*^2(\mathbf{x}_*)\big)$:

$$
\mu_*(\mathbf{x}_*) = \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I}_n)^{-1}\mathbf{y}, \qquad \sigma_*^2(\mathbf{x}_*) = K(\mathbf{x}_*, \mathbf{x}_*) - \mathbf{k}_*^\top (\mathbf{K} + \sigma_n^2 \mathbf{I}_n)^{-1}\mathbf{k}_*
$$

Posterior variance $\sigma_*^2(\mathbf{x}_*)$ collapses near observed points and inflates smoothly back toward prior variance $K(\mathbf{x}_*, \mathbf{x}_*)$ in unexplored regions, powering small-budget Bayesian active learning. Because Cholesky factorization $\mathbf{L}\mathbf{L}^\top = \mathbf{K} + \sigma_n^2 \mathbf{I}_n$ costs $O(n^3)$ FLOPs and $O(n^2)$ RAM, exact GPs remain restricted to $n \lesssim 10^4$, giving way at larger scales to sparse variational inducing-point approximations ($O(n m^2)$ for $m \ll n$ landmarks).

## 6.3 Probabilistic Clustering, Spectral Projections, and Manifold Traps

Unsupervised learning splits operationally into **cluster partitioning** (recovering latent subpopulations) and **dimensionality reduction** (compressing noisy coordinates onto low-dimensional representations). Every method encodes an unforgiving geometric hypothesis:

| Unsupervised Method | Time / RAM Complexity | Core Geometric Assumption | Critical Knobs | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- |
| **K-Means++** | $O(nkdi)$, $O((n+k)d)$ | Equal-radius isotropic Euclidean spheres | Cluster count $k$ | Bisects elongated/non-convex manifolds; centroids pulled by outliers. |
| **GMM (via EM)** | $O(nkd^2 i + ikd^3)$, $O(nk + kd^2)$ | Soft elliptical Gaussian mixture components | $k$, covariance form, $\epsilon_{\mathrm{reg}}$ | Singular covariance blowup without diagonal jitter $\epsilon_{\mathrm{reg}}\mathbf{I}_d$. |
| **Ward Hierarchical** | $O(n^2 \log n)$, $O(n^2)$ | Nested variance-minimizing dendrogram | Linkage, cut threshold | Quadratic $O(n^2)$ pairwise matrix exhausts RAM past $n \approx 5 \times 10^4$. |
| **DBSCAN / HDBSCAN** | $O(n \log n)$ low-$d$; $O(n^2)$ high-$d$ | Contiguous high-density valleys + noise (`-1`) | `min_samples` (+ $\varepsilon$) | Fixed-radius DBSCAN fails across variable-density clusters. |
| **Thin SVD-PCA** | $O(ndk)$ randomized SVD | Orthogonal linear variance subspace | Rank $k$ / variance ratio | Cannot unroll curved nonlinear manifolds; unit-scale sensitive. |
| **t-SNE / UMAP** | $O(n \log n)$ via ANN / trees | Local conditional / fuzzy simplicial neighborhood | `perplexity` / `n_neighbors` | **Global inter-cluster distances & visual cluster areas are meaningless.** |

Lloyd's **K-Means** coordinate descent alternates hard Voronoi assignment with centroid averaging to reduce non-convex inertia $J = \sum_{c=1}^k \sum_{\mathbf{x}_i \in C_c} \|\mathbf{x}_i - \boldsymbol{\mu}_c\|_2^2$; seeding centroids sequentially with probability proportional to squared distance $D(\mathbf{x})^2$ from already chosen centers (**K-Means++**) guarantees $O(\log k)$-competitive expected inertia. When clusters overlap or stretch along tilted correlation axes, **Gaussian Mixture Models (GMMs)** specify $p(\mathbf{x} \mid \boldsymbol{\Theta}) = \sum_{c=1}^k \pi_c\,\mathcal{N}(\mathbf{x} \mid \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)$. Introducing an auxiliary per-point variational distribution $q_i(z_i = c)$ over latent cluster assignments and applying Jensen's inequality to $\ln \sum_{c=1}^k q_i(c)\frac{p(\mathbf{x}_i, z_i = c \mid \boldsymbol{\Theta})}{q_i(c)}$ yields the **Evidence Lower Bound (ELBO)**—the exact variational foundation that Chapter 10 generalizes to amortized continuous neural latents in Variational Autoencoders (`VAE`s):

$$
\ln p(\mathbf{x}_i \mid \boldsymbol{\Theta}) \ge \sum_{c=1}^k q_i(c)\ln\frac{\pi_c\,\mathcal{N}(\mathbf{x}_i \mid \boldsymbol{\mu}_c, \boldsymbol{\Sigma}_c)}{q_i(c)} = \ln p(\mathbf{x}_i \mid \boldsymbol{\Theta}) - D_{\mathrm{KL}}\!\big(q_i \parallel p(z_i \mid \mathbf{x}_i, \boldsymbol{\Theta})\big)
$$

**Expectation-Maximization (EM)** ascends marginal log-likelihood monotonically by alternating an **E-step**—setting $q_i(c) = \gamma_{ic} = P(z_i = c \mid \mathbf{x}_i, \boldsymbol{\Theta}^{(t)})$ to drive $D_{\mathrm{KL}}$ identically to zero so the lower bound touches $\ln p(\mathbf{x}_i \mid \boldsymbol{\Theta}^{(t)})$—with a closed-form **M-step** updating $\pi_c = N_c / n$, $\boldsymbol{\mu}_c = \frac{1}{N_c}\sum_{i=1}^n \gamma_{ic}\mathbf{x}_i$, and regularized covariance $\boldsymbol{\Sigma}_c = \frac{1}{N_c}\sum_{i=1}^n \gamma_{ic}(\mathbf{x}_i - \boldsymbol{\mu}_c)(\mathbf{x}_i - \boldsymbol{\mu}_c)^\top + \epsilon_{\mathrm{reg}}\mathbf{I}_d$ ($N_c = \sum_i \gamma_{ic}$), using Bayesian Information Criterion (BIC) to choose $k$. When clusters trace non-convex ribbons amid background noise without a known $k$, **HDBSCAN** replaces DBSCAN's brittle single radius $\varepsilon$ by constructing a mutual-reachability Minimum Spanning Tree and extracting variable-density clusters with maximal persistence across the density hierarchy while labeling isolated points `-1`.

```mermaid
flowchart TD
    A["Unlabeled Feature Matrix X (n x d)"] --> B{"Objective: Representation or Partitioning?"}
    B -->|"Dimensionality Reduction"| C{"Downstream Consumer?"}
    C -->|"ML Feature Pipeline / Denoising / Decorrelation"| D["Standardize -> Thin SVD-PCA (Keep 90-99% Variance)"]
    C -->|"2D Human Visual Inspection Only"| E["PCA to 50-D -> UMAP or t-SNE (Sweep n_neighbors / perplexity)"]
    B -->|"Cluster Partitioning"| F{"Known k & Convex / Elliptical Clusters?"}
    F -->|"Yes: Hard Spherical vs. Soft Elliptical"| G["Standardize -> K-Means++ (Spherical) or GMM via EM (Elliptical + BIC)"]
    F -->|"No: Unknown k, Noise Outliers, Non-Convex Shapes"| H["PCA to d <= 30 -> HDBSCAN (or DBSCAN if Uniform Density)"]
```

For linear dimensionality reduction on centered $\mathbf{X}_c \in \mathbb{R}^{n \times d}$, the orthogonal trace decomposition $\|\mathbf{X}_c\|_F^2 = \|\mathbf{X}_c \mathbf{V}_k\|_F^2 + \|\mathbf{X}_c - \mathbf{X}_c \mathbf{V}_k \mathbf{V}_k^\top\|_F^2$ proves that **maximizing projected sample variance** $\mathrm{tr}(\mathbf{V}_k^\top \hat{\boldsymbol{\Sigma}}\mathbf{V}_k)$ over orthonormal $\mathbf{V}_k \in \mathbb{R}^{d \times k}$ is identical to **minimizing Frobenius reconstruction error**—solved without forming $\mathbf{X}_c^\top \mathbf{X}_c$ via the top-$k$ right singular vectors of Thin SVD $\mathbf{X}_c = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ (Chapter 1).

### Worked Numerical Example 6.1 — SVD-PCA Variance Retention and Frobenius Error

Suppose a standardized, centered sensor matrix $\mathbf{X}_c \in \mathbb{R}^{101 \times 4}$ ($n - 1 = 100$) yields singular values $\boldsymbol{\sigma} = (20, 10, 2, 1)$. Total squared Frobenius norm equals $\|\mathbf{X}_c\|_F^2 = 20^2 + 10^2 + 2^2 + 1^2 = 400 + 100 + 4 + 1 = 505$, corresponding to sample covariance eigenvalues $\lambda_j = \sigma_j^2 / 100 = (4.00, 1.00, 0.04, 0.01)$ and total variance $\mathrm{tr}(\hat{\boldsymbol{\Sigma}}) = 5.05$. Truncating to $k = 2$ principal axes (`Z_2 = U[:, :2] * s[:2]`) retains $\frac{400 + 100}{505} = \frac{100}{101} \approx \mathbf{99.01\%}$ of total variance ($79.21\%$ on PC1 and $19.80\%$ on PC2). By Eckart-Young optimality, no rank-$2$ matrix achieves smaller squared reconstruction error than $\widehat{\mathbf{X}}_2 = \mathbf{X}_c \mathbf{V}_2 \mathbf{V}_2^\top$, whose exact residual energy equals the discarded tail singular values $\|\mathbf{X}_c - \widehat{\mathbf{X}}_2\|_F^2 = \sigma_3^2 + \sigma_4^2 = 4 + 1 = \mathbf{5.0}$ (per-coordinate RMS error $\sqrt{5.0 / 404} \approx 0.1112$).

When data lies on a curved nonlinear manifold intended strictly for **2D human visual inspection**, **t-SNE** converts high-$d$ Euclidean distances into local Gaussian conditionals $p_{j\mid i}$ (controlled by `perplexity`) and matches them in 2D via heavy-tailed Student-$t_1$ Cauchy affinities $q_{ij} \propto (1 + \|\mathbf{y}_i - \mathbf{y}_j\|_2^2)^{-1}$ whose inverse-square tails alleviate high-dimensional volume crowding, whereas **UMAP** minimizes fuzzy simplicial cross-entropy at higher throughput with out-of-sample `.transform()` projection. Neither algorithm preserves global metric geometry.

## 6.4 Anomaly Isolation and Biased Matrix Factorization

Estimating full multivariate densities to flag rare anomalies fails rapidly as $d$ grows. **Isolation Forest** (Liu et al., 2008) inverts the problem: building $T$ random axis-parallel binary partition trees over subsamples of size $\psi$ (default $\psi = 256$), scarce extremal outliers isolate near the root ($h(\mathbf{x}) \ll c(\psi)$) whereas normal points require deep cuts. Normalizing expected root-to-leaf path length $\mathbb{E}[h(\mathbf{x})]$ by the average unsuccessful Binary Search Tree depth $c(\psi)$ produces a scale-free anomaly score in $(0, 1]$:

$$
c(\psi) = 2 H_{\psi - 1} - \frac{2(\psi - 1)}{\psi}, \qquad s(\mathbf{x}, \psi) = 2^{-\frac{\mathbb{E}[h(\mathbf{x})]}{c(\psi)}} \in (0, 1]
$$

where $H_m = \sum_{i=1}^m \frac{1}{i}$ is the $m$-th harmonic number. Scores $s \to 1$ flag isolated anomalies in linear $O(T \psi \log \psi)$ time, though axis-parallel cuts can miss anomalies tucked inside diagonal correlation valleys (where low-$d$ Minimum Covariance Determinant Mahalanobis ellipsoids or compact One-Class RBF-SVMs excel).

Finally, in sparse recommender logs where observed user-item interactions $\Omega \subset \{1, \dots, N_u\} \times \{1, \dots, N_i\}$ cover $< 1\%$ of pairs, **Biased Collaborative Matrix Factorization** fits user/item biases $(b_u, b_i)$ and rank-$k$ latent factors $\mathbf{u}_u, \mathbf{v}_i \in \mathbb{R}^k$ **strictly over observed pairs $(u, i) \in \Omega$** (never zero-imputing missing entries into dense SVD, which falsely treats unseen items as actively disliked):

$$
\min_{\mathbf{U}, \mathbf{V}, \mathbf{b}} \sum_{(u,i) \in \Omega} \big(r_{ui} - \mu - b_u - b_i - \mathbf{u}_u^\top \mathbf{v}_i\big)^2 + \lambda \sum_u \big(\|\mathbf{u}_u\|_2^2 + b_u^2\big) + \lambda \sum_i \big(\|\mathbf{v}_i\|_2^2 + b_i^2\big)
$$

While jointly non-convex, fixing item parameters $(\mathbf{V}, \mathbf{b}_{\mathrm{item}})$ decouples all $N_u$ users into independent, embarrassingly parallel $(k + 1) \times (k + 1)$ Ridge regressions (**Alternating Least Squares, ALS**), extending directly to confidence-weighted implicit feedback while requiring hybrid content towers or bandit exploration to serve cold-start users and items outside $\Omega$.

### Listing 6.1 — Thin-SVD PCA, K-Means++, Log-Space Multinomial NB, and Biased ALS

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
    reg_lambda: float = 0.5,
    n_epochs: int = 15,
    val_user_ids: np.ndarray | None = None,
    val_item_ids: np.ndarray | None = None,
    val_ratings: np.ndarray | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Biased ALS collaborative filtering (mu + b_u + b_i + u_u^T v_i) over deduplicated pairs Omega."""
    rng = np.random.default_rng(seed)
    pairs, inv = np.unique(np.column_stack([user_ids, item_ids]), axis=0, return_inverse=True)
    u_obs, i_obs = pairs[:, 0], pairs[:, 1]
    r_obs = np.bincount(inv, weights=ratings) / np.bincount(inv)

    mu = float(np.mean(r_obs))
    b_u = np.zeros(n_users, dtype=np.float64)
    b_i = np.zeros(n_items, dtype=np.float64)
    U = 0.1 * rng.standard_normal((n_users, rank))
    V = 0.1 * rng.standard_normal((n_items, rank))
    eye_kp1 = reg_lambda * np.eye(rank + 1)

    for _ in range(n_epochs):
        for u in range(n_users):
            mask = u_obs == u
            if np.any(mask):
                V_aug = np.column_stack([np.ones(int(np.sum(mask))), V[i_obs[mask]]])
                rhs = r_obs[mask] - mu - b_i[i_obs[mask]]
                sol = np.linalg.solve(V_aug.T @ V_aug + eye_kp1, V_aug.T @ rhs)
                b_u[u], U[u] = float(sol[0]), sol[1:]
        for i in range(n_items):
            mask = i_obs == i
            if np.any(mask):
                U_aug = np.column_stack([np.ones(int(np.sum(mask))), U[u_obs[mask]]])
                rhs = r_obs[mask] - mu - b_u[u_obs[mask]]
                sol = np.linalg.solve(U_aug.T @ U_aug + eye_kp1, U_aug.T @ rhs)
                b_i[i], V[i] = float(sol[0]), sol[1:]

    train_preds = mu + b_u[u_obs] + b_i[i_obs] + np.sum(U[u_obs] * V[i_obs], axis=1)
    train_rmse = float(np.sqrt(np.mean((r_obs - train_preds) ** 2)))
    if val_user_ids is not None and val_item_ids is not None and val_ratings is not None:
        val_preds = mu + b_u[val_user_ids] + b_i[val_item_ids] + np.sum(U[val_user_ids] * V[val_item_ids], axis=1)
        val_rmse = float(np.sqrt(np.mean((val_ratings - val_preds) ** 2)))
    else:
        val_rmse = train_rmse
    return U, V, b_u, b_i, train_rmse, val_rmse


if __name__ == "__main__":
    rng = np.random.default_rng(19)
    blobs = np.vstack([rng.normal(-3.0, 0.6, (80, 6)), rng.normal(3.0, 0.6, (80, 6))])
    z2, vk, evr = svd_pca(blobs, k=2)
    _, km_labels, _ = kmeans_plusplus(z2, k=2)
    log_p = multinomial_nb_log_proba(rng.poisson(2, (60, 10)), np.repeat([0, 1], 30), rng.poisson(2, (8, 10)))

    n_u, n_it, r_true = 36, 30, 2
    U_gt, V_gt = rng.normal(0.0, 0.6, (n_u, r_true)), rng.normal(0.0, 0.6, (n_it, r_true))
    bu_gt, bi_gt = rng.normal(0.0, 0.4, n_u), rng.normal(0.0, 0.4, n_it)
    all_u, all_i = np.meshgrid(np.arange(n_u), np.arange(n_it), indexing="ij")
    perm = rng.permutation(n_u * n_it)[:500]
    u_uniq, i_uniq = all_u.ravel()[perm], all_i.ravel()[perm]
    r_uniq = 3.2 + bu_gt[u_uniq] + bi_gt[i_uniq] + np.sum(U_gt[u_uniq] * V_gt[i_uniq], axis=1) + rng.normal(0.0, 0.1, 500)
    _, _, _, _, tr_rmse, va_rmse = als_matrix_factorization(
        u_uniq[:400], i_uniq[:400], r_uniq[:400], n_u, n_it, rank=2, reg_lambda=0.5,
        val_user_ids=u_uniq[400:], val_item_ids=i_uniq[400:], val_ratings=r_uniq[400:],
    )
    assert evr[0] > 0.85 and len(np.unique(km_labels)) == 2 and np.allclose(np.sum(np.exp(log_p), axis=1), 1.0)
    assert tr_rmse < 0.20 and va_rmse < 0.30
```

> **Production Postmortem — Reading Global Cluster Distances Out of t-SNE and UMAP Plots:** A growth-engineering team built an automated B2B churn-intervention service by projecting $250{,}000$ unscaled account records ($d = 42$ telemetry features) into two dimensions with `t-SNE` (`perplexity = 8`) and fitting `K-Means` ($k = 12$) directly on the 2D scatter coordinates. Executives flagged two compact 2D islands located on opposite corners of the plot as "polar-opposite enterprise personas" and launched \$400,000 in tailored retention discounts, yet holdout tracking recorded zero uplift and erratic weekly cluster reassignment. Reconstructing pairwise distances in the raw $42$-dimensional table showed why the visual segmentation was illusory: `annual_contract_usd` ($\sigma \approx 185{,}000$) had never been standardized, drowning out $41$ unit-interval engagement ratios in the Euclidean neighbor graph, while `perplexity = 8` fractured a smooth renewal-size continuum into disconnected local micro-clumps. Because `t-SNE` and `UMAP` equalize local neighborhood entropy and discard global metric scale, **visual inter-cluster distances and 2D cluster areas carry zero quantitative meaning**—the two "opposite-corner" islands differed by less than $0.3\sigma$ in standardized feature space and landed across the canvas purely from random 2D initialization. Standardizing via `RobustScaler`, projecting to $d = 18$ via Thin SVD-PCA ($96\%$ variance retained), clustering in metric PCA space with `HDBSCAN` / BIC-selected `GMM`, and restricting `UMAP` strictly to read-only dashboard overlays stabilized weekly cohort assignments above $0.91$ Adjusted Rand Index.

## Key Engineering Takeaways

1. **Scale Coordinates and Respect Distance Concentration:** High-dimensional Euclidean contrast collapses unless signal concentrates on an intrinsic manifold ($d_{\mathrm{int}} \ll d$); standardize features inside training folds before any KNN, SVM, PCA, or clustering step, and serve large neighbor indexes via `HNSW` or `IVF-PQ`.
2. **Log-Space Posteriors and Primal Kernel Scaling:** Evaluate Naive Bayes posteriors via `Log-Sum-Exp` with Laplace smoothing ($\alpha > 0$); enforce Mercer positivity ($\gamma > 0, r \ge 0, p \in \mathbb{N}$) on SVM duals; approximate RBF kernels past $n \approx 30{,}000$ via Random Fourier Features with random phase $\mathbf{b} \sim \mathcal{U}(0, 2\pi)^D$; and reserve $O(n^3)$ exact Gaussian Processes for $n \lesssim 10^4$ epistemic uncertainty tasks.
3. **Cluster in Metric Space, Never on 2D t-SNE Projections:** Use Thin SVD-PCA for variance-optimal linear compression, `GMM` via regularized EM ($\boldsymbol{\Sigma}_c + \epsilon_{\mathrm{reg}}\mathbf{I}_d$) or `HDBSCAN` for elliptical/variable-density partitions, `Isolation Forest` for linear-time tabular anomaly scoring, and sparse-$\Omega$ Biased `ALS` (paired with cold-start content features) for collaborative filtering.

Building an expressive classifier, regressor, or ranker across Chapters 4–6 solves only half of a production prediction problem: raw margins, tree leaf frequencies, and Naive Bayes log-odds rarely correspond to honest physical probabilities or valid finite-sample prediction intervals, nor do random cross-sectional splits survive temporal autocorrelation or demographic base-rate disparities. Chapter 7 closes Part II by establishing strictly proper probability calibration, distribution-free Conformal Prediction, right-censored survival analysis, purged walk-forward forecasting, and the mathematical impossibility boundaries of algorithmic fairness.

## Exercises

**Exercise 6.1 (High-Dimensional Volume Depletion and Random Fourier Feature Scaling):** (a) Compute the exact volume ratio $V_{\mathrm{sphere}}(d) / V_{\mathrm{cube}}(d) = \frac{\pi^{d/2}}{2^d \Gamma(d/2 + 1)}$ of a unit-radius Euclidean ball inside $[-1, 1]^d$ at $d = 4$ and $d = 10$, and evaluate the fraction $1 - (1 - \epsilon)^d$ of a $50$-dimensional ball's volume contained inside its outer $\epsilon = 0.05$ boundary shell. (b) An RBF-SVM with bandwidth $\gamma = 0.5$ trained on $n = 200{,}000$ vectors in $\mathbb{R}^{64}$ retains $n_{\mathrm{SV}} = 50{,}000$ support vectors. Compare the dominant multiply-accumulate operations per test query of exact dual kernel scoring against a $D = 1{,}024$-dimensional Random Fourier Feature (`RFF`) primal linear classifier $\mathbf{z}(\mathbf{x}) = \sqrt{2 / D}\cos(\mathbf{W}\mathbf{x} + \mathbf{b})$, stating the exact sampling distributions required for $\mathbf{W}$ and $\mathbf{b}$.

**Exercise 6.2 (Isolation Forest Path-Length Scoring and GMM E-Step Responsibility):** (a) In an Isolation Forest configured with subsample size $\psi = 256$ (using harmonic sum $H_{255} = 6.1243$), compute the normalizing Binary Search Tree depth $c(256)$ and evaluate the anomaly score $s(\mathbf{x}, 256)$ for an isolated fraud record with mean path length $\mathbb{E}[h(\mathbf{x}_{\mathrm{anom}})] = 2.1$ versus an inlier record with $\mathbb{E}[h(\mathbf{x}_{\mathrm{norm}})] = 10.2$. (b) For a 1D two-component Gaussian Mixture Model with mixing weights and parameters $(\pi_1 = 0.8, \mu_1 = 0.0, \sigma_1^2 = 1.0)$ and $(\pi_2 = 0.2, \mu_2 = 3.0, \sigma_2^2 = 4.0)$, derive the exact E-step posterior responsibility $\gamma_2(x) = P(z = 2 \mid x)$ at $x = 3.0$, and prove why omitting diagonal jitter $\epsilon_{\mathrm{reg}}\mathbf{I}_d$ in the M-step allows marginal log-likelihood to diverge to $+\infty$ when a component centers on a single data point.

**Exercise 6.3 (Biased ALS Ridge Normal Equations and Cold-Start Hybridization):** Starting from the regularized Biased Matrix Factorization objective over observed set $\Omega$, hold all item biases $\{b_i\}$, item embeddings $\{\mathbf{v}_i\}$, and global mean $\mu$ fixed, and derive the exact $(k + 1) \times (k + 1)$ linear system solved for user $u$'s augmented parameter vector $\tilde{\mathbf{u}}_u = [b_u, \mathbf{u}_u^\top]^\top \in \mathbb{R}^{k+1}$ during one `ALS` sweep (verifying correspondence with `Listing 6.1`). Then determine the exact prediction pure Biased ALS produces for a newly launched item $i_{\mathrm{new}} \notin \Omega$, and design a hybrid architecture that preserves personalized ranking on cold-start catalog items.
