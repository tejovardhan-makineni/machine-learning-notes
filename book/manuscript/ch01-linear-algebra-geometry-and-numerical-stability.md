# Chapter 1: The Geometry of Data and Floating-Point Reality

At 02:15 UTC during an automated nightly retrain of a dynamic pricing engine, a newly added promotional feature—`discounted_unit_price_usd`, differing from `base_unit_price_usd` only during a four-hour flash sale—caused predicted price elasticities across twelve thousand SKUs to oscillate between $+4.8 \times 10^5$ and $-4.8 \times 10^5$. No exception had been thrown by the training pipeline, no `NaN` value appeared in the serialized checkpoint, and schema checks confirmed every input column contained finite IEEE-754 `float32` numbers. What failed was an elementary linear-algebraic invariant colliding with finite-precision hardware: the pipeline solved ordinary least squares by forming the explicit Gram matrix $\mathbf{X}^\top\mathbf{X}$ in single precision before calling a matrix inverse. While the raw design matrix $\mathbf{X}$ had a recoverable condition number of $\kappa(\mathbf{X}) \approx 1.4 \times 10^4$, multiplying $\mathbf{X}^\top$ by $\mathbf{X}$ squared that condition number to $\kappa(\mathbf{X}^\top\mathbf{X}) \approx 2.0 \times 10^8$—exceeding the $7.2$ decimal digits representable by a 23-bit `float32` mantissa and obliterating the subspace distinguishing the two price columns. Switching the solver to a thin Singular Value Decomposition (`SVD`) over the un-squared matrix $\mathbf{X}$ restored seven-figure revenue stability without dropping a single row.

Every forward pass, low-rank fine-tuning adapter, attention projection, and second-order curvature step in modern machine learning operates at this exact boundary between continuous Euclidean geometry and discrete floating-point arithmetic. Mastering linear algebra for production AI therefore requires more than memorizing matrix identities on real numbers $\mathbb{R}$; it demands understanding how inner products, orthogonal factorizations, singular spectra, vector-Jacobian products, and IEEE-754 exponent-mantissa budgets interact inside real silicon.

## 1.1 Vector Spaces, Inner Products, and Norm Geometry

Let $\mathbb{R}^d$ denote the $d$-dimensional real coordinate space whose elements are column vectors $\mathbf{x} = [x_1, x_2, \dots, x_d]^\top$. A set of vectors $\{\mathbf{v}_1, \dots, \mathbf{v}_k\} \subset \mathbb{R}^d$ is *linearly independent* when the homogeneous combination $\sum_{i=1}^k c_i \mathbf{v}_i = \mathbf{0}$ admits only the trivial solution $c_1 = \dots = c_k = 0$. Their linear span $\mathrm{span}(\mathbf{v}_1, \dots, \mathbf{v}_k) = \{\sum_{i=1}^k c_i \mathbf{v}_i : c_i \in \mathbb{R}\}$ defines a subspace $\mathcal{S} \subseteq \mathbb{R}^d$, and any maximally independent spanning set forms a basis whose cardinality equals $\dim(\mathcal{S})$. When feature columns in a tabular matrix or hidden channels in a neural representation become nearly linearly dependent, coordinate representations along those basis vectors lose uniqueness under minuscule perturbations.

Geometric structure enters $\mathbb{R}^d$ through the Euclidean inner product $\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^\top\mathbf{y} = \sum_{j=1}^d x_j y_j$, which induces Euclidean length $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top\mathbf{x}}$ and angular alignment through the Cauchy-Schwarz inequality:

$$
|\mathbf{x}^\top\mathbf{y}| \le \|\mathbf{x}\|_2 \|\mathbf{y}\|_2, \qquad \cos\theta = \frac{\mathbf{x}^\top\mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]
$$

Two vectors are orthogonal ($\mathbf{x} \perp \mathbf{y}$) whenever $\mathbf{x}^\top\mathbf{y} = 0$. Stacking $d$ mutually orthonormal vectors into the columns of a square matrix $\mathbf{Q} \in \mathbb{R}^{d \times d}$ yields an *orthogonal matrix* satisfying $\mathbf{Q}^\top\mathbf{Q} = \mathbf{Q}\mathbf{Q}^\top = \mathbf{I}_d$. Orthogonal transformations act as rigid rotations and reflections: they preserve inner products ($\langle \mathbf{Q}\mathbf{x}, \mathbf{Q}\mathbf{y} \rangle = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}^\top\mathbf{y}$), preserve Euclidean norms ($\|\mathbf{Q}\mathbf{x}\|_2 = \|\mathbf{x}\|_2$), invert by simple transposition ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$), and introduce zero numerical error amplification because every singular value equals unity ($\kappa(\mathbf{Q}) = 1$). This isometric property explains why numerically stable solvers (Householder QR, SVD), Rotary Position Embeddings (`RoPE`, Chapter 12), and orthogonalized momentum updates (`Muon`, Chapter 8) build their updates around orthogonal operators.

Beyond Euclidean distance, a general norm $\|\cdot\|: V \to [0, \infty)$ is any functional satisfying strict positive definiteness ($\|\mathbf{x}\| = 0 \iff \mathbf{x} = \mathbf{0}$), absolute homogeneity ($\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$), and the triangle inequality ($\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$). Choosing a norm shapes the geometry of regularization penalties, robustness constraints, and low-rank matrix approximations across machine learning.

| Norm | Mathematical Definition | Unit-Ball Geometry / Spectral Form | Primary Machine Learning and Systems Role |
| :--- | :--- | :--- | :--- |
| **$L_1$ (Manhattan)** | $\lVert\mathbf{x}\rVert_1 = \sum_{j=1}^d \lvert x_j \rvert$ | Polyhedral cross-polytope with sharp axis-aligned vertices; non-smooth at $x_j = 0$. | Lasso sparsity (Chapter 4), robust median/MAE regression, probability simplex constraints. |
| **$L_2$ (Euclidean)** | $\lVert\mathbf{x}\rVert_2 = \left(\sum_{j=1}^d x_j^2\right)^{1/2}$ | Smooth isotropic hypersphere; rotationally invariant under $\mathbf{Q} \in O(d)$. | Ridge shrinkage, MSE loss, cosine retrieval normalization (Chapter 15), `RMSNorm` scaling. |
| **$L_\infty$ (Chebyshev)** | $\lVert\mathbf{x}\rVert_\infty = \max_{1 \le j \le d} \lvert x_j \rvert$ | Axis-aligned hypercube $[-1, 1]^d$ controlled solely by peak coordinate magnitude. | Adversarial robustness boxes, symmetric block-quantization absmax scaling (`FP8`/`INT4`, Chapter 16). |
| **Frobenius** | $\lVert\mathbf{A}\rVert_F = \left(\sum_{i,j} A_{ij}^2\right)^{1/2}$ | Entrywise Euclidean norm; equals $\sqrt{\mathrm{tr}(\mathbf{A}^\top\mathbf{A})} = \sqrt{\sum_{i=1}^r \sigma_i^2}$. | Weight decay on linear layers, matrix completion, and `LoRA` adapter rank truncation (Chapter 14). |
| **Spectral (Operator $L_2$)** | $\lVert\mathbf{A}\rVert_2 = \sup_{\lVert\mathbf{x}\rVert_2 = 1} \lVert\mathbf{A}\mathbf{x}\rVert_2$ | Maximum directional stretch factor; equals largest singular value $\sigma_{\max}(\mathbf{A})$. | Layer Lipschitz bounds, gradient explosion analysis (Chapter 9), optimization step-size ceilings. |

## 1.2 Subspaces, Orthogonal Projections, and Positive Semi-Definite Matrices

Consider an overdetermined linear model seeking to approximate target vector $\mathbf{y} \in \mathbb{R}^n$ within the column space $\mathcal{C}(\mathbf{X}) = \{\mathbf{X}\mathbf{w} : \mathbf{w} \in \mathbb{R}^d\} \subseteq \mathbb{R}^n$ of a full-column-rank design matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n \ge d$). Minimizing the Euclidean residual $\|\mathbf{y} - \hat{\mathbf{y}}\|_2$ requires the error vector $\mathbf{r} = \mathbf{y} - \hat{\mathbf{y}}$ to stand orthogonal to every column of $\mathbf{X}$, yielding $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\hat{\mathbf{w}}) = \mathbf{0}$ and the orthogonal projection operator $\boldsymbol{\Pi}_{\mathcal{C}(\mathbf{X})}$:

$$
\hat{\mathbf{y}} = \boldsymbol{\Pi}_{\mathcal{C}(\mathbf{X})}\mathbf{y} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}
$$

Whenever an orthonormal basis $\mathbf{U} \in \mathbb{R}^{n \times k}$ ($\mathbf{U}^\top\mathbf{U} = \mathbf{I}_k$) for the subspace is available, $(\mathbf{U}^\top\mathbf{U})^{-1}$ collapses to $\mathbf{I}_k$ and the projector simplifies to $\boldsymbol{\Pi}_{\mathcal{C}(\mathbf{U})} = \mathbf{U}\mathbf{U}^\top$. Every orthogonal projector is both symmetric ($\boldsymbol{\Pi}^\top = \boldsymbol{\Pi}$) and idempotent ($\boldsymbol{\Pi}^2 = \boldsymbol{\Pi}$): projecting an already projected vector leaves it unchanged, and all eigenvalues of $\boldsymbol{\Pi}$ lie strictly in $\{0, 1\}$.

For an arbitrary rectangular matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$, its rank $r = \mathrm{rank}(\mathbf{A}) \le \min(m, n)$ equals both $\dim(\mathcal{C}(\mathbf{A}))$ and $\dim(\mathcal{C}(\mathbf{A}^\top))$. The *Rank-Nullity Theorem* connects the dimension of the row space to the nullspace $\mathcal{N}(\mathbf{A}) = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$:

$$
\mathrm{rank}(\mathbf{A}) + \dim(\mathcal{N}(\mathbf{A})) = n, \qquad \mathbb{R}^n = \mathcal{C}(\mathbf{A}^\top) \oplus \mathcal{N}(\mathbf{A}), \qquad \mathbb{R}^m = \mathcal{C}(\mathbf{A}) \oplus \mathcal{N}(\mathbf{A}^\top)
$$

Whenever $r < n$—as occurs in collinear tabular datasets and overparameterized neural layers—$\dim(\mathcal{N}(\mathbf{A})) = n - r > 0$, so adding any nullspace component $\mathbf{z} \in \mathcal{N}(\mathbf{A})$ to parameter vector $\mathbf{x}$ leaves predictions $\mathbf{A}(\mathbf{x} + \mathbf{z}) = \mathbf{A}\mathbf{x}$ invariant. Explicit regularization or minimum-norm pseudoinversion is therefore essential to select a unique, stable solution.

Symmetry and non-negative curvature come together in *Positive Semi-Definite (PSD)* matrices. A real symmetric matrix $\mathbf{S} = \mathbf{S}^\top \in \mathbb{R}^{d \times d}$ is PSD ($\mathbf{S} \succeq \mathbf{0}$) if $\mathbf{x}^\top\mathbf{S}\mathbf{x} \ge 0$ for all $\mathbf{x} \in \mathbb{R}^d$, and strictly *Positive Definite (PD)* ($\mathbf{S} \succ \mathbf{0}$) if $\mathbf{x}^\top\mathbf{S}\mathbf{x} > 0$ for every nonzero $\mathbf{x} \neq \mathbf{0}$. Three algebraic characterizations coincide: $\mathbf{S} \succeq \mathbf{0}$ if and only if all eigenvalues satisfy $\lambda_i(\mathbf{S}) \ge 0$, which holds if and only if $\mathbf{S}$ factors as a Gram product $\mathbf{S} = \mathbf{B}^\top\mathbf{B}$. Sample covariance matrices $\hat{\boldsymbol{\Sigma}} = \frac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$, valid Mercer kernel matrices (Chapter 6), and Hessians of smooth convex objectives (Chapter 4) are all guaranteed PSD in exact arithmetic. When $\mathbf{S} \succ \mathbf{0}$, it admits a unique *Cholesky factorization* $\mathbf{S} = \mathbf{L}\mathbf{L}^\top$ with lower-triangular $\mathbf{L}$ ($L_{ii} > 0$), solving $\mathbf{S}\mathbf{x} = \mathbf{b}$ via forward and back substitution in $\frac{1}{3}d^3$ FLOPs—exactly half the arithmetic cost of general LU decomposition. In finite precision, however, rank-deficient empirical covariances ($d \ge n$) routinely acquire tiny negative eigenvalues $\lambda_{\min} \approx -10^{-16}$ from rounding error, crashing Cholesky routines unless stabilized with Ledoit-Wolf shrinkage $\hat{\boldsymbol{\Sigma}}_\alpha = (1 - \alpha)\hat{\boldsymbol{\Sigma}} + \alpha\frac{\mathrm{tr}(\hat{\boldsymbol{\Sigma}})}{d}\mathbf{I}_d$ or diagonal jitter $\hat{\boldsymbol{\Sigma}} + \epsilon\mathbf{I}_d$.

## 1.3 Spectral Decomposition, Singular Value Decomposition, and Low-Rank Optimality

By the *Spectral Theorem*, every real symmetric matrix $\mathbf{S} = \mathbf{S}^\top \in \mathbb{R}^{d \times d}$ admits an orthogonal eigendecomposition $\mathbf{S} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top = \sum_{i=1}^d \lambda_i \mathbf{q}_i\mathbf{q}_i^\top$, where $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_d$ and $\boldsymbol{\Lambda} = \mathrm{diag}(\lambda_1, \dots, \lambda_d)$ contains real eigenvalues $\lambda_1 \ge \dots \ge \lambda_d$. Asymmetric square matrices enjoy no such guarantee—their eigenvectors can be severely ill-conditioned ($\kappa(\mathbf{P}) \gg 1$) or fail to span $\mathbb{R}^d$ altogether—and rectangular weight or data matrices possess no eigenvalues at all.

The *Singular Value Decomposition (SVD)* generalizes orthogonal diagonalization universally: every matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ of rank $r \le \min(m, n)$ factors as

$$
\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

where $\mathbf{U} \in \mathbb{R}^{m \times m}$ and $\mathbf{V} \in \mathbb{R}^{n \times n}$ are orthogonal ($\mathbf{U}^\top\mathbf{U} = \mathbf{I}_m$, $\mathbf{V}^\top\mathbf{V} = \mathbf{I}_n$) and $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ carries ordered positive singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ along its leading diagonal. Geometrically, every linear map decomposes into three clean stages: an orthogonal rotation $\mathbf{V}^\top$ aligning the input with right singular axes, coordinate-wise non-negative scaling by $\boldsymbol{\Sigma}$, and an orthogonal rotation $\mathbf{U}$ into the output space. Right singular vectors $\{\mathbf{v}_i\}$ are orthonormal eigenvectors of $\mathbf{A}^\top\mathbf{A}$, left singular vectors $\{\mathbf{u}_i\}$ are orthonormal eigenvectors of $\mathbf{A}\mathbf{A}^\top$, and $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$. Inverting only the nonzero singular values defines the *Moore-Penrose pseudoinverse* $\mathbf{A}^\dagger = \mathbf{V}_r \boldsymbol{\Sigma}_r^{-1} \mathbf{U}_r^\top$, which simultaneously solves consistent systems and returns the unique minimum-$L_2$-norm least-squares vector $\hat{\mathbf{x}} = \mathbf{A}^\dagger\mathbf{b}$ when $\mathbf{A}$ is rank-deficient.

Retaining only the top $k < r$ singular triplets forms $\mathbf{A}_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top$, reducing storage from $mn$ scalars to $k(m + n + 1)$. The *Eckart-Young-Mirsky Theorem* establishes that $\mathbf{A}_k$ is the globally optimal rank-$k$ approximation to $\mathbf{A}$ under both the spectral and Frobenius norms:

$$
\min_{\mathrm{rank}(\mathbf{B}) \le k} \|\mathbf{A} - \mathbf{B}\|_2 = \|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}, \qquad \min_{\mathrm{rank}(\mathbf{B}) \le k} \|\mathbf{A} - \mathbf{B}\|_F = \|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}
$$

The fraction of Frobenius energy retained at rank $k$ equals $\left(\sum_{i=1}^k \sigma_i^2\right) / \left(\sum_{i=1}^r \sigma_i^2\right)$. When singular values decay rapidly—as in centered tabular covariates (PCA, Chapter 6), fine-tuning weight deltas (`LoRA`, Chapter 14), and compressed attention KV projections (`MLA`, Chapter 12)—a modest rank $k \ll \min(m, n)$ captures over $99\%$ of operator energy at a fraction of memory bandwidth.

| Matrix Factorization | Domain of Validity | Leading FLOP Count | Effective Conditioning | Primary Production Solver Application |
| :--- | :--- | :--- | :--- | :--- |
| **Cholesky** ($\mathbf{S} = \mathbf{L}\mathbf{L}^\top$) | Symmetric PD ($\mathbf{S} \succ \mathbf{0}$) | $\frac{1}{3}d^3$ | $\kappa(\mathbf{S})$ | Ridge normal equations, Gaussian Processes, Mahalanobis distance. |
| **Pivoted LU** ($\mathbf{P}\mathbf{A} = \mathbf{L}\mathbf{U}$) | Nonsingular square ($d \times d$) | $\frac{2}{3}d^3$ | $\kappa(\mathbf{A})$ | General dense square systems (`np.linalg.solve`). |
| **Householder QR** ($\mathbf{X} = \mathbf{Q}\mathbf{R}$) | Full-rank tall ($n \times d, n \ge d$) | $2nd^2 - \frac{2}{3}d^3$ | $\kappa(\mathbf{X})$ (un-squared) | Default numerically stable dense linear least-squares solver. |
| **Symmetric Eigen** ($\mathbf{S} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top$) | Real symmetric ($d \times d$) | $\sim \frac{4}{3}d^3\text{ to }9d^3$ | Backward stable ($\kappa(\mathbf{Q})=1$) | Covariance spectra, graph Laplacians, Hessian curvature diagnostics. |
| **Thin SVD** ($\mathbf{X} = \mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$) | Arbitrary ($n \times d$, any rank) | $O(nd\min(n, d))$ | Optimal $\kappa(\mathbf{X})$ | Rank-deficient `lstsq`, pseudoinverse $\mathbf{X}^\dagger$, PCA, `LoRA` SVD init. |
| **Randomized SVD** | Large sparse/dense, $k \ll d$ | $O(ndk + (n+d)k^2)$ | Near-optimal w.h.p. | Web-scale embedding compression and recommender initialization. |

## 1.4 Conditioning, Least-Squares Residual Sensitivity, and a Worked Numerical Collapse

For any full-rank rectangular or nonsingular square matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$, the $L_2$ *condition number* measures anisotropy between maximum and minimum singular directions:

$$
\kappa(\mathbf{A}) = \|\mathbf{A}\|_2 \|\mathbf{A}^\dagger\|_2 = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})} \in [1, \infty)
$$

In a nonsingular square system $\mathbf{A}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} \neq \mathbf{0}$, or a consistent full-column-rank system with $\mathbf{b}, \delta\mathbf{b} \in \mathcal{C}(\mathbf{A})$), perturbing $\mathbf{b}$ by $\delta\mathbf{b}$ yields $\delta\mathbf{x} = \mathbf{A}^{-1}\delta\mathbf{b}$; combining $\|\delta\mathbf{x}\|_2 \le \|\mathbf{A}^{-1}\|_2\|\delta\mathbf{b}\|_2$ with $\|\mathbf{b}\|_2 \le \|\mathbf{A}\|_2\|\mathbf{x}\|_2$ bounds relative solution error by

$$
\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|_2}{\|\mathbf{b}\|_2}
$$

When solving an *inconsistent overdetermined least-squares problem* $\min_{\mathbf{x}}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2$ ($m > n$, $\mathrm{rank}(\mathbf{A}) = n$) whose fitted projection $\mathbf{A}\mathbf{x} = \boldsymbol{\Pi}_{\mathcal{C}(\mathbf{A})}\mathbf{b} \neq \mathbf{0}$ subtends angle $\theta \in [0, \pi/2)$ with $\mathbf{b}$ ($\cos\theta = \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{b}\|_2$), right-hand-side perturbations are amplified further by the geometric residual factor $1/\cos\theta$:

$$
\frac{\|\delta\mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \frac{\kappa(\mathbf{A})}{\cos\theta}\frac{\|\delta\mathbf{b}\|_2}{\|\mathbf{b}\|_2}
$$

while perturbations $\delta\mathbf{A}$ to the design matrix introduce an additional $\kappa(\mathbf{A})^2\tan\theta$ sensitivity term whenever regression noise leaves a large fit residual ($\theta \to \pi/2$). As an operational rule, $\kappa(\mathbf{A}) \approx 10^k$ erases roughly $k$ decimal digits of precision, and explicitly forming the Gram matrix squares conditioning because $\sigma_i(\mathbf{X}^\top\mathbf{X}) = \sigma_i(\mathbf{X})^2 \implies \kappa(\mathbf{X}^\top\mathbf{X}) = \kappa(\mathbf{X})^2$.

### Worked Numerical Example 1.1 — Gram-Matrix Collapse in `float32`

To verify exactly how normal equations fail where orthogonal factorizations succeed, consider the $3 \times 2$ Läuchli design matrix with collinearity parameter $\delta = 10^{-4}$ and target vector $\mathbf{y} = [2, 10^{-4}, 10^{-4}]^\top$, whose exact least-squares weight vector is $\mathbf{w}^* = [1, 1]^\top$ (zero residual, $\theta = 0$):

$$
\mathbf{X} = \begin{bmatrix} 1 & 1 \\ 10^{-4} & 0 \\ 0 & 10^{-4} \end{bmatrix}, \qquad \mathbf{X}^\top\mathbf{X} = \begin{bmatrix} 1 + 10^{-8} & 1 \\ 1 & 1 + 10^{-8} \end{bmatrix}
$$

In exact real arithmetic, $\mathbf{X}^\top\mathbf{X}$ has eigenvalues $\lambda_1 = (1 + 10^{-8}) + 1 = 2 + 10^{-8}$ and $\lambda_2 = (1 + 10^{-8}) - 1 = 10^{-8}$. Taking square roots gives the exact singular values of $\mathbf{X}$: $\sigma_1 = \sqrt{2 + 10^{-8}} \approx 1.41421356$ and $\sigma_2 = 10^{-4}$, so $\kappa(\mathbf{X}) = \sigma_1/\sigma_2 \approx 1.4142 \times 10^4$. Because IEEE-754 `float32` carries 23 explicit mantissa bits ($\epsilon_{\mathrm{fp32}} = 2^{-23} \approx 1.192 \times 10^{-7}$, roughly $7.2$ decimal digits), a thin SVD or Householder QR factorization applied directly to $\mathbf{X}$ loses ~4 digits to $\kappa(\mathbf{X}) \approx 1.4 \times 10^4$ and still recovers $\hat{\mathbf{w}}_{\mathrm{SVD}} \approx [1.0000, 1.0000]^\top$ to over three accurate significant figures.

Now trace what happens inside `float32` normal equations. At magnitude $1.0$, half the spacing to the next representable `float32` number is $\frac{1}{2}\epsilon_{\mathrm{fp32}} = 2^{-24} \approx 5.96 \times 10^{-8}$. Because $\delta^2 = 10^{-8} < 5.96 \times 10^{-8}$, IEEE-754 round-to-nearest-even arithmetic rounds $\mathrm{fl}_{32}(1.0 + 10^{-8}) = 1.0$ identically! The rounded Gram matrix becomes $\mathrm{fl}_{32}(\mathbf{X}^\top\mathbf{X}) = \begin{bmatrix} 1.0 & 1.0 \\ 1.0 & 1.0 \end{bmatrix}$, whose determinant is $1.0 \times 1.0 - 1.0 \times 1.0 = 0.0$ ($\kappa = \infty$). Squaring $\kappa(\mathbf{X})$ pushed $\kappa(\mathbf{X}^\top\mathbf{X}) \approx 2 \times 10^8$ past $1/\epsilon_{\mathrm{fp32}}$, destroying all discriminating information before any linear solver even ran. Figure 1.1 plots this divergence in relative parameter error across increasing condition numbers $\kappa(\mathbf{X})$, contrasting early `float32` normal-equation collapse near $\kappa(\mathbf{X}) \approx \epsilon_{\mathrm{fp32}}^{-1/2} \approx 3 \times 10^3$ against thin SVD stability up to $\epsilon_{\mathrm{fp32}}^{-1} \approx 10^7$.

![Figure 1.1 — Squaring Conditioning in Float32 Normal Equations vs. Thin SVD](../figures/fig01_conditioning_svd.svg)

## 1.5 Matrix Calculus and Reverse-Mode Vector-Jacobian Products

Translating mathematical losses into bug-free backpropagation kernels requires strict dimensional discipline. Throughout this book, the gradient $\nabla_{\mathbf{x}}f(\mathbf{x}) \in \mathbb{R}^d$ of a scalar objective $f: \mathbb{R}^d \to \mathbb{R}$ always matches the exact column or matrix shape of its argument (denominator layout), whereas the Jacobian $\mathbf{J}_g(\mathbf{x}) \in \mathbb{R}^{m \times d}$ of a vector map $g: \mathbb{R}^d \to \mathbb{R}^m$ places output coordinates along rows and input coordinates along columns, $(\mathbf{J}_g)_{ij} = \partial g_i / \partial x_j$, so first-order differentials read $dg = \mathbf{J}_g(\mathbf{x})\,d\mathbf{x}$ and $df = \nabla_{\mathbf{x}}f(\mathbf{x})^\top d\mathbf{x}$. Six fundamental differential identities recur across classical estimators and deep architectures:

1. **Linear form:** $f(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} \implies \nabla_{\mathbf{x}}f = \mathbf{a}$.
2. **Quadratic form:** $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x} \implies \nabla_{\mathbf{x}}f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ (reducing to $2\mathbf{A}\mathbf{x}$ when $\mathbf{A} = \mathbf{A}^\top$), with Hessian $\mathbf{H}_f = \mathbf{A} + \mathbf{A}^\top$.
3. **Least-squares residual:** $f(\mathbf{w}) = \frac{1}{2}\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 \implies \nabla_{\mathbf{w}}f = \mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ and $\mathbf{H}_f = \mathbf{X}^\top\mathbf{X}$.
4. **Frobenius trace inner product:** $f(\mathbf{X}) = \mathrm{tr}(\mathbf{A}^\top\mathbf{X}) = \langle \mathbf{A}, \mathbf{X} \rangle_F \implies \nabla_{\mathbf{X}}f = \mathbf{A}$.
5. **Matrix quadratic trace:** $f(\mathbf{X}) = \mathrm{tr}(\mathbf{X}^\top\mathbf{A}\mathbf{X}) \implies \nabla_{\mathbf{X}}f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{X}$.
6. **Log-determinant (Gaussian likelihoods):** $f(\mathbf{X}) = \ln|\det\mathbf{X}|$ on nonsingular $\mathbf{X} \in \mathbb{R}^{d \times d} \implies \nabla_{\mathbf{X}}f = \mathbf{X}^{-\top}$ (reducing to $\mathbf{X}^{-1}$ when $\mathbf{X} \succ \mathbf{0}$).

On a directed acyclic computation graph (DAG) $\mathbf{x} \in \mathbb{R}^d \xrightarrow{f} \mathbf{h} \in \mathbb{R}^p \xrightarrow{g} \mathbf{z} \in \mathbb{R}^m \xrightarrow{\ell} \mathcal{L} \in \mathbb{R}$, the multivariable chain rule propagates column gradients backward from the scalar loss via transposed *Vector-Jacobian Products (VJPs)*:

$$
\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{J}_f(\mathbf{x})^\top \nabla_{\mathbf{h}}\mathcal{L} = \mathbf{J}_f(\mathbf{x})^\top \mathbf{J}_g(\mathbf{h})^\top \nabla_{\mathbf{z}}\ell(\mathbf{z})
$$

Autodiff engines (Chapter 8) never instantiate dense intermediate Jacobians $\mathbf{J}_f(\mathbf{x}) \in \mathbb{R}^{p \times d}$, which for a hidden tensor of $10^6$ activations would demand terabytes of RAM. Instead, each graph node evaluates the linear map $\mathbf{v} \mapsto \mathbf{J}_f(\mathbf{x})^\top\mathbf{v}$ implicitly at the same asymptotic FLOP cost as the forward pass. For a batched dense projection $\mathbf{Z} = \mathbf{X}\mathbf{W}$ ($\mathbf{X} \in \mathbb{R}^{B \times d_{\mathrm{in}}}$, $\mathbf{W} \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}$) with upstream adjoint $\bar{\mathbf{Z}} = \nabla_{\mathbf{Z}}\mathcal{L} \in \mathbb{R}^{B \times d_{\mathrm{out}}}$, invariance of the scalar differential $d\mathcal{L} = \langle \bar{\mathbf{Z}}, d\mathbf{X}\,\mathbf{W} + \mathbf{X}\,d\mathbf{W} \rangle_F = \mathrm{tr}\big(\mathbf{W}\bar{\mathbf{Z}}^\top d\mathbf{X}\big) + \mathrm{tr}\big(\bar{\mathbf{Z}}^\top\mathbf{X}\,d\mathbf{W}\big) = \langle \bar{\mathbf{Z}}\mathbf{W}^\top, d\mathbf{X} \rangle_F + \langle \mathbf{X}^\top\bar{\mathbf{Z}}, d\mathbf{W} \rangle_F$ directly identifies both backward VJPs:

$$
\nabla_{\mathbf{X}}\mathcal{L} = \bar{\mathbf{Z}}\mathbf{W}^\top \in \mathbb{R}^{B \times d_{\mathrm{in}}}, \qquad \nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top\bar{\mathbf{Z}} \in \mathbb{R}^{d_{\mathrm{in}} \times d_{\mathrm{out}}}
$$

```mermaid
flowchart LR
    X["X (B x d_in)"] -->|"Forward: Z = XW"| Z["Z (B x d_out)"]
    W["W (d_in x d_out)"] -->|"Forward: Z = XW"| Z
    Z -->|"Forward: L = norm_F(Z - Y)^2 / (2B)"| L["Scalar Loss L"]
    L -.->|"VJP: dZ = (Z - Y) / B"| Z
    Z -.->|"VJP: dX = dZ W^T"| X
    Z -.->|"VJP: dW = X^T dZ"| W
```

## 1.6 IEEE-754 Precision Formats, Catastrophic Cancellation, and `Log-Sum-Exp`

Modern CPU and GPU pipelines combine multiple binary floating-point formats, each partitioning bits across a sign bit, an exponent field governing dynamic range, and a mantissa (significand) field governing relative rounding precision $\epsilon_{\mathrm{mach}}$:

| Floating-Point Type | Sign / Exponent / Mantissa | Machine Epsilon ($\epsilon_{\mathrm{mach}}$) | Max Normal Value | Critical Production Failure Boundary |
| :--- | :--- | :--- | :--- | :--- |
| `float64` (FP64) | 1 / 11 / 52 | $2.22 \times 10^{-16}$ | $1.80 \times 10^{308}$ | High HBM bandwidth cost; mandatory for ill-conditioned classical Cholesky/SVD. |
| `float32` (FP32) | 1 / 8 / 23 | $1.19 \times 10^{-7}$ | $3.40 \times 10^{38}$ | $\exp(z)$ overflows above $z > 88.72$; standard master-weight and optimizer precision. |
| `bfloat16` (BF16) | 1 / 8 / 7 | $7.81 \times 10^{-3}$ | $3.39 \times 10^{38}$ | Matches FP32 dynamic range, but 7-bit mantissa drops updates $\|\eta\mathbf{g}\| \ll \epsilon_{\mathrm{bf16}}\|\mathbf{w}\|$. |
| `float16` (FP16) | 1 / 5 / 10 | $9.77 \times 10^{-4}$ | $6.55 \times 10^{4}$ | $\exp(z)$ overflows above $z > 11.09$; unscaled gradient norms or attention sums hit `inf`. |

Two numerical hazards arise continually under finite mantissas and bounded exponents. The first is *catastrophic cancellation*: subtracting two large, nearly equal floats destroys leading significant bits—for example, evaluating one-pass textbook variance $\frac{1}{n}\sum_i x_i^2 - (\frac{1}{n}\sum_i x_i)^2$ on large offsets ($|\mu| \gg \sigma$, such as Unix timestamps in `float32`) routinely returns zero or negative variance, necessitating two-pass centered sums or Welford's online recurrence.

The second hazard is *exponential overflow and underflow* inside partition functions $\mathrm{LSE}(\mathbf{z}) = \ln\sum_{k=1}^K \exp(z_k)$ and softmax probabilities $p_k = \exp(z_k)/\sum_j \exp(z_j)$. On logits $\mathbf{z} = [1000, 1001]^\top$, $\exp(1001)$ overflows even `float64` to $+\infty$, turning $\infty / \infty$ into `NaN`; on $\mathbf{z} = [-1000, -999]^\top$, every $\exp(z_k)$ underflows to `0.0`, producing `0.0 / 0.0 = NaN` or $\ln(0) = -\infty$. Factoring out the slice maximum $c = \max_{1 \le j \le K} z_j$ yields the algebraically exact *Log-Sum-Exp invariant*:

$$
\mathrm{LSE}(\mathbf{z}) = c + \ln\sum_{k=1}^K \exp(z_k - c), \qquad \ln\mathrm{softmax}(\mathbf{z})_k = (z_k - c) - \ln\sum_{j=1}^K \exp(z_j - c)
$$

Because $z_k - c \le 0$ for every coordinate, each shifted exponential lies inside $(0, 1]$, eliminating overflow across all formats. Simultaneously, at the maximizing index $k^*$ where $z_{k^*} = c$, $\exp(0) = 1$, bounding the inner sum strictly within $[1, K]$ and eliminating underflow inside the logarithm. One subtle boundary remains in masked sequence attention (Chapter 12): when padding or causal masking sets an entire slice to $-\infty$, $c = -\infty$ and naive `z - c` computes $(-\infty) - (-\infty) = \text{NaN}$. Production kernels must explicitly guard `max_val == -np.inf`, returning $-\infty$ cleanly across fully masked slices without triggering floating-point warnings or `NaN` gradients, as demonstrated in Listing 1.1.

### Listing 1.1 — Mask-Safe Log-Sum-Exp, Log-Softmax, and Float32 Gram Collapse vs. Thin SVD

```python
import numpy as np


def logsumexp(logits: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable Log-Sum-Exp across arbitrary axes, safe on all-(-inf) masked slices."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    safe_max = np.where(max_val == -np.inf, 0.0, max_val)
    shifted_sum = np.sum(np.exp(logits - safe_max), axis=axis, keepdims=True)
    safe_sum = np.where(max_val == -np.inf, 1.0, shifted_sum)
    out = np.where(max_val == -np.inf, -np.inf, safe_max + np.log(safe_sum))
    return out if keepdims else np.squeeze(out, axis=axis)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute exact log-probabilities without overflow, underflow, or all-(-inf) NaN corruption."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    lse = logsumexp(logits, axis=axis, keepdims=True)
    safe_lse = np.where(max_val == -np.inf, 0.0, lse)
    return np.where(max_val == -np.inf, -np.inf, logits - safe_lse)


def audit_lauchli_float32_and_svd(delta: float = 1e-4) -> dict[str, float | bool]:
    """Verify float32 Gram-matrix rank collapse on Lauchli matrix vs. SVD recovery."""
    X32 = np.array([[1.0, 1.0], [delta, 0.0], [0.0, delta]], dtype=np.float32)
    w_true = np.array([1.0, 1.0], dtype=np.float32)
    y32 = X32 @ w_true

    gram32 = X32.T @ X32
    gram_singular_in_fp32 = bool(np.linalg.det(gram32) == 0.0)

    # Thin SVD in float32 preserves sigma_2 = 1e-4 without squaring delta
    u, s, vt = np.linalg.svd(X32, full_matrices=False)
    cutoff = np.finfo(np.float32).eps * max(X32.shape) * s[0]
    s_inv = np.where(s > cutoff, np.float32(1.0) / s, np.float32(0.0))
    w_svd32 = (vt.T * s_inv) @ (u.T @ y32)
    rel_err_svd32 = float(np.linalg.norm(w_svd32 - w_true) / np.linalg.norm(w_true))

    # High-condition float64 comparison: kappa(X) = 1e8 -> kappa(X^T X) = 1e16
    rng = np.random.default_rng(7)
    q1, _ = np.linalg.qr(rng.standard_normal((64, 8)))
    q2, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    X64 = (q1 * np.logspace(0, -8, 8)) @ q2.T
    w64 = np.ones(8)
    y64 = X64 @ w64
    w_norm64 = np.linalg.inv(X64.T @ X64) @ (X64.T @ y64)
    u64, s64, vt64 = np.linalg.svd(X64, full_matrices=False)
    w_svd64 = (vt64.T / s64) @ (u64.T @ y64)

    return {
        "fp32_gram_collapsed": gram_singular_in_fp32,
        "fp32_svd_rel_error": rel_err_svd32,
        "fp64_normal_eq_rel_error": float(np.linalg.norm(w_norm64 - w64) / np.linalg.norm(w64)),
        "fp64_svd_rel_error": float(np.linalg.norm(w_svd64 - w64) / np.linalg.norm(w64)),
    }


if __name__ == "__main__":
    test_logits = np.array(
        [[1000.0, 1001.0, 998.0], [-1000.0, -999.0, -1002.0], [-np.inf, -np.inf, -np.inf]]
    )
    lp = log_softmax(test_logits, axis=-1)
    assert np.all(np.isneginf(lp[2])) and not np.any(np.isnan(lp))
    assert np.allclose(np.sum(np.exp(lp[:2]), axis=-1), [1.0, 1.0])
    diag = audit_lauchli_float32_and_svd()
    assert diag["fp32_gram_collapsed"] is True and diag["fp32_svd_rel_error"] < 1e-3
    print("Diagnostics:", diag)
```

> **Production Postmortem — Silent Broadcasting and FP16 Overflow:** When a click-value regression service migrated from a `scikit-learn` prototype to a mixed-precision `float16` PyTorch training loop for 4,096-row GPU mini-batches, the model head emitted `y_hat` with shape `(4096, 1)` while the data loader yielded targets `y` with 1D shape `(4096,)`. Inside `((y_hat - y) ** 2).mean()`, tensor broadcasting silently expanded `y_hat - y` into a `(4096, 4096)` pairwise difference matrix of $16.7\text{ million}$ elements, training the network to predict the constant batch mean $\bar{y}$ while multiplying HBM usage by $4{,}096\times$. Worse, accumulating an unreduced squared-error sum across that $16.7\text{M}$-element buffer in `float16` for metric logging pushed the total past `float16` `MAX_FLOAT` ($65{,}504$), injecting `inf` into the loss monitor and tripping the deployment circuit breaker. Locking in explicit shape assertions (`assert y_hat.shape == y.shape`) at every loss boundary alongside `float32` accumulation for all reductions, norms, and master weights (preferring `bfloat16` over `float16` for tensor-core matmuls; Chapter 9) eliminated both failure modes permanently.

## Key Engineering Takeaways

1. **Never form $\mathbf{X}^\top\mathbf{X}$ or call explicit matrix inversion to solve linear systems:** Forming $\mathbf{X}^\top\mathbf{X}$ squares the condition number to $\kappa(\mathbf{X})^2$, while `inv(A) @ b` triples FLOPs and degrades backward stability relative to Cholesky (`A > 0`), Householder QR, or thin SVD.
2. **Residual angle amplifies overdetermined least-squares noise:** In inconsistent least squares $\min_{\mathbf{x}}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2$, right-hand-side error scales as $\kappa(\mathbf{A})/\cos\theta$, growing severe whenever model fit residuals are large ($\cos\theta \ll 1$).
3. **Eckart-Young governs spectral compression:** Truncating an SVD at rank $k$ minimizes both spectral error ($\sigma_{k+1}$) and Frobenius error ($\sqrt{\sum_{i>k}\sigma_i^2}$), providing the exact optimality foundation for PCA and low-rank weight adapters.
4. **Evaluate probabilities exclusively in log-space via max-shifted `Log-Sum-Exp`:** Shifting logits by $c = \max_j z_j$ prevents exponential overflow and logarithmic underflow simultaneously, provided fully masked all-$-\infty$ rows are guarded against $(-\infty) - (-\infty) = \text{NaN}$.

With finite-precision linear geometry and reverse-mode differentiation established, Chapter 2 builds the probabilistic, information-theoretic, and causal foundations that turn linear projections and neural logits into calibrated distributions, training divergences, statistically powered experiments, and counterfactual uplift policies.

## Exercises

**Exercise 1.1 (Spectral Norms, Eckart-Young Truncation, and Least-Squares Conditioning):** Let a linear projection matrix $\mathbf{W} \in \mathbb{R}^{4 \times 4}$ have singular values $\sigma_1 = 12$, $\sigma_2 = 4$, $\sigma_3 = 3$, and $\sigma_4 = 1$. (a) Compute $\|\mathbf{W}\|_2$, $\|\mathbf{W}\|_F$, $\kappa(\mathbf{W})$, and $\kappa(\mathbf{W}^\top\mathbf{W})$. (b) Using the Eckart-Young-Mirsky theorem, calculate the exact spectral approximation error $\|\mathbf{W} - \mathbf{W}_2\|_2$, Frobenius approximation error $\|\mathbf{W} - \mathbf{W}_2\|_F$, and fraction of total Frobenius energy $\sum_i \sigma_i^2$ retained by the rank-$2$ truncated SVD $\mathbf{W}_2$. (c) Compare the worst-case relative perturbation bound on $\|\delta\mathbf{x}\|_2 / \|\mathbf{x}\|_2$ per unit $\|\delta\mathbf{b}\|_2 / \|\mathbf{b}\|_2$ for a square nonsingular system with $\kappa = 12$ versus an inconsistent overdetermined least-squares problem with $\kappa(\mathbf{A}) = 12$ and residual angle $\theta = 84^\circ$ ($\cos 84^\circ \approx 0.1045$).

**Exercise 1.2 (Reverse-Mode VJP Derivation for a Low-Rank Residual Block):** Consider the batched low-rank residual forward pass $\mathbf{Z} = \mathbf{X} + \mathbf{X}\mathbf{W}_1\mathbf{W}_2^\top$, where $\mathbf{X} \in \mathbb{R}^{B \times d}$ and adapter factors satisfy $\mathbf{W}_1, \mathbf{W}_2 \in \mathbb{R}^{d \times r}$ with $r \ll d$, feeding regularized loss $\mathcal{L}(\mathbf{Z}, \mathbf{W}_1, \mathbf{W}_2) = \ell(\mathbf{Z}) + \frac{\lambda}{2}\big(\|\mathbf{W}_1\|_F^2 + \|\mathbf{W}_2\|_F^2\big)$. Given upstream gradient $\bar{\mathbf{Z}} = \nabla_{\mathbf{Z}}\ell(\mathbf{Z}) \in \mathbb{R}^{B \times d}$, derive exact matrix formulas for $\nabla_{\mathbf{W}_1}\mathcal{L}$, $\nabla_{\mathbf{W}_2}\mathcal{L}$, and $\nabla_{\mathbf{X}}\mathcal{L}$ via Frobenius trace differentials, and compare the asymptotic FLOP count of parenthesized evaluation against updating a dense $d \times d$ matrix.

**Exercise 1.3 (IEEE-754 Exponential Overflow Thresholds and Masked `Log-Sum-Exp`):** (a) Compute the exact threshold $z_{\max} = \ln(\mathrm{MAX\_FLOAT})$ above which naive $\exp(z)$ overflows to $+\infty$ in IEEE `float16` ($\mathrm{MAX\_FLOAT} = 65{,}504$) and `float32` ($\mathrm{MAX\_FLOAT} \approx 3.4028235 \times 10^{38}$). (b) Evaluate $\mathrm{LSE}(\mathbf{z})$ and $\ln\mathrm{softmax}(\mathbf{z})$ by hand to four decimal places on the partially masked logit vector $\mathbf{z} = [80.0, 82.0, 79.0, -\infty]^\top$ using the max-shift invariant. (c) Show why unguarded `logits - np.max(logits)` yields `NaN` on a completely masked attention row $[-\infty, -\infty, -\infty, -\infty]^\top$, and state the exact outputs required from `logsumexp` and `log_softmax` on that row.
