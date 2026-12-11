# Chapter 1.1: Linear Algebra, Matrix Calculus & Numerical Computation

Every forward pass, loss surface, low-rank adapter, attention head, and second-order optimizer in machine learning reduces to linear operators acting on finite-dimensional vector spaces and differential calculus over directed computation graphs. Mastering the geometry of inner products, matrix factorizations, conditioning, and finite-precision arithmetic separates fragile textbook formulas from production-hardened algorithms.

---

## 1. Vector Spaces, Inner Products, and Norms

Let $\mathbb{R}^d$ denote the real $d$-dimensional coordinate vector space. A collection of vectors $\{\mathbf{v}_1, \dots, \mathbf{v}_k\} \subset \mathbb{R}^d$ is **linearly independent** if $\sum_{i=1}^k c_i \mathbf{v}_i = \mathbf{0}$ implies $c_1 = \dots = c_k = 0$. Their **span** $\mathrm{span}(\mathbf{v}_1, \dots, \mathbf{v}_k) = \{\sum_{i=1}^k c_i \mathbf{v}_i : c_i \in \mathbb{R}\}$ forms a linear subspace $\mathcal{S} \subseteq \mathbb{R}^d$, and any maximally independent spanning set forms a **basis** whose cardinality equals $\dim(\mathcal{S})$.

### Inner Products and Orthogonality

The standard Euclidean inner product $\langle \mathbf{x}, \mathbf{y} \rangle = \mathbf{x}^\top \mathbf{y} = \sum_{j=1}^d x_j y_j$ induces geometric length $\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}}$ and directional alignment via the **Cauchy-Schwarz inequality**:

$$
|\mathbf{x}^\top \mathbf{y}| \le \|\mathbf{x}\|_2 \|\mathbf{y}\|_2, \qquad \cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]
$$

Two vectors are **orthogonal** ($\mathbf{x} \perp \mathbf{y}$) when $\mathbf{x}^\top \mathbf{y} = 0$. An orthogonal matrix $\mathbf{Q} \in \mathbb{R}^{d \times d}$ has orthonormal columns ($\mathbf{Q}^\top \mathbf{Q} = \mathbf{Q} \mathbf{Q}^\top = \mathbf{I}_d$), preserving all Euclidean lengths and angles ($\|\mathbf{Q}\mathbf{x}\|_2 = \|\mathbf{x}\|_2$) and guaranteeing effortless, conditioning-preserving inversion ($\mathbf{Q}^{-1} = \mathbf{Q}^\top$, $\kappa(\mathbf{Q}) = 1$).

### Vector and Matrix Norms

A norm $\|\cdot\|: V \to [0, \infty)$ satisfies positive definiteness, absolute homogeneity ($\|\alpha \mathbf{x}\| = |\alpha|\|\mathbf{x}\|$), and the triangle inequality ($\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$).

| Norm | Formula | Unit-Ball Geometry / Spectral Identity | Core Machine Learning Role |
| :--- | :--- | :--- | :--- |
| **$L_1$ (Manhattan)** | $\lVert \mathbf{x} \rVert_1 = \sum_{j=1}^d \lvert x_j \rvert$ | Cross-polytope (diamond) with sharp axis-aligned corners; non-differentiable at $x_j = 0$. | Lasso regularization, sparse feature selection, robust median/MAE regression. |
| **$L_2$ (Euclidean)** | $\lVert \mathbf{x} \rVert_2 = \left(\sum_{j=1}^d x_j^2\right)^{1/2}$ | Isotropic hypersphere; smooth everywhere except origin, rotationally invariant. | Ridge weight decay, MSE loss, cosine embedding normalization, $K$-means distortion. |
| **$L_\infty$ (Chebyshev)** | $\lVert \mathbf{x} \rVert_\infty = \max_{1 \le j \le d} \lvert x_j \rvert$ | Axis-aligned hypercube $[-1, 1]^d$; penalizes only the largest coordinate magnitude. | Adversarial robustness ($\epsilon$-ball PGD attacks), quantization max-abs scaling. |
| **Frobenius** | $\lVert \mathbf{A} \rVert_F = \left(\sum_{i,j} A_{ij}^2\right)^{1/2}$ | Equals $\sqrt{\mathrm{tr}(\mathbf{A}^\top \mathbf{A})} = \sqrt{\sum_{i=1}^r \sigma_i^2}$; entrywise Euclidean matrix norm. | Matrix completion, weight decay on linear layers, and Low-Rank Adaptation (`LoRA`, parameterizing fine-tuning updates as $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ with rank $r \ll \min(d_{\mathrm{out}}, d_{\mathrm{in}})$; see [Chapter 4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)). |
| **Spectral (Operator $L_2$)** | $\lVert \mathbf{A} \rVert_2 = \sup_{\lVert \mathbf{x} \rVert_2=1} \lVert \mathbf{A}\mathbf{x} \rVert_2$ | Equals $\sigma_{\max}(\mathbf{A})$, the largest singular value of $\mathbf{A}$. | Lipschitz constant bounds for neural layers, spectral normalization in GANs/Transformers. |

---

## 2. Orthogonal Projections, Rank, Conditioning, and PSD Matrices

### Orthogonal Projections

Given a subspace $\mathcal{S} = \mathcal{C}(\mathbf{X}) = \{\mathbf{X}\mathbf{w} : \mathbf{w} \in \mathbb{R}^d\} \subseteq \mathbb{R}^n$ spanned by the columns of a full-column-rank matrix $\mathbf{X} \in \mathbb{R}^{n \times d}$ ($n \ge d$), the closest point $\hat{\mathbf{y}} \in \mathcal{C}(\mathbf{X})$ to any target $\mathbf{y} \in \mathbb{R}^n$ under the $L_2$ norm satisfies the orthogonality condition $\mathbf{X}^\top(\mathbf{y} - \hat{\mathbf{y}}) = \mathbf{0}$:

$$
\hat{\mathbf{y}} = \boldsymbol{\Pi}_{\mathcal{C}(\mathbf{X})} \mathbf{y} = \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}
$$

When $\mathbf{U} \in \mathbb{R}^{n \times k}$ already has orthonormal columns ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_k$), the projection matrix simplifies to $\boldsymbol{\Pi}_{\mathcal{C}(\mathbf{U})} = \mathbf{U} \mathbf{U}^\top$. Every orthogonal projector is symmetric ($\boldsymbol{\Pi}^\top = \boldsymbol{\Pi}$) and idempotent ($\boldsymbol{\Pi}^2 = \boldsymbol{\Pi}$), with eigenvalues strictly in $\{0, 1\}$.

### Rank, Nullspace, and the Fundamental Theorem

For $\mathbf{A} \in \mathbb{R}^{m \times n}$, the **rank** $r = \mathrm{rank}(\mathbf{A}) \le \min(m, n)$ equals both the dimension of the column space $\mathcal{C}(\mathbf{A}) \subseteq \mathbb{R}^m$ and the dimension of the row space $\mathcal{C}(\mathbf{A}^\top) \subseteq \mathbb{R}^n$. By the **Rank-Nullity Theorem**, the nullspace $\mathcal{N}(\mathbf{A}) = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$ satisfies:

$$
\mathrm{rank}(\mathbf{A}) + \dim(\mathcal{N}(\mathbf{A})) = n
$$

Moreover, $\mathbb{R}^n = \mathcal{C}(\mathbf{A}^\top) \oplus \mathcal{N}(\mathbf{A})$ and $\mathbb{R}^m = \mathcal{C}(\mathbf{A}) \oplus \mathcal{N}(\mathbf{A}^\top)$ as orthogonal direct sums. Whenever $r < n$ (e.g., overparameterized models or collinear features), $\dim(\mathcal{N}(\mathbf{A})) > 0$, meaning infinitely many parameter vectors $\mathbf{x} + \mathbf{z}$ ($\mathbf{z} \in \mathcal{N}(\mathbf{A})$) produce identical predictions $\mathbf{A}\mathbf{x}$.

### Conditioning and Error Amplification

For any full-rank matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ (including nonsingular square $\mathbf{A}$, where $\mathbf{A}^\dagger = \mathbf{A}^{-1}$), the $L_2$ **condition number** is:

$$
\kappa(\mathbf{A}) = \|\mathbf{A}\|_2 \|\mathbf{A}^\dagger\|_2 = \frac{\sigma_{\max}(\mathbf{A})}{\sigma_{\min}(\mathbf{A})} \in [1, \infty)
$$

For a **nonsingular square linear system** $\mathbf{A}\mathbf{x} = \mathbf{b}$ ($\mathbf{b} \neq \mathbf{0}$, or a consistent full-column-rank system where both $\mathbf{b}, \delta\mathbf{b} \in \mathcal{C}(\mathbf{A})$), a right-hand-side perturbation $\delta \mathbf{b}$ (from sensor noise or floating-point rounding) induces relative solution error bounded by:

$$
\frac{\|\delta \mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \kappa(\mathbf{A}) \frac{\|\delta \mathbf{b}\|_2}{\|\mathbf{b}\|_2}
$$

For an **inconsistent overdetermined least-squares problem** $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|_2$ ($m > n$, $\mathrm{rank}(\mathbf{A}) = n$) where the projection $\mathbf{A}\mathbf{x} = \boldsymbol{\Pi}_{\mathcal{C}(\mathbf{A})}\mathbf{b} \neq \mathbf{0}$ subtends residual angle $\theta \in [0, \pi/2)$ with $\mathbf{b}$ ($\cos\theta = \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{b}\|_2$), right-hand-side perturbations are further amplified by the residual angle factor $\kappa(\mathbf{A}) / \cos\theta$: $\frac{\|\delta \mathbf{x}\|_2}{\|\mathbf{x}\|_2} \le \frac{\kappa(\mathbf{A})}{\cos\theta}\frac{\|\delta \mathbf{b}\|_2}{\|\mathbf{b}\|_2}$ (while matrix perturbations $\delta\mathbf{A}$ add a $\kappa(\mathbf{A})^2 \tan\theta$ sensitivity term when fit residuals are large).

Rule of thumb: solving a linear system with $\kappa(\mathbf{A}) \approx 10^k$ destroys roughly $k$ decimal digits of accuracy. In IEEE `float32` ($\approx 7.2$ decimal digits of precision), any matrix with $\kappa(\mathbf{A}) \ge 10^7$ is numerically indistinguishable from singular. Crucially, forming the Gram matrix $\mathbf{X}^\top \mathbf{X}$ **squares** the condition number: $\kappa(\mathbf{X}^\top \mathbf{X}) = \kappa(\mathbf{X})^2$.

### Positive Semi-Definite (PSD) Matrices

A real symmetric matrix $\mathbf{S} = \mathbf{S}^\top \in \mathbb{R}^{d \times d}$ is **positive semi-definite** ($\mathbf{S} \succeq \mathbf{0}$) if $\mathbf{x}^\top \mathbf{S} \mathbf{x} \ge 0$ for all $\mathbf{x} \in \mathbb{R}^d$, and **positive definite** ($\mathbf{S} \succ \mathbf{0}$) if $\mathbf{x}^\top \mathbf{S} \mathbf{x} > 0$ for all $\mathbf{x} \neq \mathbf{0}$. Key equivalences:

1. $\mathbf{S} \succeq \mathbf{0} \iff$ all eigenvalues $\lambda_i(\mathbf{S}) \ge 0 \iff \mathbf{S} = \mathbf{B}^\top \mathbf{B}$ for some matrix $\mathbf{B}$.
2. Empirical covariance matrices $\hat{\boldsymbol{\Sigma}} = \frac{1}{n} \tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}$, valid Mercer kernel Gram matrices $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$, and Hessians of twice-differentiable convex losses are always PSD.
3. Every strictly positive definite matrix $\mathbf{S} \succ \mathbf{0}$ admits a unique **Cholesky factorization** $\mathbf{S} = \mathbf{L} \mathbf{L}^\top$ where $\mathbf{L}$ is lower triangular with strictly positive diagonal entries—solving linear systems in $\frac{1}{3}d^3$ FLOPs (half the cost of LU decomposition).

---

## 3. Eigendecomposition vs. Singular Value Decomposition (SVD)

### Spectral Theorem vs. General SVD

By the **Spectral Theorem**, any real symmetric matrix $\mathbf{S} = \mathbf{S}^\top \in \mathbb{R}^{d \times d}$ admits an orthogonal eigendecomposition:

$$
\mathbf{S} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top = \sum_{i=1}^d \lambda_i \mathbf{q}_i \mathbf{q}_i^\top
$$

where $\mathbf{Q}^\top \mathbf{Q} = \mathbf{I}_d$ and $\boldsymbol{\Lambda} = \mathrm{diag}(\lambda_1, \dots, \lambda_d)$ contains real eigenvalues $\lambda_1 \ge \dots \ge \lambda_d$. Non-symmetric square matrices may lack a complete basis of eigenvectors or possess complex eigenvalues, and rectangular matrices have no eigenvalues at all.

By contrast, **every** matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$ of rank $r \le \min(m, n)$ admits a **Singular Value Decomposition (SVD)**:

$$
\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top = \sum_{i=1}^r \sigma_i \mathbf{u}_i \mathbf{v}_i^\top
$$

where $\mathbf{U} \in \mathbb{R}^{m \times m}$ and $\mathbf{V} \in \mathbb{R}^{n \times n}$ are orthogonal matrices ($\mathbf{U}^\top \mathbf{U} = \mathbf{I}_m$, $\mathbf{V}^\top \mathbf{V} = \mathbf{I}_n$), and $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$ has non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ on its main diagonal. The columns $\{\mathbf{v}_i\}$ (right singular vectors) are eigenvectors of $\mathbf{A}^\top \mathbf{A}$, $\{\mathbf{u}_i\}$ (left singular vectors) are eigenvectors of $\mathbf{A} \mathbf{A}^\top$, and $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top \mathbf{A})}$.

| Property | Eigendecomposition ($\mathbf{A} = \mathbf{P} \boldsymbol{\Lambda} \mathbf{P}^{-1}$) | Singular Value Decomposition ($\mathbf{A} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^\top$) |
| :--- | :--- | :--- |
| **Domain** | Square diagonalizable matrices ($m = n$); guaranteed real & orthogonal only if $\mathbf{A} = \mathbf{A}^\top$. | **Any** matrix $\mathbf{A} \in \mathbb{R}^{m \times n}$, regardless of shape or rank deficiency. |
| **Basis Orthogonality** | Eigenvectors $\mathbf{P}$ are generally non-orthogonal ($\kappa(\mathbf{P})$ can be arbitrarily large) unless $\mathbf{A}$ is normal. | Both $\mathbf{U}$ and $\mathbf{V}$ are strictly orthonormal ($\kappa(\mathbf{U}) = \kappa(\mathbf{V}) = 1$). |
| **Scalar Spectrum** | Eigenvalues $\lambda_i \in \mathbb{C}$ (real for symmetric $\mathbf{A}$; can be negative or zero). | Singular values $\sigma_i \in \mathbb{R}_{\ge 0}$, ordered $\sigma_1 \ge \dots \ge \sigma_{\min(m,n)} \ge 0$. |
| **Geometric Action** | Scales cleanly along invariant axes only when $\mathbf{P}$ exists; otherwise shears. | Universal 3-step geometry: orthogonal rotation $\mathbf{V}^\top \to$ axis scaling $\boldsymbol{\Sigma} \to$ orthogonal rotation $\mathbf{U}$. |
| **Primary ML Use Cases** | Graph Laplacians, Markov transition chains, Hessian curvature spectrum, kernel PCA. | Moore-Penrose pseudoinverse $\mathbf{A}^\dagger$, numerical least squares, PCA directly on $\mathbf{X}$, LoRA initialization/compression, latent semantic indexing. |

### The Eckart-Young-Mirsky Low-Rank Theorem

Truncating the SVD to its top $k < r$ singular triplets yields $\mathbf{A}_k = \sum_{i=1}^k \sigma_i \mathbf{u}_i \mathbf{v}_i^\top = \mathbf{U}_k \boldsymbol{\Sigma}_k \mathbf{V}_k^\top$. The **Eckart-Young-Mirsky Theorem** guarantees that $\mathbf{A}_k$ is the globally optimal rank-$k$ approximation to $\mathbf{A}$ simultaneously under both the spectral and Frobenius norms:

$$
\min_{\mathrm{rank}(\mathbf{B}) \le k} \|\mathbf{A} - \mathbf{B}\|_2 = \|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}, \qquad \min_{\mathrm{rank}(\mathbf{B}) \le k} \|\mathbf{A} - \mathbf{B}\|_F = \|\mathbf{A} - \mathbf{A}_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}
$$

The fraction of total Frobenius energy ("explained variance" for centered data) captured by rank $k$ is $\left(\sum_{i=1}^k \sigma_i^2\right) / \left(\sum_{i=1}^r \sigma_i^2\right)$. This single theorem underpins Principal Component Analysis (PCA), truncated SVD feature extraction, and SVD-guided rank pruning of Low-Rank Adaptation (`LoRA`) weight updates $\Delta \mathbf{W} = \mathbf{B} \mathbf{A}$ ([Chapter 4.3](../04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md)).

### Matrix Decomposition Complexity & Stability Summary

| Factorization | Applicability | Asymptotic FLOPs | Effective Conditioning | Canonical Production Solver Role |
| :--- | :--- | :--- | :--- | :--- |
| **Cholesky** ($\mathbf{A} = \mathbf{L} \mathbf{L}^\top$) | Symmetric PD ($\mathbf{A} \succ \mathbf{0}$) | $\frac{1}{3}d^3$ | $\kappa(\mathbf{A})$ | Gaussian Process inference, Ridge normal eqs, Mahalanobis |
| **LU with Partial Pivoting** | Square invertible ($d \times d$) | $\frac{2}{3}d^3$ | $\kappa(\mathbf{A})$ | General square linear systems `np.linalg.solve` |
| **Householder QR** ($\mathbf{X} = \mathbf{Q} \mathbf{R}$) | Tall full-rank ($n \times d, n \ge d$) | $2nd^2 - \frac{2}{3}d^3$ | $\kappa(\mathbf{X})$ (avoids squaring) | Default numerically stable OLS regression solver |
| **Symmetric Eigen** ($\mathbf{S} = \mathbf{Q}\boldsymbol{\Lambda} \mathbf{Q}^\top$) | Real symmetric ($d \times d$) | $\sim \frac{4}{3}d^3 \text{ to } 9d^3$ | Backward stable ($\kappa(\mathbf{Q})=1$) | PCA on covariance, spectral clustering, Hessian spectrum |
| **Thin SVD** ($\mathbf{X} = \mathbf{U}_r \boldsymbol{\Sigma}_r \mathbf{V}_r^\top$) | Arbitrary ($n \times d$, any rank) | $O(nd \min(n, d))$ | Optimal ($\kappa(\mathbf{X})$) | Rank-deficient `lstsq`, pseudoinverse, LoRA compression |
| **Randomized Truncated SVD** | Large sparse/dense, rank $k \ll d$ | $O(ndk + (n+d)k^2)$ | Near-optimal w.h.p. | Web-scale matrix embeddings and recommender initialization |

---

## 4. Matrix & Vector Calculus and Computation Graphs

Consistent derivative shapes eliminate shape-mismatch bugs when deriving custom gradients. Throughout this handbook, gradients match the shape of the variable being differentiated (**denominator layout** for scalar functions), while Jacobians follow standard calculus convention (**numerator layout**):

1. **Gradient** of scalar $f: \mathbb{R}^d \to \mathbb{R}$: $\nabla_{\mathbf{x}} f(\mathbf{x}) = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_d}\right]^\top \in \mathbb{R}^d$, satisfying first-order Taylor expansion $f(\mathbf{x} + \boldsymbol{\delta}) = f(\mathbf{x}) + \nabla_{\mathbf{x}} f(\mathbf{x})^\top \boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|_2)$.
2. **Jacobian** of vector map $g: \mathbb{R}^d \to \mathbb{R}^m$: $\mathbf{J}_g(\mathbf{x}) \in \mathbb{R}^{m \times d}$ with $(\mathbf{J}_g)_{ij} = \frac{\partial g_i}{\partial x_j}$.
3. **Hessian** of scalar $f: \mathbb{R}^d \to \mathbb{R}$: $\mathbf{H}_f(\mathbf{x}) = \nabla_{\mathbf{x}}^2 f(\mathbf{x}) = \mathbf{J}_{\nabla f}(\mathbf{x}) \in \mathbb{R}^{d \times d}$, yielding second-order expansion $f(\mathbf{x} + \boldsymbol{\delta}) \approx f(\mathbf{x}) + \nabla_{\mathbf{x}} f(\mathbf{x})^\top \boldsymbol{\delta} + \frac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}) \boldsymbol{\delta}$.

### Core Matrix Calculus Identities

| Function $f(\mathbf{x})$ or $f(\mathbf{X})$ | Derivative ($\nabla_{\mathbf{x}} f$ or $\nabla_{\mathbf{X}} f$) | Notes & Constraints |
| :--- | :--- | :--- |
| $\mathbf{a}^\top \mathbf{x}$ | $\mathbf{a}$ | Linear functional ($\mathbf{a}, \mathbf{x} \in \mathbb{R}^d$). |
| $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ (equals $2\mathbf{A}\mathbf{x}$ if $\mathbf{A} = \mathbf{A}^\top$) | Quadratic form; Hessian is $\mathbf{A} + \mathbf{A}^\top$. |
| $\frac{1}{2}\lVert \mathbf{X}\mathbf{w} - \mathbf{y} \rVert_2^2$ | $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | Least-squares gradient wrt $\mathbf{w} \in \mathbb{R}^d$; Hessian wrt $\mathbf{w}$ is $\mathbf{X}^\top \mathbf{X}$. |
| $\mathrm{tr}(\mathbf{A}^\top \mathbf{X})$ | $\mathbf{A}$ | Frobenius inner product $\langle \mathbf{A}, \mathbf{X} \rangle_F = \mathrm{tr}(\mathbf{A}^\top \mathbf{X})$. |
| $\mathrm{tr}(\mathbf{X}^\top \mathbf{A} \mathbf{X})$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{X}$ | Matrix quadratic trace. |
| $\ln \lvert\det \mathbf{X}\rvert$ | $\mathbf{X}^{-\top}$ | Log-determinant gradient for invertible $\mathbf{X} \in \mathbb{R}^{d \times d}$ (equals $\mathbf{X}^{-1}$ when $\mathbf{X} \succ \mathbf{0}$). |

### Reverse-Mode Chain Rule on Computation Graphs

Consider a composite computation $\mathcal{L} = \ell(\mathbf{z})$ where $\mathbf{z} = g(\mathbf{h})$ and $\mathbf{h} = f(\mathbf{x})$, mapping $\mathbf{x} \in \mathbb{R}^d \to \mathbf{h} \in \mathbb{R}^p \to \mathbf{z} \in \mathbb{R}^m \to \mathcal{L} \in \mathbb{R}$. By the multivariable chain rule, the total gradient column vector propagates backward via transposed Jacobians—known as **Vector-Jacobian Products (VJPs)**:

$$
\nabla_{\mathbf{x}} \mathcal{L} = \mathbf{J}_f(\mathbf{x})^\top \nabla_{\mathbf{h}} \mathcal{L} = \mathbf{J}_f(\mathbf{x})^\top \mathbf{J}_g(\mathbf{h})^\top \nabla_{\mathbf{z}} \ell(\mathbf{z})
$$

Never materialize full intermediate Jacobians $\mathbf{J}_f(\mathbf{x}) \in \mathbb{R}^{p \times d}$ in memory ($O(pd)$ space). Instead, each backward node computes $\mathbf{v} \mapsto \mathbf{J}_f(\mathbf{x})^\top \mathbf{v}$ directly in $O(\text{forward FLOPs})$. For a matrix multiplication layer $\mathbf{Z} = \mathbf{X} \mathbf{W}$ ($\mathbf{X} \in \mathbb{R}^{B \times d_{\text{in}}}$, $\mathbf{W} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$) feeding squared Frobenius loss $\mathcal{L} = \frac{1}{2B}\|\mathbf{Z} - \mathbf{Y}\|_F^2$ with upstream adjoint $\bar{\mathbf{Z}} = \nabla_{\mathbf{Z}} \mathcal{L} = \frac{1}{B}(\mathbf{Z} - \mathbf{Y}) \in \mathbb{R}^{B \times d_{\text{out}}}$, invariance of the Frobenius differential $d\mathcal{L} = \langle \bar{\mathbf{Z}}, d\mathbf{X}\,\mathbf{W} + \mathbf{X}\,d\mathbf{W} \rangle_F = \langle \bar{\mathbf{Z}} \mathbf{W}^\top, d\mathbf{X} \rangle_F + \langle \mathbf{X}^\top \bar{\mathbf{Z}}, d\mathbf{W} \rangle_F$ immediately yields:

$$
\nabla_{\mathbf{X}} \mathcal{L} = \bar{\mathbf{Z}} \mathbf{W}^\top, \qquad \nabla_{\mathbf{W}} \mathcal{L} = \mathbf{X}^\top \bar{\mathbf{Z}}
$$

```mermaid
flowchart LR
    X["X (B x d_in)"] -->|"Forward: Z = XW"| Z["Z (B x d_out)"]
    W["W (d_in x d_out)"] -->|"Forward: Z = XW"| Z
    Z -->|"Forward: L = norm_F(Z - Y)^2 / (2B)"| L["Loss L (scalar)"]
    L -.->|"VJP: dZ = (Z - Y) / B"| Z
    Z -.->|"VJP: dX = dZ W^T"| X
    Z -.->|"VJP: dW = X^T dZ"| W
```

---

## 5. Numerical Stability: Floating-Point Formats and Log-Sum-Exp

### IEEE-754 and Reduced-Precision Formats

Modern accelerators mix floating-point representations whose exponent bits dictate dynamic range (overflow/underflow thresholds) and whose mantissa bits dictate relative rounding error $\epsilon_{\mathrm{mach}}$:

| Format | Sign / Exponent / Mantissa | Machine Epsilon ($\epsilon_{\mathrm{mach}}$) | Max Finite Value | Primary Usage Trap |
| :--- | :--- | :--- | :--- | :--- |
| `float64` | 1 / 11 / 52 | $2.22 \times 10^{-16}$ | $1.80 \times 10^{308}$ | High memory bandwidth; standard for ill-conditioned classical solvers (Cholesky/SVD). |
| `float32` | 1 / 8 / 23 | $1.19 \times 10^{-7}$ | $3.40 \times 10^{38}$ | `exp(x)` overflows for $x > 88.72$; default master weight & optimizer state precision. |
| `bfloat16` | 1 / 8 / 7 | $7.81 \times 10^{-3}$ | $3.39 \times 10^{38}$ | Same range as `fp32` (no loss scaling needed!), but coarse mantissa loses small updates $w + \eta g = w$. |
| `float16` | 1 / 5 / 10 | $9.77 \times 10^{-4}$ | $6.55 \times 10^{4}$ | `exp(x)` overflows for $x > 11.09$; attention dot products or loss sums overflow without dynamic scaling. |

### Log-Sum-Exp (LSE) and Stable Softmax Derivation

Computing log-partition functions $\mathrm{LSE}(\mathbf{z}) = \ln \sum_{k=1}^K \exp(z_k)$ or softmax probabilities $p_k = \frac{\exp(z_k)}{\sum_j \exp(z_j)}$ directly causes catastrophic failure: if $\mathbf{z} = [1000, 1001]^\top$, $\exp(1001)$ overflows to `inf` (`inf / inf = nan`); if $\mathbf{z} = [-1000, -999]^\top$ in `float64`, every $\exp(z_k)$ underflows to `0.0` (`0.0 / 0.0 = nan` or $\ln(0) = -\infty$).

Factoring out $c = \max_{1 \le j \le K} z_j$ yields the exact **Log-Sum-Exp identity**:

$$
\mathrm{LSE}(\mathbf{z}) = \ln \left( \exp(c) \sum_{k=1}^K \exp(z_k - c) \right) = c + \ln \sum_{k=1}^K \exp(z_k - c)
$$

Because $z_k - c \le 0$ for all $k$, every exponent satisfies $\exp(z_k - c) \in (0, 1]$, guaranteeing **zero overflow**. Furthermore, because $z_{k^*} - c = 0$ for the maximum index $k^*$, the sum satisfies $1 \le \sum_{k=1}^K \exp(z_k - c) \le K$, guaranteeing **zero underflow** inside the logarithm. Log-probabilities and cross-entropy loss must therefore always be computed via:

$$
\ln \mathrm{softmax}(\mathbf{z})_k = z_k - \mathrm{LSE}(\mathbf{z}) = (z_k - c) - \ln \sum_{j=1}^K \exp(z_j - c)
$$

### Vectorized NumPy Implementation: Stable LSE & SVD vs. Normal Equations

```python
import numpy as np


def logsumexp(logits: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable Log-Sum-Exp across arbitrary tensor axes."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    # Reset only -inf slices (preserving +inf and NaN); avoid log(0) warnings on all-(-inf) masks
    safe_max = np.where(max_val == -np.inf, 0.0, max_val)
    shifted_sum = np.sum(np.exp(logits - safe_max), axis=axis, keepdims=True)
    safe_sum = np.where(max_val == -np.inf, 1.0, shifted_sum)
    out = np.where(max_val == -np.inf, -np.inf, safe_max + np.log(safe_sum))
    return out if keepdims else np.squeeze(out, axis=axis)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute log-probabilities safely, returning -inf across fully masked (-inf) slices."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    lse = logsumexp(logits, axis=axis, keepdims=True)
    safe_lse = np.where(max_val == -np.inf, 0.0, lse)
    return np.where(max_val == -np.inf, -np.inf, logits - safe_lse)


def compare_least_squares_stability(seed: int = 7) -> dict[str, float]:
    """Compare naive normal equations against SVD least-squares on an ill-conditioned matrix."""
    rng = np.random.default_rng(seed)
    n_samples, n_features = 64, 8
    u, _ = np.linalg.qr(rng.standard_normal((n_samples, n_features)))
    v, _ = np.linalg.qr(rng.standard_normal((n_features, n_features)))
    # Condition number kappa(X) = 1e8 -> kappa(X^T X) = 1e16 (near float64 machine precision!)
    s = np.logspace(0, -8, n_features)
    X = (u * s) @ v.T
    w_true = np.ones(n_features)
    y = X @ w_true

    # Naive normal equations: explicitly forms X^T X and inverts it
    w_normal = np.linalg.inv(X.T @ X) @ (X.T @ y)

    # SVD pseudoinverse solver: operates directly on singular values of X without squaring kappa
    u_hat, s_hat, vt_hat = np.linalg.svd(X, full_matrices=False)
    cutoff = np.finfo(X.dtype).eps * max(X.shape) * s_hat[0]
    s_inv = np.where(s_hat > cutoff, 1.0 / s_hat, 0.0)
    w_svd = (vt_hat.T * s_inv) @ (u_hat.T @ y)

    return {
        "kappa_X": float(np.linalg.cond(X)),
        "rel_error_normal_eq": float(np.linalg.norm(w_normal - w_true) / np.linalg.norm(w_true)),
        "rel_error_svd": float(np.linalg.norm(w_svd - w_true) / np.linalg.norm(w_true)),
    }


if __name__ == "__main__":
    extreme_logits = np.vstack(
        ([1000.0, 1001.0, 998.0], [-1000.0, -999.0, -1002.0], [-np.inf, -np.inf, -np.inf])
    )
    log_probs = log_softmax(extreme_logits, axis=-1)
    assert np.all(np.isneginf(log_probs[2])) and not np.any(np.isnan(log_probs))
    print("Stable softmax:\n", np.exp(log_probs))
    print("Solver stability:", compare_least_squares_stability())
```

---

## 6. Production Failure Modes & Diagnostics

1. **Explicit Matrix Inversion (`np.linalg.inv(A) @ b`)**: Computing $\mathbf{A}^{-1}$ explicitly takes $3\times$ more FLOPs and introduces substantially larger backward rounding error than solving $\mathbf{A}\mathbf{x} = \mathbf{b}$ via `scipy.linalg.cho_solve` (for $\mathbf{A} \succ \mathbf{0}$) or `np.linalg.solve` / `np.linalg.lstsq`. Never invert a matrix solely to multiply by a vector.
2. **Ill-Conditioned or Non-PSD Empirical Covariance Collapse**: When $d \ge n$ or features are collinear, empirical covariance $\hat{\boldsymbol{\Sigma}}$ becomes singular ($\kappa(\hat{\boldsymbol{\Sigma}}) = \infty$) and floating-point rounding produces tiny negative eigenvalues $\lambda_{\min} \approx -10^{-16}$, crashing multivariate Gaussian log-density or Cholesky calls. Always apply Ledoit-Wolf shrinkage $\hat{\boldsymbol{\Sigma}}_{\alpha} = (1 - \alpha)\hat{\boldsymbol{\Sigma}} + \alpha \frac{\mathrm{tr}(\hat{\boldsymbol{\Sigma}})}{d} \mathbf{I}_d$ or diagonal jitter $\hat{\boldsymbol{\Sigma}} + \epsilon \mathbf{I}_d$ ($\epsilon \in [10^{-6}, 10^{-4}]$).
3. **`float16` Overflow and Master-Weight Stagnation**: In FP16, intermediate attention dot products, squared $L_2$ gradient norms, or variance reductions exceeding $65{,}504$ immediately overflow to `inf`/`NaN`, while tiny updates ($\eta |g_j| < \frac{1}{2}\epsilon_{\mathrm{bf16}} |w_j|$) round to zero in BF16. Prefer `bfloat16` compute paired with `float32` master weights, optimizer moments, and loss/norm reductions.
4. **Silent Broadcasting Bugs (`(n, 1)` vs. `(n,)`)**: Subtracting model predictions `y_hat` of shape `(n, 1)` from targets `y` of shape `(n,)` in NumPy or PyTorch silently broadcasts into an `(n, n)` pairwise difference matrix! `np.mean((y_hat - y) ** 2)` still returns a scalar without raising an error—quietly training the network to predict the constant mean $\bar{y}$ while consuming $O(n^2)$ memory. Always assert `y_hat.shape == y.shape` inside loss functions.
5. **Catastrophic Cancellation in One-Pass Variance**: Computing $\frac{1}{n}\sum x_i^2 - (\frac{1}{n}\sum x_i)^2$ subtracts two nearly equal large numbers when $|\mu| \gg \sigma$ (e.g., Unix timestamps in `float32`), frequently returning negative variance! Always use centered two-pass variance or Welford's online algorithm.

---

**Navigation:** Previous: [Part I Overview](../01-foundations/README.md) | Part Index: [Handbook Home](../index.md) | Next: [Chapter 1.2: Probability, Information Theory & Statistical Inference](./02-probability-information-theory-and-statistics.md)
