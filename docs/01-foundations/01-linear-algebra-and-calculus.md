# Chapter 1.1: Linear Algebra, Matrix Calculus & Numerical Computation

Every forward pass, loss surface, low-rank adapter, attention head, and second-order optimizer in machine learning reduces to linear operators acting on finite-dimensional vector spaces and differential calculus over directed computation graphs. Mastering the geometry of inner products, matrix factorizations, conditioning, and finite-precision arithmetic separates fragile textbook formulas from production-hardened algorithms.

---

## 1. Vector Spaces, Inner Products, and Norms

Let $\mathbb{R}^d$ denote the real $d$-dimensional coordinate vector space. A collection of vectors $\{v_1, \dots, v_k\} \subset \mathbb{R}^d$ is **linearly independent** if $\sum_{i=1}^k c_i v_i = 0$ implies $c_1 = \dots = c_k = 0$. Their **span** $\mathrm{span}(v_1, \dots, v_k) = \{\sum_{i=1}^k c_i v_i : c_i \in \mathbb{R}\}$ forms a linear subspace $\mathcal{S} \subseteq \mathbb{R}^d$, and any maximally independent spanning set forms a **basis** whose cardinality equals $\dim(\mathcal{S})$.

### Inner Products and Orthogonality

The standard Euclidean inner product $\langle x, y \rangle = x^\top y = \sum_{j=1}^d x_j y_j$ induces geometric length $\|x\|_2 = \sqrt{x^\top x}$ and directional alignment via the **Cauchy-Schwarz inequality**:

$$
|x^\top y| \le \|x\|_2 \|y\|_2, \qquad \cos\theta = \frac{x^\top y}{\|x\|_2 \|y\|_2} \in [-1, 1]
$$

Two vectors are **orthogonal** ($x \perp y$) when $x^\top y = 0$. An orthogonal matrix $Q \in \mathbb{R}^{d \times d}$ has orthonormal columns ($Q^\top Q = Q Q^\top = I_d$), preserving all Euclidean lengths and angles ($\|Qx\|_2 = \|x\|_2$) and guaranteeing effortless, conditioning-preserving inversion ($Q^{-1} = Q^\top$, $\kappa(Q) = 1$).

### Vector and Matrix Norms

A norm $\|\cdot\|: V \to [0, \infty)$ satisfies positive definiteness, absolute homogeneity ($\|\alpha x\| = |\alpha|\|x\|$), and the triangle inequality ($\|x + y\| \le \|x\| + \|y\|$).

| Norm | Formula | Unit-Ball Geometry / Spectral Identity | Core Machine Learning Role |
| :--- | :--- | :--- | :--- |
| **$L_1$ (Manhattan)** | $\lVert x \rVert_1 = \sum_{j=1}^d \lvert x_j \rvert$ | Cross-polytope (diamond) with sharp axis-aligned corners; non-differentiable at $x_j = 0$. | Lasso regularization, sparse feature selection, robust median/MAE regression. |
| **$L_2$ (Euclidean)** | $\lVert x \rVert_2 = \left(\sum_{j=1}^d x_j^2\right)^{1/2}$ | Isotropic hypersphere; smooth everywhere except origin, rotationally invariant. | Ridge weight decay, MSE loss, cosine embedding normalization, $K$-means distortion. |
| **$L_\infty$ (Chebyshev)** | $\lVert x \rVert_\infty = \max_{1 \le j \le d} \lvert x_j \rvert$ | Axis-aligned hypercube $[-1, 1]^d$; penalizes only the largest coordinate magnitude. | Adversarial robustness ($\epsilon$-ball PGD attacks), quantization max-abs scaling. |
| **Frobenius** | $\lVert A \rVert_F = \left(\sum_{i,j} A_{ij}^2\right)^{1/2}$ | Equals $\sqrt{\mathrm{tr}(A^\top A)} = \sqrt{\sum_{i=1}^r \sigma_i^2}$; entrywise Euclidean matrix norm. | Matrix completion, weight decay on linear layers, LoRA reconstruction loss. |
| **Spectral (Operator $L_2$)** | $\lVert A \rVert_2 = \sup_{\lVert x \rVert_2=1} \lVert Ax \rVert_2$ | Equals $\sigma_{\max}(A)$, the largest singular value of $A$. | Lipschitz constant bounds for neural layers, spectral normalization in GANs/Transformers. |

---

## 2. Orthogonal Projections, Rank, Conditioning, and PSD Matrices

### Orthogonal Projections

Given a subspace $\mathcal{S} = \mathcal{C}(X) = \{Xw : w \in \mathbb{R}^d\} \subseteq \mathbb{R}^N$ spanned by the columns of a full-column-rank matrix $X \in \mathbb{R}^{N \times d}$ ($N \ge d$), the closest point $\hat{y} \in \mathcal{C}(X)$ to any target $y \in \mathbb{R}^N$ under the $L_2$ norm satisfies the orthogonality condition $X^\top(y - \hat{y}) = 0$:

$$
\hat{y} = \Pi_{\mathcal{C}(X)} y = X(X^\top X)^{-1} X^\top y
$$

When $U \in \mathbb{R}^{N \times k}$ already has orthonormal columns ($U^\top U = I_k$), the projection matrix simplifies to $\Pi_{\mathcal{C}(U)} = U U^\top$. Every orthogonal projector is symmetric ($\Pi^\top = \Pi$) and idempotent ($\Pi^2 = \Pi$), with eigenvalues strictly in $\{0, 1\}$.

### Rank, Nullspace, and the Fundamental Theorem

For $A \in \mathbb{R}^{m \times n}$, the **rank** $r = \mathrm{rank}(A) \le \min(m, n)$ equals both the dimension of the column space $\mathcal{C}(A) \subseteq \mathbb{R}^m$ and the dimension of the row space $\mathcal{C}(A^\top) \subseteq \mathbb{R}^n$. By the **Rank-Nullity Theorem**, the nullspace $\mathcal{N}(A) = \{x \in \mathbb{R}^n : Ax = 0\}$ satisfies:

$$
\mathrm{rank}(A) + \dim(\mathcal{N}(A)) = n
$$

Moreover, $\mathbb{R}^n = \mathcal{C}(A^\top) \oplus \mathcal{N}(A)$ and $\mathbb{R}^m = \mathcal{C}(A) \oplus \mathcal{N}(A^\top)$ as orthogonal direct sums. Whenever $r < n$ (e.g., overparameterized models or collinear features), $\dim(\mathcal{N}(A)) > 0$, meaning infinitely many parameter vectors $x + z$ ($z \in \mathcal{N}(A)$) produce identical predictions $Ax$.

### Conditioning and Error Amplification

For nonsingular $A$ (or full-rank rectangular $A$ via singular values), the $L_2$ **condition number** is:

$$
\kappa(A) = \frac{\sigma_{\max}(A)}{\sigma_{\min}(A)} \in [1, \infty)
$$

If we solve $Ax = b$ when the right-hand side suffers a perturbation $\delta b$ (from sensor noise or floating-point rounding), the relative solution error satisfies:

$$
\frac{\|\delta x\|_2}{\|x\|_2} \le \kappa(A) \frac{\|\delta b\|_2}{\|b\|_2}
$$

Rule of thumb: solving a linear system with $\kappa(A) \approx 10^k$ destroys roughly $k$ decimal digits of accuracy. In IEEE `float32` ($\approx 7.2$ decimal digits of precision), any matrix with $\kappa(A) \ge 10^7$ is numerically indistinguishable from singular. Crucially, forming the Gram matrix $X^\top X$ **squares** the condition number: $\kappa(X^\top X) = \kappa(X)^2$.

### Positive Semi-Definite (PSD) Matrices

A real symmetric matrix $S = S^\top \in \mathbb{R}^{d \times d}$ is **positive semi-definite** ($S \succeq 0$) if $x^\top S x \ge 0$ for all $x \in \mathbb{R}^d$, and **positive definite** ($S \succ 0$) if $x^\top S x > 0$ for all $x \neq 0$. Key equivalences:

1. $S \succeq 0 \iff$ all eigenvalues $\lambda_i(S) \ge 0 \iff S = B^\top B$ for some matrix $B$.
2. Empirical covariance matrices $\hat{\Sigma} = \frac{1}{N} \tilde{X}^\top \tilde{X}$, valid Mercer kernel Gram matrices $K_{ij} = k(x_i, x_j)$, and Hessians of twice-differentiable convex losses are always PSD.
3. Every strictly positive definite matrix $S \succ 0$ admits a unique **Cholesky factorization** $S = L L^\top$ where $L$ is lower triangular with strictly positive diagonal entries—solving linear systems in $\frac{1}{3}d^3$ FLOPs (half the cost of LU decomposition).

---

## 3. Eigendecomposition vs. Singular Value Decomposition (SVD)

### Spectral Theorem vs. General SVD

By the **Spectral Theorem**, any real symmetric matrix $S = S^\top \in \mathbb{R}^{d \times d}$ admits an orthogonal eigendecomposition:

$$
S = Q \Lambda Q^\top = \sum_{i=1}^d \lambda_i q_i q_i^\top
$$

where $Q^\top Q = I_d$ and $\Lambda = \mathrm{diag}(\lambda_1, \dots, \lambda_d)$ contains real eigenvalues $\lambda_1 \ge \dots \ge \lambda_d$. Non-symmetric square matrices may lack a complete basis of eigenvectors or possess complex eigenvalues, and rectangular matrices have no eigenvalues at all.

By contrast, **every** matrix $A \in \mathbb{R}^{m \times n}$ of rank $r \le \min(m, n)$ admits a **Singular Value Decomposition (SVD)**:

$$
A = U \Sigma V^\top = \sum_{i=1}^r \sigma_i u_i v_i^\top
$$

where $U \in \mathbb{R}^{m \times m}$ and $V \in \mathbb{R}^{n \times n}$ are orthogonal matrices ($U^\top U = I_m$, $V^\top V = I_n$), and $\Sigma \in \mathbb{R}^{m \times n}$ has non-negative singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$ on its main diagonal. The columns $\{v_i\}$ (right singular vectors) are eigenvectors of $A^\top A$, $\{u_i\}$ (left singular vectors) are eigenvectors of $A A^\top$, and $\sigma_i = \sqrt{\lambda_i(A^\top A)}$.

| Property | Eigendecomposition ($A = P \Lambda P^{-1}$) | Singular Value Decomposition ($A = U \Sigma V^\top$) |
| :--- | :--- | :--- |
| **Domain** | Square diagonalizable matrices ($m = n$); guaranteed real & orthogonal only if $A = A^\top$. | **Any** matrix $A \in \mathbb{R}^{m \times n}$, regardless of shape or rank deficiency. |
| **Basis Orthogonality** | Eigenvectors $P$ are generally non-orthogonal ($\kappa(P)$ can be arbitrarily large) unless $A$ is normal. | Both $U$ and $V$ are strictly orthonormal ($\kappa(U) = \kappa(V) = 1$). |
| **Scalar Spectrum** | Eigenvalues $\lambda_i \in \mathbb{C}$ (real for symmetric $A$; can be negative or zero). | Singular values $\sigma_i \in \mathbb{R}_{\ge 0}$, ordered $\sigma_1 \ge \dots \ge \sigma_{\min(m,n)} \ge 0$. |
| **Geometric Action** | Scales cleanly along invariant axes only when $P$ exists; otherwise shears. | Universal 3-step geometry: orthogonal rotation $V^\top \to$ axis scaling $\Sigma \to$ orthogonal rotation $U$. |
| **Primary ML Use Cases** | Graph Laplacians, Markov transition chains, Hessian curvature spectrum, kernel PCA. | Moore-Penrose pseudoinverse $A^\dagger$, numerical least squares, PCA directly on $X$, LoRA initialization/compression, latent semantic indexing. |

### The Eckart-Young-Mirsky Low-Rank Theorem

Truncating the SVD to its top $k < r$ singular triplets yields $A_k = \sum_{i=1}^k \sigma_i u_i v_i^\top = U_k \Sigma_k V_k^\top$. The **Eckart-Young-Mirsky Theorem** guarantees that $A_k$ is the globally optimal rank-$k$ approximation to $A$ simultaneously under both the spectral and Frobenius norms:

$$
\min_{\mathrm{rank}(B) \le k} \|A - B\|_2 = \|A - A_k\|_2 = \sigma_{k+1}, \qquad \min_{\mathrm{rank}(B) \le k} \|A - B\|_F = \|A - A_k\|_F = \sqrt{\sum_{i=k+1}^r \sigma_i^2}
$$

The fraction of total Frobenius energy ("explained variance" for centered data) captured by rank $k$ is $\left(\sum_{i=1}^k \sigma_i^2\right) / \left(\sum_{i=1}^r \sigma_i^2\right)$. This single theorem underpins Principal Component Analysis (PCA), truncated SVD feature extraction, and SVD-guided rank pruning of Low-Rank Adaptation (LoRA) weight updates $\Delta W = B A$.

### Matrix Decomposition Complexity & Stability Summary

| Factorization | Applicability | Asymptotic FLOPs | Effective Conditioning | Canonical Production Solver Role |
| :--- | :--- | :--- | :--- | :--- |
| **Cholesky** ($A = L L^\top$) | Symmetric PD ($A \succ 0$) | $\frac{1}{3}d^3$ | $\kappa(A)$ | Gaussian Process inference, Ridge normal eqs, Mahalanobis |
| **LU with Partial Pivoting** | Square invertible ($d \times d$) | $\frac{2}{3}d^3$ | $\kappa(A)$ | General square linear systems `np.linalg.solve` |
| **Householder QR** ($X = Q R$) | Tall full-rank ($N \times d, N \ge d$) | $2Nd^2 - \frac{2}{3}d^3$ | $\kappa(X)$ (avoids squaring) | Default numerically stable OLS regression solver |
| **Symmetric Eigen** ($S = Q\Lambda Q^\top$) | Real symmetric ($d \times d$) | $\sim \frac{4}{3}d^3 \text{ to } 9d^3$ | Backward stable ($\kappa(Q)=1$) | PCA on covariance, spectral clustering, Hessian spectrum |
| **Thin SVD** ($X = U_r \Sigma_r V_r^\top$) | Arbitrary ($N \times d$, any rank) | $O(Nd \min(N, d))$ | Optimal ($\kappa(X)$) | Rank-deficient `lstsq`, pseudoinverse, LoRA compression |
| **Randomized Truncated SVD** | Large sparse/dense, rank $k \ll d$ | $O(Ndk + (N+d)k^2)$ | Near-optimal w.h.p. | Web-scale matrix embeddings and recommender initialization |

---

## 4. Matrix & Vector Calculus and Computation Graphs

Consistent derivative shapes eliminate shape-mismatch bugs when deriving custom gradients. Throughout this handbook, gradients match the shape of the variable being differentiated (**denominator layout** for scalar functions), while Jacobians follow standard calculus convention (**numerator layout**):

1. **Gradient** of scalar $f: \mathbb{R}^d \to \mathbb{R}$: $\nabla_x f(x) = \left[\frac{\partial f}{\partial x_1}, \dots, \frac{\partial f}{\partial x_d}\right]^\top \in \mathbb{R}^d$, satisfying first-order Taylor expansion $f(x + \delta) = f(x) + \nabla_x f(x)^\top \delta + o(\|\delta\|_2)$.
2. **Jacobian** of vector map $g: \mathbb{R}^d \to \mathbb{R}^m$: $J_g(x) \in \mathbb{R}^{m \times d}$ with $(J_g)_{ij} = \frac{\partial g_i}{\partial x_j}$.
3. **Hessian** of scalar $f: \mathbb{R}^d \to \mathbb{R}$: $H_f(x) = \nabla_x^2 f(x) = J_{\nabla f}(x) \in \mathbb{R}^{d \times d}$, yielding second-order expansion $f(x + \delta) \approx f(x) + \nabla_x f(x)^\top \delta + \frac{1}{2}\delta^\top H_f(x) \delta$.

### Core Matrix Calculus Identities

| Function $f(x)$ or $f(X)$ | Derivative ($\nabla_x f$ or $\nabla_X f$) | Notes & Constraints |
| :--- | :--- | :--- |
| $a^\top x$ | $a$ | Linear functional ($a, x \in \mathbb{R}^d$). |
| $x^\top A x$ | $(A + A^\top)x$ (equals $2Ax$ if $A = A^\top$) | Quadratic form; Hessian is $A + A^\top$. |
| $\frac{1}{2}\lVert Xw - y \rVert_2^2$ | $X^\top(Xw - y)$ | Least-squares gradient wrt $w \in \mathbb{R}^d$; Hessian wrt $w$ is $X^\top X$. |
| $\mathrm{tr}(A^\top X)$ | $A$ | Frobenius inner product $\langle A, X \rangle_F = \mathrm{tr}(A^\top X)$. |
| $\mathrm{tr}(X^\top A X)$ | $(A + A^\top)X$ | Matrix quadratic trace. |
| $\log \lvert\det X\rvert$ | $X^{-\top}$ | Log-determinant gradient for invertible $X \in \mathbb{R}^{d \times d}$ (equals $X^{-1}$ when $X \succ 0$). |

### Reverse-Mode Chain Rule on Computation Graphs

Consider a composite computation $L = \ell(z)$ where $z = g(h)$ and $h = f(x)$, mapping $x \in \mathbb{R}^d \to h \in \mathbb{R}^p \to z \in \mathbb{R}^m \to L \in \mathbb{R}$. By the multivariable chain rule, the total gradient column vector propagates backward via transposed Jacobians—known as **Vector-Jacobian Products (VJPs)**:

$$
\nabla_x L = J_f(x)^\top \nabla_h L = J_f(x)^\top J_g(h)^\top \nabla_z \ell(z)
$$

Never materialize full intermediate Jacobians $J_f(x) \in \mathbb{R}^{p \times d}$ in memory ($O(pd)$ space). Instead, each backward node computes $v \mapsto J_f(x)^\top v$ directly in $O(\text{forward FLOPs})$. For a matrix multiplication layer $Z = X W$ ($X \in \mathbb{R}^{B \times d_{\text{in}}}$, $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$) receiving upstream adjoint $\bar{Z} = \nabla_Z L \in \mathbb{R}^{B \times d_{\text{out}}}$, invariance of the Frobenius differential $dL = \langle \bar{Z}, dX\,W + X\,dW \rangle_F = \langle \bar{Z} W^\top, dX \rangle_F + \langle X^\top \bar{Z}, dW \rangle_F$ immediately yields:

$$
\nabla_X L = \bar{Z} W^\top, \qquad \nabla_W L = X^\top \bar{Z}
$$

```mermaid
flowchart LR
    X["X (B x d_in)"] -->|"Forward: Z = XW"| Z["Z (B x d_out)"]
    W["W (d_in x d_out)"] -->|"Forward: Z = XW"| Z
    Z -->|"Forward: P = softmax(Z)"| L["Loss L (scalar)"]
    L -.->|"VJP: dZ = (P - Y) / B"| Z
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

Computing log-partition functions $\mathrm{LSE}(z) = \log \sum_{k=1}^K \exp(z_k)$ or softmax probabilities $p_k = \frac{\exp(z_k)}{\sum_j \exp(z_j)}$ directly causes catastrophic failure: if $z = [1000, 1001]^\top$, $\exp(1001)$ overflows to `inf` (`inf / inf = nan`); if $z = [-1000, -999]^\top$ in `float64`, every $\exp(z_k)$ underflows to `0.0` (`0.0 / 0.0 = nan` or $\log(0) = -\infty$).

Factoring out $c = \max_{1 \le j \le K} z_j$ yields the exact **Log-Sum-Exp identity**:

$$
\mathrm{LSE}(z) = \log \left( \exp(c) \sum_{k=1}^K \exp(z_k - c) \right) = c + \log \sum_{k=1}^K \exp(z_k - c)
$$

Because $z_k - c \le 0$ for all $k$, every exponent satisfies $\exp(z_k - c) \in (0, 1]$, guaranteeing **zero overflow**. Furthermore, because $z_{k^*} - c = 0$ for the maximum index $k^*$, the sum satisfies $1 \le \sum_{k=1}^K \exp(z_k - c) \le K$, guaranteeing **zero underflow** inside the logarithm. Log-probabilities and cross-entropy loss must therefore always be computed via:

$$
\log \mathrm{softmax}(z)_k = z_k - \mathrm{LSE}(z) = (z_k - c) - \log \sum_{j=1}^K \exp(z_j - c)
$$

### Vectorized NumPy Implementation: Stable LSE & SVD vs. Normal Equations

```python
import numpy as np


def logsumexp(logits: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable Log-Sum-Exp across arbitrary tensor axes."""
    max_val = np.max(logits, axis=axis, keepdims=True)
    # Guard against all -inf slices so (-inf) - (-inf) does not produce NaN
    safe_max = np.where(np.isfinite(max_val), max_val, 0.0)
    shifted_sum = np.sum(np.exp(logits - safe_max), axis=axis, keepdims=True)
    out = safe_max + np.log(shifted_sum)
    return out if keepdims else np.squeeze(out, axis=axis)


def log_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Compute log-probabilities without materializing unstable intermediate probabilities."""
    return logits - logsumexp(logits, axis=axis, keepdims=True)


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
    extreme_logits = np.vstack(([1000.0, 1001.0, 998.0], [-1000.0, -999.0, -1002.0]))
    print("Stable softmax:\n", np.exp(log_softmax(extreme_logits, axis=-1)))
    print("Solver stability:", compare_least_squares_stability())
```

---

## 6. Production Failure Modes & Diagnostics

1. **Explicit Matrix Inversion (`np.linalg.inv(A) @ b`)**: Computing $A^{-1}$ explicitly takes $3\times$ more FLOPs and introduces substantially larger backward rounding error than solving $Ax = b$ via `scipy.linalg.cho_solve` (for $A \succ 0$) or `np.linalg.solve` / `np.linalg.lstsq`. Never invert a matrix solely to multiply by a vector.
2. **Ill-Conditioned or Non-PSD Empirical Covariance Collapse**: When $d \ge N$ or features are collinear, empirical covariance $\hat{\Sigma}$ becomes singular ($\kappa(\hat{\Sigma}) = \infty$) and floating-point rounding produces tiny negative eigenvalues $\lambda_{\min} \approx -10^{-16}$, crashing multivariate Gaussian log-density or Cholesky calls. Always apply Ledoit-Wolf shrinkage $\hat{\Sigma}_{\alpha} = (1 - \alpha)\hat{\Sigma} + \alpha \frac{\mathrm{tr}(\hat{\Sigma})}{d} I_d$ or diagonal jitter $\hat{\Sigma} + \epsilon I_d$ ($\epsilon \in [10^{-6}, 10^{-4}]$).
3. **`float16` Overflow and Master-Weight Stagnation**: In FP16, intermediate attention dot products, squared $L_2$ gradient norms, or variance reductions exceeding $65{,}504$ immediately overflow to `inf`/`NaN`, while tiny updates ($\eta |g_j| < \frac{1}{2}\epsilon_{\mathrm{bf16}} |w_j|$) round to zero in BF16. Prefer `bfloat16` compute paired with `float32` master weights, optimizer moments, and loss/norm reductions.
4. **Silent Broadcasting Bugs (`(N, 1)` vs. `(N,)`)**: Subtracting model predictions `y_hat` of shape `(N, 1)` from targets `y` of shape `(N,)` in NumPy or PyTorch silently broadcasts into an `(N, N)` pairwise difference matrix! `np.mean((y_hat - y) ** 2)` still returns a scalar without raising an error—quietly training the network to predict the constant mean $\bar{y}$ while consuming $O(N^2)$ memory. Always assert `y_hat.shape == y.shape` inside loss functions.
5. **Catastrophic Cancellation in One-Pass Variance**: Computing $\frac{1}{N}\sum x_i^2 - (\frac{1}{N}\sum x_i)^2$ subtracts two nearly equal large numbers when $|\mu| \gg \sigma$ (e.g., Unix timestamps in `float32`), frequently returning negative variance! Always use centered two-pass variance or Welford's online algorithm.

---

**Navigation:** Previous: [Part I Overview](../01-foundations/README.md) | Part Index: [Handbook Home](../index.md) | Next: [Chapter 1.2: Probability, Information Theory & Statistical Inference](./02-probability-information-theory-and-statistics.md)
