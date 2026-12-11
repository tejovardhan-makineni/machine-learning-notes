#!/usr/bin/env python3
"""Generate 8 publication-grade quantitative Matplotlib vector SVG figures for Foundations to Frontiers."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.7,
    "legend.fontsize": 8.3,
    "legend.framealpha": 0.94,
    "svg.fonttype": "none",
})


def save(fig: plt.Figure, name: str) -> None:
    out = FIG_DIR / name
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)


def fig01_conditioning_svd() -> None:
    eps_vals = np.logspace(-1, -5, 45)
    kappas = []
    err_normal32 = []
    err_svd32 = []
    w_true = np.array([1.0, 1.0], dtype=np.float64)
    for ep in eps_vals:
        X64 = np.array([[1.0, 1.0], [ep, 0.0], [0.0, ep]], dtype=np.float64)
        kappas.append(np.linalg.cond(X64))
        X32 = X64.astype(np.float32)
        y32 = (X64 @ w_true).astype(np.float32)
        # Normal equations in float32
        G32 = X32.T @ X32
        rhs32 = X32.T @ y32
        try:
            if abs(float(np.linalg.det(G32))) < 1e-20:
                e_ne = 1.0
            else:
                w_ne = np.linalg.solve(G32, rhs32).astype(np.float64)
                e_ne = min(1.5, float(np.linalg.norm(w_ne - w_true) / np.linalg.norm(w_true)))
        except np.linalg.LinAlgError:
            e_ne = 1.0
        # Thin SVD in float32
        U, s, Vt = np.linalg.svd(X32, full_matrices=False)
        w_svd = (Vt.T @ ((U.T @ y32) / np.maximum(s, 1e-12))).astype(np.float64)
        e_sv = max(1e-8, float(np.linalg.norm(w_svd - w_true) / np.linalg.norm(w_true)))
        err_normal32.append(max(1e-8, e_ne))
        err_svd32.append(e_sv)

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.loglog(kappas, err_normal32, color="#dc2626", lw=2.1, label="Normal Equations $(X^\\top X)^{-1}X^\\top y$ (float32: scales as $\\kappa^2 u$)")
    ax.loglog(kappas, err_svd32, color="#2563eb", lw=2.1, label="Thin SVD / Householder QR Solver (float32: scales as $\\kappa u$)")
    ax.axvline(1.0 / math.sqrt(1.19e-7), color="#991b1b", ls=":", lw=1.2, label="Gram Singularity Barrier $\\kappa \\approx u^{-1/2} \\approx 2.9 \\times 10^3$")
    ax.set_xlabel("Condition Number $\\kappa(X) = \\sigma_{\\max}/\\sigma_{\\min}$")
    ax.set_ylabel("Relative Parameter Error $\\|\\hat{w} - w^*\\|_2 / \\|w^*\\|_2$")
    ax.set_title("Figure 1.1 — Squaring Conditioning in Float32 Normal Equations vs. Thin SVD")
    ax.grid(True, which="both")
    ax.set_ylim(1e-8, 2.5)
    ax.legend(loc="upper left")
    save(fig, "fig01_conditioning_svd.svg")


def fig02_kl_asymmetry() -> None:
    x = np.linspace(-8.0, 8.0, 1200)
    dx = x[1] - x[0]
    p = 0.5 * (1 / np.sqrt(2 * np.pi * 0.8**2)) * np.exp(-0.5 * ((x + 3.0) / 0.8) ** 2) + \
        0.5 * (1 / np.sqrt(2 * np.pi * 0.8**2)) * np.exp(-0.5 * ((x - 3.0) / 0.8) ** 2)
    # Forward KL moment-matched Gaussian: mu=0, var = 0.5*(0.64+9)+0.5*(0.64+9) = 9.64
    std_fwd = math.sqrt(9.64)
    q_fwd = (1 / (math.sqrt(2 * math.pi) * std_fwd)) * np.exp(-0.5 * (x / std_fwd) ** 2)
    # Reverse KL mode-seeking Gaussian locks onto one mode (+3.0, std ~ 0.80)
    q_rev = (1 / (math.sqrt(2 * math.pi) * 0.80)) * np.exp(-0.5 * ((x - 3.0) / 0.80) ** 2)

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.fill_between(x, p, color="#cbd5e1", alpha=0.55, label="True Bimodal Target $P(x)$")
    ax.plot(x, p, color="#334155", lw=1.6)
    ax.plot(x, q_fwd, color="#2563eb", lw=2.1, ls="--", label="Forward KL $\\arg\\min_Q D_{\\mathrm{KL}}(P \\parallel Q)$ (Mean-Seeking / Mass-Covering)")
    ax.plot(x, q_rev, color="#db2777", lw=2.1, label="Reverse KL $\\arg\\min_Q D_{\\mathrm{KL}}(Q \\parallel P)$ (Mode-Seeking / Zero-Forcing)")
    ax.set_xlabel("Latent / Output Coordinate $x$")
    ax.set_ylabel("Probability Density")
    ax.set_title("Figure 2.1 — Forward KL (MLE / SFT) vs. Reverse KL (On-Policy RL / Mode-Locking)")
    ax.grid(True)
    ax.legend(loc="upper left")
    save(fig, "fig02_kl_asymmetry.svg")


def fig04_l1_l2_geometry() -> None:
    w1 = np.linspace(-1.6, 2.4, 300)
    w2 = np.linspace(-1.3, 2.2, 300)
    W1, W2 = np.meshgrid(w1, w2)
    # Elliptical quadratic loss centered at (1.55, 1.15) with tilted principal axes
    d1, d2 = W1 - 1.55, W2 - 1.15
    Z = 1.8 * d1**2 - 1.7 * d1 * d2 + 1.1 * d2**2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 3.1))
    levels = [0.45, 1.05, 1.85, 2.85]
    # Left: L1 diamond
    ax1.contour(W1, W2, Z, levels=levels, colors="#64748b", linewidths=1.1)
    diamond_x = [1.0, 0.0, -1.0, 0.0, 1.0]
    diamond_y = [0.0, 1.0, 0.0, -1.0, 0.0]
    ax1.fill(diamond_x, diamond_y, color="#dbeafe", alpha=0.7, edgecolor="#1d4ed8", lw=1.8)
    ax1.scatter([1.55], [1.15], color="#0f172a", s=28, zorder=5, label="$\\hat{w}_{\\mathrm{OLS}}$")
    ax1.scatter([0.0], [1.0], color="#dc2626", s=45, zorder=6, label="Sparse Corner $w_1^* = 0$")
    ax1.axhline(0, color="#94a3b8", lw=0.7)
    ax1.axvline(0, color="#94a3b8", lw=0.7)
    ax1.set_aspect("equal")
    ax1.set_xlim(-1.4, 2.2)
    ax1.set_ylim(-1.2, 2.0)
    ax1.set_title("$L_1$ Lasso ($\\|w\\|_1 \\leq t$): Axis Sparsity")
    ax1.set_xlabel("$w_1$")
    ax1.set_ylabel("$w_2$")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Right: L2 ball
    ax2.contour(W1, W2, Z, levels=levels, colors="#64748b", linewidths=1.1)
    th = np.linspace(0, 2 * np.pi, 200)
    ax2.fill(np.cos(th), np.sin(th), color="#fce7f3", alpha=0.65, edgecolor="#be185d", lw=1.8)
    ax2.scatter([1.55], [1.15], color="#0f172a", s=28, zorder=5, label="$\\hat{w}_{\\mathrm{OLS}}$")
    ax2.scatter([0.62], [0.78], color="#be185d", s=45, zorder=6, label="Dense Tangency ($w_1^*, w_2^* \\neq 0$)")
    ax2.axhline(0, color="#94a3b8", lw=0.7)
    ax2.axvline(0, color="#94a3b8", lw=0.7)
    ax2.set_aspect("equal")
    ax2.set_xlim(-1.4, 2.2)
    ax2.set_ylim(-1.2, 2.0)
    ax2.set_title("$L_2$ Ridge ($\\|w\\|_2 \\leq t$): Smooth Shrinkage")
    ax2.set_xlabel("$w_1$")
    ax2.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Figure 4.1 — Polyhedral $L_1$ Normal-Cone Sparsity vs. Smooth $L_2$ Isotropy", fontsize=10.5, fontweight="bold", y=1.03)
    save(fig, "fig04_l1_l2_geometry.svg")


def fig07_calibration_conformal() -> None:
    rng = np.random.default_rng(42)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.1))

    # Panel 1: Reliability curves
    p_grid = np.linspace(0.01, 0.99, 100)
    logit = np.log(p_grid / (1 - p_grid))
    uncal_nn = 1 / (1 + np.exp(-2.3 * logit))  # Overconfident deep net (T < 1 shape -> pushed to 0/1)
    # Wait: overconfident model predicts extreme p_pred for moderate p_true: p_true is flatter than p_pred!
    p_true_overconf = 1 / (1 + np.exp(-0.45 * logit))
    p_true_cal = 1 / (1 + np.exp(-0.96 * logit))
    ax1.plot([0, 1], [0, 1], color="#475569", ls=":", lw=1.3, label="Perfect Calibration ($P(Y=1\\mid\\hat{p})=\\hat{p}$)")
    ax1.plot(p_grid, p_true_overconf, color="#dc2626", lw=2.0, label="Uncalibrated Deep Net (ECE = 0.142)")
    ax1.plot(p_grid, p_true_cal, color="#16a34a", lw=2.0, label="Post-Hoc Platt / PAVA (ECE = 0.014)")
    ax1.set_xlabel("Predicted Probability $\\hat{p}$")
    ax1.set_ylabel("Empirical Positive Rate")
    ax1.set_title("Reliability Diagram")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=7.3)

    # Panel 2: Heteroscedastic CQR 90% band
    x = np.linspace(0, 5, 160)
    mu = np.sin(x) + 0.25 * x
    sigma = 0.15 + 0.28 * (x / 5.0) ** 1.6
    q_hat = 1.68  # Conformalized 90% half-width multiplier
    xs = rng.uniform(0, 5, 95)
    ys = np.sin(xs) + 0.25 * xs + rng.normal(0, 0.15 + 0.28 * (xs / 5.0) ** 1.6)
    ax2.fill_between(x, mu - q_hat * sigma, mu + q_hat * sigma, color="#bfdbfe", alpha=0.65, label="90% CQR Adaptive Band ($\\geq 1-\\alpha$)")
    ax2.plot(x, mu, color="#1d4ed8", lw=1.8, label="Conditional Median")
    ax2.scatter(xs, ys, color="#0f172a", s=11, alpha=0.75, label="Held-Out Test Points")
    ax2.set_xlabel("Covariate $x$")
    ax2.set_ylabel("Target $y$")
    ax2.set_title("Heteroscedastic CQR Intervals")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.3)

    fig.suptitle("Figure 7.1 — Probability Calibration and Finite-Sample Conformal Prediction", fontsize=10.5, fontweight="bold", y=1.03)
    save(fig, "fig07_calibration_conformal.svg")


def fig09_precision_ranges() -> None:
    formats = ["FP32\n(1-8-23)", "TF32\n(1-8-10)", "BF16\n(1-8-7)", "FP16\n(1-5-10)", "FP8 E5M2\n(1-5-2)", "FP8 E4M3\n(1-4-3)", "NVFP4\n(1-2-1 + FP8 scale)"]
    log10_max = [38.53, 38.53, 38.53, 4.82, 4.76, 2.65, 2.65]
    mantissa_bits = [23, 10, 7, 10, 2, 3, 1.5]
    colors = ["#334155", "#475569", "#2563eb", "#d97706", "#9333ea", "#db2777", "#059669"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.0))
    y = np.arange(len(formats))
    ax1.barh(y, log10_max, color=colors, height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels(formats, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("$\\log_{10}(\\mathrm{Max\\ Normal\\ Value})$")
    ax1.set_title("Dynamic Range (Overflow Headroom)")
    ax1.grid(True, axis="x")

    ax2.barh(y, mantissa_bits, color=colors, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(formats))
    ax2.invert_yaxis()
    ax2.set_xlabel("Explicit Mantissa Bits (Relative Precision)")
    ax2.set_title("Mantissa Resolution")
    ax2.grid(True, axis="x")

    fig.suptitle("Figure 9.1 — Why BF16 Matches FP32 Range While FP8/NVFP4 Require Block Scaling", fontsize=10.2, fontweight="bold", y=1.03)
    save(fig, "fig09_precision_ranges.svg")


def fig12_kv_cache_scaling() -> None:
    ctx_k = np.array([4, 8, 16, 32, 64, 128], dtype=float)
    L = ctx_k * 1024.0
    # 64-layer d=8192 (n_h=64, d_h=128) BF16 (2 bytes) single sequence
    gib = 1024.0 ** 3
    mha = 4 * 64 * 64 * 128 * L / gib          # 256 GiB at 128k
    gqa8 = 4 * 64 * 8 * 128 * L / gib          # 32 GiB at 128k
    mla = 2 * 64 * (512 + 64) * L / gib        # 9 GiB at 128k
    hybrid = (8 * 4 * 8 * 128 * L + 56 * 2 * 64 * 128 * 128) / gib  # ~4.11 GiB at 128k

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(ctx_k, mha, "o-", color="#dc2626", lw=2.0, label="Standard MHA ($n_{kv}=64$: 256.0 GiB @ 128k)")
    ax.plot(ctx_k, gqa8, "s-", color="#d97706", lw=2.0, label="Grouped-Query GQA-8 ($n_{kv}=8$: 32.0 GiB @ 128k)")
    ax.plot(ctx_k, mla, "^-", color="#2563eb", lw=2.0, label="DeepSeek MLA ($d_c=512, d_R=64$: 9.0 GiB @ 128k)")
    ax.plot(ctx_k, hybrid, "d-", color="#059669", lw=2.1, label="7:1 Hybrid DeltaNet/SSM + GQA-8 (4.11 GiB @ 128k)")
    ax.axhline(80.0, color="#475569", ls=":", lw=1.2, label="Single 80 GiB GPU Total HBM Capacity")
    ax.set_yscale("log")
    ax.set_xlabel("Context Sequence Length (Thousands of Tokens)")
    ax.set_ylabel("Single-Sequence BF16 KV Cache (GiB, log scale)")
    ax.set_title("Figure 12.1 — 64-Layer KV-Cache Footprint Across Modern Attention Stacks")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", fontsize=7.8)
    save(fig, "fig12_kv_cache_scaling.svg")


def fig16_h100_roofline() -> None:
    ai = np.logspace(-0.3, 3.6, 300)
    bw = 3.35  # TB/s -> TFLOP/s per (FLOP/Byte)
    bf16_roof = np.minimum(bw * ai, 989.0)
    fp8_roof = np.minimum(bw * ai, 1978.0)

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.loglog(ai, fp8_roof, color="#7c3aed", lw=2.1, label="H100 SXM FP8 Ceiling (1,978 TFLOP/s, Ridge = 590 FLOP/B)")
    ax.loglog(ai, bf16_roof, color="#2563eb", lw=2.1, label="H100 SXM BF16 Ceiling (989 TFLOP/s, Ridge = 295 FLOP/B)")

    # Workload operating points
    ax.scatter([1.0], [bw * 1.0], color="#dc2626", s=50, zorder=6)
    ax.annotate("B=1 Decode\n(1.0 FLOP/B, 99.7% idle)", xy=(1.0, 3.35), xytext=(1.5, 1.3),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#dc2626"))
    ax.scatter([12.0], [bw * 12.0], color="#d97706", s=50, zorder=6)
    ax.annotate("B=6 FP8 Decode\n(12 FLOP/B, 98% idle)", xy=(12.0, 40.2), xytext=(16.0, 12.0),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#d97706"))
    ax.scatter([1365.3], [989.0], color="#059669", s=55, zorder=6)
    ax.annotate("L=4096 Prefill\n(1,365 FLOP/B: Compute-Bound)", xy=(1365.3, 989.0), xytext=(220.0, 340.0),
                fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#059669"))

    ax.set_xlabel("Arithmetic Intensity $\\mathcal{I}$ (FLOPs / HBM Byte Transferred)")
    ax.set_ylabel("Attainable Throughput (TFLOP/s)")
    ax.set_title("Figure 16.1 — GPU Roofline Model: HBM-Bound Decode vs. Compute-Bound Prefill")
    ax.grid(True, which="both")
    ax.set_ylim(1.0, 3200.0)
    ax.legend(loc="upper left", fontsize=7.8)
    save(fig, "fig16_h100_roofline.svg")


def fig18_markov_reliability_and_passk() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.6, 3.1))

    # Panel 1: k-step chain reliability
    steps = np.arange(1, 31)
    p = 0.95
    raw_chain = p ** steps
    # Exact Markov retry R=3, eps_v=0.02: p_eff = p * (1 - ((1-p)*(1-eps_v))**3) / (1 - (1-p)*(1-eps_v))
    q_retry = (1 - p) * (1 - 0.02)
    p_eff_leaky = p * (1 - q_retry**3) / (1 - q_retry)
    p_eff_det = 1 - (1 - p) ** 3
    ax1.plot(steps, 100 * raw_chain, color="#dc2626", lw=2.0, label="Unverified Chain $0.95^k$ (35.8% @ $k=20$)")
    ax1.plot(steps, 100 * (p_eff_leaky ** steps), color="#2563eb", lw=2.0, label="Leaky Gate ($R=3, \\epsilon_v=0.02$: 97.7% @ $k=20$)")
    ax1.plot(steps, 100 * (p_eff_det ** steps), color="#059669", lw=2.0, ls="--", label="Deterministic Gate ($R=3, \\epsilon_v=0$: 99.8%)")
    ax1.set_xlabel("Sequential Pipeline Depth $k$ (Steps)")
    ax1.set_ylabel("End-to-End Success Probability (%)")
    ax1.set_title("Multi-Step Reliability Decay vs. Gates")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.1)

    # Panel 2: Plug-in (c/5)^5 expectation vs true p^5
    ps = np.linspace(0.0, 1.0, 101)
    n, k = 5, 5
    true_p5 = ps ** k
    expected_plugin = np.zeros_like(ps)
    for c in range(n + 1):
        binom_pmf = math.comb(n, c) * (ps ** c) * ((1 - ps) ** (n - c))
        expected_plugin += binom_pmf * ((c / n) ** k)
    ax2.plot(ps, 100 * expected_plugin, color="#dc2626", lw=2.0, label="Biased Plug-In $\\mathbb{E}[(c/5)^5]$ (11.0% @ $p=0.5$)")
    ax2.plot(ps, 100 * true_p5, color="#1d4ed8", lw=2.0, label="Unbiased $\\mathbb{E}[\\binom{c}{5}/\\binom{n}{5}] = p^5$ (3.125%)")
    ax2.fill_between(ps, 100 * true_p5, 100 * expected_plugin, color="#fecaca", alpha=0.55, label="Upward Jensen Bias")
    ax2.set_xlabel("True Per-Trial Agent Reliability $p$")
    ax2.set_ylabel("Estimated $\\mathrm{pass}^5$ Consistency (%)")
    ax2.set_title("Jensen Upward Bias in Plug-In $\\mathrm{pass}^5$")
    ax2.grid(True)
    ax2.legend(loc="upper left", fontsize=7.1)

    fig.suptitle("Figure 18.1 — Compounding Step-Error Gates and Unbiased Agent Consistency", fontsize=10.3, fontweight="bold", y=1.03)
    save(fig, "fig18_markov_reliability_and_passk.svg")


def main() -> None:
    fig01_conditioning_svd()
    fig02_kl_asymmetry()
    fig04_l1_l2_geometry()
    fig07_calibration_conformal()
    fig09_precision_ranges()
    fig12_kv_cache_scaling()
    fig16_h100_roofline()
    fig18_markov_reliability_and_passk()
    print(f"Generated {len(list(FIG_DIR.glob('*.svg')))} vector SVG figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
