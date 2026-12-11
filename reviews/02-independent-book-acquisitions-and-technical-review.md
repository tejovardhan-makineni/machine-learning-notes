# Independent Acquisitions Board, Technical Copyediting & Print-Production Review — Book Edition v1.0 Audit & Resolution Log

**Audit Date:** December 11, 2026  
**Review Protocol:** Three zero-context, read-only independent reviewer agents audited the complete book submission package (`book/publishing/01..04`, `COPYRIGHT-NOTICE.md`), Front Matter, all 6 Part Openers, all 22 Chapters (`138,342` words), all 66 Worked Solutions (`Appendix B`), `Appendices A & C`, `Glossary & Index`, `BOOK_READING_EDITION.md`, and `book/tools/build_book.py`.

---

## 1. Acquisitions & Commercial Readiness Fixes Enacted

1. **Removed Private Career/Visa Commentary from Public Submission Strategy**: Removed all `EB-1A` references from `book/publishing/02-publisher-submission-strategy.md`, framing academic-crossover presses (MIT Press, Cambridge, CRC) vs. commercial practitioner presses (O'Reilly, Manning) strictly around peer-review rigor, university adoption, and corporate distribution.
2. **Reconciled Word & Page Count Specifications**: Standardized `01-book-proposal.md` and `02-publisher-submission-strategy.md` to report both the compact single-spaced 7×10 evaluation proof page count and the equivalent ~420–460-page standard commercial trade layout.
3. **Fixed Raw LaTeX Escapes & Closed Dual-Edition Rights Gaps**:
   - Fixed backticked LaTeX (`$\tau$-bench`, `$\mu\text{P}$`, `$\pi_0$`, `$\kappa$`) across `01-book-proposal.md`, `04-ai-use-and-human-author-signoff.md`, and root `README.md`.
   - Updated root `CONTRIBUTING.md` and `README.md` to scope `CC BY 4.0` explicitly to `docs/` while preserving Author-Retained Copyright on `book/`.
   - Expanded the Trademark Colophon (`©` symbol, *CUDA, Meta Llama, DeepSeek, Google Gemini/Gemma/TPU, Anthropic Claude, Qwen, Apache Spark*), removed the visible `[Author Action Slot]` dedication placeholder from compiled front matter, and documented single-author git chain-of-title and expansion metrics in `03-rights-licensing-and-ip-audit.md`.
4. **Added 8 Quantitative `Matplotlib` Vector SVG Figures (`book/figures/`)**:
   - `fig01_conditioning_svd.svg` (Ch 1: SVD singular spectrum & `float32` normal-equations vs. SVD error vs. $\kappa(\mathbf{A})$)
   - `fig02_kl_asymmetry.svg` (Ch 2: Bimodal density $P(x)$ vs. mean-seeking Forward KL and mode-seeking Reverse KL Gaussian fits)
   - `fig04_l1_l2_geometry.svg` (Ch 4: Elliptical loss contours intersecting the $L_1$ diamond corner vs. $L_2$ ball)
   - `fig07_calibration_conformal.svg` (Ch 7: Reliability calibration curve & `CQR` $90\%$ finite-sample conformal interval band)
   - `fig09_precision_ranges.svg` (Ch 9: IEEE/Tensor-Core floating-point exponent range vs. mantissa precision across `FP32`, `BF16`, `FP16`, `FP8`, `NVFP4`)
   - `fig12_kv_cache_scaling.svg` (Ch 12: 64-layer KV-cache memory scaling across `MHA`, `GQA-8`, `MLA`, and `7:1 Hybrid SSM`)
   - `fig16_h100_roofline.svg` (Ch 16: Log-log GPU Roofline curve contrasting HBM-bound Decode against compute-bound Prefill)
   - `fig18_markov_reliability_and_passk.svg` (Ch 18/19: 20-step sequential decay vs. verified Markov retries, and plug-in $(c/5)^5$ upward Jensen bias vs. true $p^5$)

---

## 2. Unified Book House Stylesheet Enacted Across Chapters 1–22 & Appendix B

- **Decimal Section Numbering Book-Wide**: Every chapter (`Ch 1`–`Ch 22`) uses chapter-prefixed decimal `H2` headings (`## 1.1` through `## 22.4`) with zero stray intra-chapter `---` horizontal dividers.
- **Uniform Subheadings & Self-Testing Listings**: Standardized `### Worked Numerical Example X.1 — ...`, `### Listing X.1 — ...`, `1. ... 2. ...` numbered `Key Engineering Takeaways`, varied Postmortem prose structures, canonical `\ln` / `\mathrm{tr}` / `\parallel` notation, and `if __name__ == "__main__":` runtime invariant assertions across all 22 chapter listings.
- **Uniform Appendix B Structure**: Every chapter in `Appendix B` uses `## Chapter X Solutions — <Title>` with `**(a)**` / `**(b)**` sub-part labels matching the exercises and `---` dividers strictly between chapters.

---

## 3. All 18 Mathematical, Algorithmic & PyTorch Fixes Enacted

1. **Ch 1 (`ch01`)**: Corrected Läuchli worked-example target vector to $\mathbf{y} = [2, 10^{-4}, 10^{-4}]^\top$ matching $\mathbf{X}[1, 1]^\top$.
2. **Ch 2 & Ch 4 (`ch02`, `ch04`, `Appendix B`)**: Clarified `Solution 2.3(b)` propensity variance $\Theta(e^*(\mathbf{x})/\hat{e}(\mathbf{x})^2)$; aligned `ch04` GD iteration rounding (`13,829`) and printed unsquared coordinate biases $\mathrm{Bias}_1, \mathrm{Bias}_2$ in `Solution 4.1(b)`.
3. **Ch 7 (`ch07` & `docs/02/04`)**: Fixed Sufficiency conditional independence to $Y \perp\!\!\!\perp A \mid \hat{Y}$ (replacing $Y \perp\!\!\!\perp \hat{Y}$); guarded `cqr_conformal_intervals` when $\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil > n_{\mathrm{cal}}$ by returning infinite intervals $(-\infty, +\infty)$ preserving finite-sample validity.
4. **Ch 8 & Ch 9 (`ch08`, `ch09`)**: Updated `Muon` quintic divergence boundary to exact $\sigma_i > 1.264$; hardened `apply_2d_rope` device/dtype handling.
5. **Ch 10 (`ch10`)**: Corrected $56^2 \times 49 \times 384^2 = 22{,}658{,}678{,}784$ MACs; added deterministic `__main__` self-test assertions to `Listing 10.1`.
6. **Ch 11 (`ch11` & `docs/03/04`)**: Corrected directed-edge Dirichlet energy prefactor to $\frac{1}{4}\sum_{(i,j)\in\tilde{\mathcal{E}}}$; wrapped `ConservativeEGNNPotential.forward` in `with torch.enable_grad(): pos = coords.detach().clone().requires_grad_(True)` so force evaluation works inside `torch.no_grad()` without mutating caller inputs; added radial damping note, `__main__` test, and $\mathbf{a} \neq \mathbf{0}$ in `Exercise 11.1(a)`.
7. **Ch 12 (`ch12` & `docs/04/01`)**: Fixed row-vector rotary inner product $\mathbf{q}_{t,i}^R(\mathbf{k}_j^R)^\top$; moved `LossFreeMoERouter` bias step out of `forward()` into `@torch.no_grad() def update_expert_biases(...)` for activation-checkpointing safety; added `dtype=torch.float32` in `build_rope_cache`, $\|\mathbf{k}_t\|_2 = 1$ in `Gated DeltaNet`, `4x` content vs. `3.4x` total MLA prefill FLOP note, and **Dynamic Sparse Attention (`NSA`/`MoBA`/`DSA`)**.
8. **Ch 13 (`ch13` & `docs/04/02`)**: Fixed `MTP` upper summation bound to $L - 1 - k$; clarified `(0.513, 0.487)` exponents, `DP x CP` ZeRO-1 sharding, activation memory + staged context extension, and separate weight/grad numbers in `Solution 13.3(a)`.
9. **Ch 14 (`ch14` & `docs/04/03`)**: Corrected `QLoRA` double-quantization footprint to `4.127 bits/param` ($33.63\text{ GiB}$ weights + $3.09\text{ GiB}$ LoRA $= 36.72\text{ GiB}$); stored `merged` as a registered PyTorch buffer in `LoRALinear`; added async `RLVR` rollout-trainer `FP8`/`BF16` drift and `TIES`/`DARE`/`WSD` model merging.
10. **Ch 15 (`ch15`)**: Added inline first-use definitions for `BM25` and `HyDE`, wrote $\sum_{t \in \mathrm{unique}(q)}$, and refined `0.9499` at $K_0=455$ in `Solution 15.2`.
11. **Ch 16 (`ch16` & `docs/04/05`)**: Added `compute_tflops: float | None = None` override to `calculate_serving_envelope` so Blackwell `NVFP4` (`9,000 TFLOP/s`) reproduces `Solution 16.1` identically; clarified active MoE decode bytes, $\alpha_i(\tilde{x}_i)$, and compensating factor $s_j$.
12. **Ch 17 (`ch17` & `docs/05/01`)**: Clarified byte offsets `35–36` inside the timestamp starting at offset `18`; replaced impossible `7.5x–8.3x` at $T=25$ with exact `6.31x–6.86x` ($7.5\times\text{--}8.3\times$ at 50 turns); connected the $1.4\text{M}$-token unpaginated incident to the $700\text{k}$ paginated baseline; added `<think>`-to-`CFG` tag switching; updated `BoundedReActExecutor` (and `Solution 17.3(b)`) to pop `"idempotency_key"` from `parsed_args` and mandate it on `mutates_state=True` tools.
13. **Ch 21 (`ch21` & `docs/06/02`)**: Fixed `ResidualVectorQuantizer` to apply the Straight-Through Estimator **once outside the codebook loop** (`1x` $\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{rec}}$ instead of $8\times$); updated `FlowMatchingVLAActionHead` to attend jointly over `torch.cat([context, norm_h], dim=1)` eliminating per-step bimodal chatter.
14. **Ch 18–20, Ch 22 & Back Matter**: Added $\epsilon_{\mathrm{FN}}$ note (`Ch 18`), input validation (`Ch 19`), `time_shift > 0` & full-MHA note (`Ch 20`), Snowflake SQL note & `20 ms` short-reply network overhead in `Exercise 22.3` (`Ch 22`), Markov retry ceiling + `O(nd(\log n + D))` CART/RF + VRAM-fit/KV check (`Appendix A`), expanded 60-work `Appendix C` with exact quoted titles (`CodeAct`, `Score-SDE`, `MM-DiT`, `Moshi`, `NaViT`, `JEPA`, `MMD`), and added granular `§X.Y` section locators to `Glossary and Subject Index`.

---

## 4. Print-Production Upgrades Enacted in `book/tools/build_book.py`

1. Switched MathJax from `tex-svg.js` ($31.4\text{ MB}$ vector-path expansion) to **`tex-chtml.js`** (compact `< 8 MB` email-ready PDF with subsetted WOFF2 math fonts and selectable math symbols).
2. Fixed cover `<br>` word spacing, suppressed cover page number via `@page :first`, added asymmetric recto/verso binding gutters (`0.85in` spine, `0.62in` outer edge), and placed **Copyright Colophon -> Table of Contents -> Preface & Reader's Guide** in canonical print-book sequence.
3. Removed blanket `page-break-inside: avoid` from `.codehilite` and `table` (using `thead { display: table-header-group; } tr { break-inside: avoid; }`) to eliminate half-page blank voids, and placed **Back Matter (`Appendices A–C` & `Glossary`)** at top level rather than nested under `Part VI`.
4. Fixed GFM em-dash double-hyphen TOC anchors in `BOOK_READING_EDITION.md`, eliminated `ZXQTOKEN` HTML heading-ID pollution, inlined `book/figures/*.svg` quantitative plots, and added `pypdf` post-build assertions verifying zero `"ZXQTOKEN"`, `"Author Action Slot"`, or unrendered Mermaid strings on any page.
