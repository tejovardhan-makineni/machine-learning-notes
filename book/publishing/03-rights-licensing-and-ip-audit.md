# Rights, Licensing & Intellectual Property Readiness Audit

**Audit Date:** December 11, 2026  
**Scope:** Complete 22-chapter book manuscript (`book/manuscript/`), compiled reading edition (`book/BOOK_READING_EDITION.md`), typeset 7×10-inch PDF (`book/dist/`), and relationship to open-source reference files (`docs/`).

---

## 1. Text, Equation & Code Provenance

| Asset Category | Provenance | Third-Party Clearing Required? | Audit Status |
| :--- | :--- | :---: | :--- |
| **Long-Form Narrative Prose (`book/manuscript/`)** | Original clean-room exposition authored for this project; zero copied paragraphs from commercial textbooks or proprietary vendor docs. | **No** | Cleared |
| **Mathematical Formulations & Proofs** | Standard mathematical facts and clean-room step-by-step derivations citing primary peer-reviewed papers (`Appendix C`). Mathematical ideas/equations are non-copyrightable under 17 U.S.C. § 102(b); presentation and notation are standardized specifically for this volume. | **No** | Cleared |
| **Figures, Quantitative Plots & Diagrams** | 100% original vector assets generated from repository source (`book/tools/generate_figures.py` `Matplotlib` quantitative SVG plots in `book/figures/*.svg` + `Mermaid` architectural diagrams). Zero scraped web images, zero paper screenshots, zero third-party CC BY-SA or NC assets. | **No** | Cleared |
| **Python / NumPy / PyTorch Reference Listings** | Original minimal educational implementations written against standard open-source APIs (`Python PSF`, `NumPy BSD`, `PyTorch BSD-3`), dual-usable under the MIT License. | **No** | Cleared |
| **Benchmark & Model Trademarks** | Nominative fair-use technical references (*PyTorch*, *NVIDIA Hopper/Blackwell*, *Llama*, *DeepSeek*, *Gemini*, *Claude*, *XGBoost*, *LightGBM*, *CatBoost*) attributed accurately without implying vendor endorsement; standard colophon trademark disclaimer included in `00-front-matter.md`. | **No** | Cleared |

---

## 2. Dual-Edition Licensing Alignment (`docs/` vs. `book/`)

A critical pitfall when turning an open-source GitHub repository into a commercially published book is **inadvertently granting irrevocable commercial book-republishing rights (`CC BY 4.0`) on the exact book manuscript text** prior to signing a publisher contract:
- If the verbatim 22-chapter book manuscript were licensed under `CC BY 4.0`, any third-party print-on-demand aggregator could legally sell print copies on Amazon while attributing the author — which causes traditional commercial publishers (O'Reilly, Manning, Wiley, Pearson) to reject exclusive print deals.
- **How This Repository Solves That Cleanly:**
  1. Root `LICENSE` and `LICENSE-DOCS` explicitly scope `CC BY 4.0` to **`docs/` and `README.md`** (the concise online engineering field notes).
  2. `book/COPYRIGHT-NOTICE.md` and `book/manuscript/00-front-matter.md` explicitly reserve commercial print, ebook, and translation copyright in **`book/`** (`Copyright © 2026 Tejo Vardhan Makineni. All print and commercial book-edition rights reserved.`), while licensing all code listings inside `book/` under **MIT**. `CONTRIBUTING.md` explicitly scopes community `CC BY 4.0` PRs to `docs/` so sole-author title over `book/` remains unencumbered.
  3. **Chain-of-Title & Quantitative Expansion Delta**: Git history confirms `100%` single-author title (`Tejo Vardhan Makineni`, zero external third-party copyright claimants). Relative to the concise `docs/` quick-reference notes (~`38,000` words of reference tables and bullet summaries), `book/` constitutes a ~`3.6x` long-form narrative expansion (~`140,000` words) adding chapter-opening case studies, step-by-step numerical walkthroughs, 8 quantitative `Matplotlib` vector figures, 22 boxed production postmortems, and 66 original end-of-chapter problems with 66 complete worked solutions (`Appendix B`).
  4. Note: If you choose to keep `book/` inside this public GitHub repo prior to signing with an exclusive commercial publisher (like O'Reilly or Manning), you may keep it visible as an **Open Evaluation Draft** under Author-Retained Copyright (just like *Understanding Deep Learning* or *Forecasting: Principles and Practice*), or move `book/` to a private repository upon contract signature if required by the publisher's legal team. (Academic open-online presses like **MIT Press** and **Cambridge University Press** permit public online hosting permanently!)

---

## 3. Pre-Submission Portability & Hygiene Checks

Automated build verification (`book/tools/build_book.py --check`) enforces:
- Zero `obsidian://` or `file:///Users/...` machine-local URIs in Markdown, HTML, or PDF link annotations.
- Zero broken internal cross-references or missing figures.
- 100% complete worked solutions in `Appendix B` matching all 66 chapter exercises (`3 exercises × 22 chapters`).
- Valid Python 3.12 AST syntax across every code listing in the book.
