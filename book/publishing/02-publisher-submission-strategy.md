# Publisher Submission Strategy & Dual-Edition Contract Guide

## 1. Tiered Publisher Targeting Matrix

Because **Foundations to Frontiers** combines rigorous mathematical derivations, runnable Python/PyTorch mechanics, and Staff-level production systems engineering — and is already complete as a full 22-chapter manuscript (~140,000 words; ~300 pages in compact single-spaced 7×10 evaluation proof, corresponding to ~420–460 pages in standard commercial 7×10 trade print layout) — you are submitting from an unusually strong position where acquisitions editors face near-zero non-delivery risk.

| Rank | Target Publisher & Imprint | Why It Fits | Submission Portal / Route | Open-Online + Commercial-Print Precedent |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **O'Reilly Media** | Premier industry reach for Staff/Practitioner AI engineering (*AI Engineering*, *Designing Data-Intensive Applications*, *Hands-On ML*). Strong corporate O'Reilly Learning distribution + print authority. | [oreilly.com/work-with-us.html](https://www.oreilly.com/work-with-us.html) (`proposals@oreilly.com`) | *Python Data Science Handbook* (Jake VanderPlas) — GitHub open notebooks retained alongside commercial O'Reilly print/ebook edition. |
| **2** | **MIT Press** (*Adaptive Computation and Machine Learning* series) | Premier academic-practitioner imprint in ML/AI (*Deep Learning* by Goodfellow/Bengio/Courville; *Probabilistic Machine Learning* by Kevin Murphy). Undergoes formal external academic peer review. | Computer Science & AI Acquisitions Editor via [mitpress.mit.edu/for-authors](https://mitpress.mit.edu/for-authors/) | **Gold standard** for free HTML web edition + exclusive MIT Press hardcover/ebook (*Goodfellow et al.*, *Sutton & Barto*, *Prince's Understanding Deep Learning*). |
| **3** | **Manning Publications** | Deeply technical code-and-architecture audience (*Build a Large Language Model (From Scratch)*); MEAP (Manning Early Access Program) enables early reader adoption and feedback months before print. | [manning.com/write-for-us](https://www.manning.com/write-for-us) | Negotiable companion open-source repo + selected free web chapters. |
| **4** | **Cambridge University Press** / **CRC Press (Chapman & Hall)** | Leading university-practitioner crossover (*Dive into Deep Learning*; *Mathematics for Machine Learning*; CRC *Machine Learning & Pattern Recognition* series); strong graduate seminar and course adoption. | Formal proposal + 3 sample chapters + full draft PDF for external academic referees. | *Dive into Deep Learning* (Zhang, Lipton, Li, Smola) & *Mathematics for Machine Learning* (Deisenroth et al.) both maintain free online web editions. |
| **5** | **No Starch Press** / **Addison-Wesley (Pearson)** | High editorial craft and durable shelf life for foundational systems-and-math engineering volumes. | [nostarch.com/writeforus](https://nostarch.com/writeforus) | Standard companion code/labs repository carve-out. |

---

## 2. Choosing Between Academic-Crossover Presses and Commercial Practitioner Presses

- **University & Academic-Crossover Presses (MIT Press, Cambridge University Press, CRC Press):** Best suited if you prioritize formal external peer review by university and research-lab faculty, graduate course adoption, and contractual support for maintaining a permanently free HTML web edition alongside an exclusive hardcover/ebook edition.
- **Commercial Practitioner Presses (O'Reilly Media, Manning Publications):** Best suited if you prioritize broad industry distribution, enterprise learning-platform integration, early-access digital programs, and fast commercial production cycles.

> **Simultaneous Submission Etiquette:** Commercial technical publishers generally welcome simultaneous proposal queries when disclosed transparently. University presses accept initial editorial inquiries simultaneously, though once an editor sends the complete manuscript to external faculty referees, they typically request a 4–6 week exclusive peer-review window.

---

## 3. Recommended Sample Chapters to Attach With Your Query

Most publisher portals ask for the **Book Proposal (`01-book-proposal.md`)** plus **3 representative sample chapters** (offering the complete 22-chapter typeset PDF immediately upon request):

1. **Chapter 2** (*Uncertainty, Information, Experimentation, and Causal Uplift*) — demonstrates mathematical precision, forward/reverse KL geometry, online A/B testing rigor (`CUPED`), and Doubly-Robust causal uplift.
2. **Chapter 12** (*Inside the Modern Transformer — GQA, MLA, Hybrid SSMs, RoPE, and Sparse MoE*) — demonstrates late-2026 architectural depth, KV-cache scaling curves, and clean PyTorch engineering.
3. **Chapter 16** (*The Physics of LLM Inference — Roofline Bounds, PagedAttention, P/D Disaggregation, and Quantization*) **or Chapter 19** (*Evaluating, Benchmarking, and Securing Autonomous Agents*) — demonstrates hardware-grounded systems analysis that competing titles omit.

---

## 4. Dual-Edition Contract Clause Playbook

When negotiating the publishing agreement, request a standard **Prior Open-Source Companion Carve-Out Addendum**:
1. **Companion Lab Code (`tejovardhan-makineni/mlearning`) & Reference Listings**: Exempted under the MIT License as companion software and courseware.
2. **Concise Open Web Field Notes (`docs/`) vs. Commercial Book Manuscript (`book/`)**:
   - Under **MIT Press / Cambridge / CRC Open-Online Model**: Author retains the right to host a free non-downloadable HTML web edition while granting the Publisher exclusive worldwide print, commercial PDF/EPUB/Kindle ebook, audiobook, and translation rights.
   - Under **O'Reilly / Manning Exclusive-Text Model**: `book/` (whose long-form narrative prose, quantitative vector figures, 66 exercises, and 66 worked solutions carry Author-Retained Copyright under `book/COPYRIGHT-NOTICE.md`) serves as the exclusive commercial book text, while the concise cheat-sheet notes in `docs/` serve as an open-source companion reference directing readers to the published book.

---

## 5. Ready-to-Send Acquisitions Query Email Template

```text
Subject: Book Proposal (Complete 22-Chapter Manuscript): Foundations to Frontiers — Engineering ML, LLMs & Autonomous Agents

Dear [Acquisitions Editor Name / Editorial Team],

I am writing to submit a proposal—backed by a complete, technically audited 22-chapter manuscript (~140,000 words; ~420–460 standard trade print pages, available immediately as a compact typeset 7x10-inch evaluation PDF)—for a practitioner and graduate-level volume titled:

  Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents
  (Mathematical Principles, Architecture Internals, and Production Systems)

Between 2023 and 2026, AI engineering split into two disconnected bookshelves: mathematical textbooks (Bishop, Murphy) that stop prior to modern LLM serving, verifiable-reward RL, and agentic systems, and high-level applied guides (Huyen) that intentionally omit derivations and numerical/hardware mechanics. Foundations to Frontiers bridges both in a single cohesive volume—taking readers from linear algebra, causal uplift, GBDTs vs. TabPFN-v2, and Conformal Prediction through GQA/MLA & Hybrid SSM Transformers, 5D MoE parallelism, Dr. GRPO & multi-turn agentic RL, Hybrid/ColPali RAG, GPU Roofline & Disaggregated P/D inference, MCP/A2A multi-agent reliability math, unbiased pass^k evaluation, and Rectified Flow / VLA / JEPA multimodal systems.

Every chapter includes concrete numerical walkthroughs, quantitative plots and architecture diagrams, verified dependency-light Python/PyTorch implementations, production failure-mode postmortems, and three end-of-chapter problems (with all 66 worked solutions completed in Appendix B). The book is also paired with an open-source companion lab repository of 58 offline-ready Jupyter notebooks.

Attached please find:
  1. The full Book Proposal (market analysis, competitive matrix, readership, and annotated 22-chapter TOC)
  2. Sample Chapters 2, 12, and 16 (complete typeset 7x10-inch manuscript PDF available immediately upon request)

[Insert 2–3 sentences of your personal engineering/research bio here.]

Thank you for your time and consideration. I would welcome the opportunity to discuss how this volume could fit your [AI / Machine Learning / Systems] list.

Best regards,
Tejo Vardhan Makineni
https://github.com/tejovardhan-makineni
```
