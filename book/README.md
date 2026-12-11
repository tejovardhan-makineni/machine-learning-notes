# Book Edition — *Foundations to Frontiers*

**Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents**  
*Mathematical Principles, Architecture Internals, and Production Systems*  
**Author:** Tejo Vardhan Makineni

This directory contains the complete, publisher-ready **22-chapter book manuscript**, **four reference appendices** (including complete worked solutions to all 66 end-of-chapter problems), **acquisitions proposal & rights package**, and **automated 7×10-inch print-typesetting pipeline**.

---

## Quick Navigation

- **[Single-Volume Continuous Reading Edition (`BOOK_READING_EDITION.md`)](BOOK_READING_EDITION.md)** — Complete front-to-back book manuscript with clickable table of contents, narrative chapter introductions, mathematical derivations, worked numerical walkthroughs, code listings, production postmortems, 66 exercises, and complete worked solutions.
- **[Typeset 7×10-Inch Book PDF (`dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf`)](dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf)** — Print-formatted evaluation proof ready for publisher acquisitions review and external peer referees.
- **Publisher Submission Package ([`publishing/`](publishing/))**:
  - [`01-book-proposal.md`](publishing/01-book-proposal.md) — Executive pitch, market gap, competitive matrix (vs. Huyen, Bishop, Raschka, Murphy, Géron), target readership, and annotated 22-chapter TOC.
  - [`02-publisher-submission-strategy.md`](publishing/02-publisher-submission-strategy.md) — Tiered publisher targeting (O'Reilly, MIT Press, Manning, Cambridge/CRC, No Starch), dual open-online + commercial-print contract strategy, sample chapter selection, and query email template.
  - [`03-rights-licensing-and-ip-audit.md`](publishing/03-rights-licensing-and-ip-audit.md) — Clean-room provenance audit and dual-edition copyright separation ([`COPYRIGHT-NOTICE.md`](COPYRIGHT-NOTICE.md)).
  - [`04-ai-use-and-human-author-signoff.md`](publishing/04-ai-use-and-human-author-signoff.md) — Ready-to-use publisher questionnaire disclosure and chapter-by-chapter human author sign-off log.

---

## Rebuilding & Verifying the Book

From the repository root, run:

```bash
python3 book/tools/build_book.py
```

This deterministically:
1. Validates all 33 modular manuscript files (`manuscript/00-front-matter.md`, 6 Part Openers, `ch01`–`ch22`, and 4 Back-Matter files).
2. Verifies 100% parity between all **66 chapter exercises** (`Exercises 1.1–22.3`) and their **66 worked solutions** in `Appendix B`, valid Python 3.12 AST across every code listing, balanced LaTeX equations, and zero leaked machine-local URIs (`file:///`, `obsidian://`).
3. Compiles [`BOOK_READING_EDITION.md`](BOOK_READING_EDITION.md) and renders the typeset **7×10-inch PDF** in [`dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf`](dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf), auditing the generated PDF via `pypdf` for page count and clean link annotations.
