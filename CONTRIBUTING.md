# Contributing to The Machine Learning, LLM & Agentic AI Field Guide

Thank you for contributing to **The Machine Learning, LLM & Agentic AI Field Guide**! This handbook aims to be a rigorous, practitioner-grade open-source reference bridging mathematical first principles, modern LLM/agentic architectures, and production systems engineering.

By submitting a contribution, you agree that:
- Your prose, mathematical formulations, tables, and diagrams contributed to `docs/` and `README.md` are licensed under **[CC BY 4.0](LICENSE-DOCS)**.
- Your code snippets, scripts, and configuration changes are licensed under the **[MIT License](LICENSE)**.
- Note: The long-form book manuscript under `book/` carries Author-Retained Copyright ([`book/COPYRIGHT-NOTICE.md`](book/COPYRIGHT-NOTICE.md)) for print/ebook publication; errata reports for `book/` should be filed via GitHub Issues so the author can incorporate fixes with clean single-author title.
- You abide by our **[Code of Conduct](CODE_OF_CONDUCT.md)**.

---

## Ways to Contribute

1. **Mathematical & Technical Errata**: Fixing sign errors, missing normalization constants, matrix dimension mismatches, Big-O bounds, or outdated architectural assertions.
2. **Production Failure Modes**: Adding battle-tested failure symptoms, diagnostic signals, and engineering mitigations (e.g., mixed-precision underflow, GQA KV-cache sizing traps, RAG chunking regressions, indirect prompt-injection vectors).
3. **Reference Implementations**: Improving clarity, numerical stability, or vectorization in Python/NumPy/PyTorch reference snippets.
4. **New Chapters or System Design Playbooks**: Proposing focused additions via the *New Topic / Chapter Proposal* issue template before opening a large pull request.

---

## Editorial & Technical Standards

Every technical chapter in `docs/` follows six core structural principles:

1. **Intuition Before Mechanics**: Open with the geometric, probabilistic, or systems motivation and a crisp `mermaid` diagram before introducing dense notation.
2. **Consistent Mathematical Notation**:
   - Inline math uses single dollar delimiters without inner padding: `$\nabla_\theta \mathcal{L}(\theta)$`.
   - Display equations use standalone `$$` lines surrounded by blank lines so both GitHub MathJax and MkDocs Arithmatex render identically:

     ```markdown
     $$
     \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
     $$
     ```

   - Escape literal currency dollar signs as `\$` in prose (e.g., `\$1M tokens`).
3. **Mermaid Compatibility**:
   - Use standard diagram types (`flowchart LR`, `flowchart TD`, `sequenceDiagram`, `stateDiagram-v2`).
   - Always wrap node labels containing parentheses, brackets, or operators in double quotes: `A["Decode (Memory-Bandwidth Bound)"]`.
4. **Syntactically Valid Code Blocks**:
   - Every fenced ` ```python ` block **must** pass Python 3.12 `ast.parse()` without syntax errors.
   - Use ` ```bash ` for shell commands and ` ```text ` for logs or ASCII diagrams.
5. **Standard Relative Links Only**:
   - Use standard relative Markdown links (e.g., `[Linear Algebra](../01-foundations/01-linear-algebra-and-calculus.md)`). Do **not** use Obsidian `[[wikilinks]]`.
6. **Evidence Over Hype**:
   - Prefer asymptotic complexity, memory/FLOP budgets, and primary research citations over marketing benchmarks.

---

## Local Verification & Preview Workflow

### 1. Run the Automated Quality Gate (Zero External Dependencies)

Before opening a pull request, run the repository validator with Python 3.10+:

```bash
python3 scripts/validate_notes.py
```

This script verifies:
- Zero broken relative file links or `#heading-anchor` fragments across all Markdown files.
- No residual `[[wikilinks]]` or unbalanced `$$` math blocks.
- Valid Python AST syntax for every ` ```python ` fenced code block.
- Valid Mermaid fence closure.

### 2. Preview the Web Documentation Site (Optional)

To preview the rendered MkDocs Material handbook locally at `http://127.0.0.1:8000`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-docs.txt
mkdocs serve
```

To verify a strict production build (matching CI):

```bash
mkdocs build --strict
```

---

## Pull Request Process

1. Fork the repository and create a descriptive topic branch (`fix/rope-rotation-sign`, `docs/add-kv-quantization-table`).
2. Make focused, atomic edits adhering to the editorial guidelines above.
3. Run `python3 scripts/validate_notes.py` and ensure zero errors.
4. Open a Pull Request completing the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
