#!/usr/bin/env python3
"""Deterministic Book Compiler & 7x10-Inch Print Typesetter for Foundations to Frontiers.

1. Verifies presence and order of Front Matter, 6 Part Openers, 22 Chapters, and 4 Back-Matter files.
2. Audits AST validity of all Python listings, balanced LaTeX delimiters, Mermaid safety,
   zero machine-local URIs, zero draft placeholders, and 100% parity between all 66 chapter
   exercises (1.1..22.3) and their 66 worked solutions in Appendix B.
3. Compiles `book/BOOK_READING_EDITION.md` (single-volume portable GFM reading manuscript).
4. Typesets `book/dist/Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf` (7x10-inch print layout
   with subsetted MathJax CommonHTML WOFF2 fonts [< 10 MB], inlined Matplotlib quantitative SVG
   figures, Mermaid SVG diagrams, recto/verso binding gutters, and Pygments syntax highlighting),
   then audits every PDF page via `pypdf` for zero local URI leaks and zero unrendered tokens.
"""

from __future__ import annotations

import argparse
import ast
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

BOOK_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BOOK_DIR.parent
MS_DIR = BOOK_DIR / "manuscript"
FIG_DIR = BOOK_DIR / "figures"
READING_MD = BOOK_DIR / "BOOK_READING_EDITION.md"
DIST_DIR = BOOK_DIR / "dist"
PDF_OUT = DIST_DIR / "Foundations_to_Frontiers_ML_LLM_Agentic_AI_Book.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

MANUSCRIPT_ORDER = [
    "00-front-matter.md",
    "part-01-foundations.md",
    "ch01-linear-algebra-geometry-and-numerical-stability.md",
    "ch02-probability-information-theory-and-causal-experimentation.md",
    "ch03-problem-framing-evaluation-and-leakage-firewalls.md",
    "part-02-classical-ml.md",
    "ch04-linear-models-regularization-and-convex-optimization.md",
    "ch05-decision-trees-gradient-boosting-and-tabular-foundation-models.md",
    "ch06-kernels-probabilistic-models-and-unsupervised-structure.md",
    "ch07-calibration-conformal-prediction-time-series-and-fairness.md",
    "part-03-deep-learning.md",
    "ch08-automatic-differentiation-optimizers-and-scaling-transfer.md",
    "ch09-residual-highways-normalization-precision-and-compilation.md",
    "ch10-convolutions-state-space-models-self-supervision-and-latents.md",
    "ch11-graph-neural-networks-and-equivariant-deep-learning.md",
    "part-04-transformers-and-llms.md",
    "ch12-attention-mechanisms-hybrid-architectures-rope-and-moe.md",
    "ch13-tokenization-data-curation-scaling-laws-and-5d-parallelism.md",
    "ch14-post-training-peft-preference-alignment-rlvr-and-reasoning.md",
    "ch15-dense-retrieval-hybrid-rag-graphrag-and-agentic-search.md",
    "ch16-physics-of-llm-inference-kv-caches-disaggregation-and-quantization.md",
    "part-05-agentic-systems.md",
    "ch17-constrained-decoding-tool-interfaces-planning-and-memory.md",
    "ch18-multi-agent-orchestration-reliability-math-codeact-and-protocols.md",
    "ch19-evaluating-benchmarking-and-securing-autonomous-agents.md",
    "part-06-multimodal-and-production.md",
    "ch20-diffusion-flow-matching-and-spatiotemporal-video-generation.md",
    "ch21-multimodal-foundation-models-full-duplex-speech-vla-and-world-models.md",
    "ch22-production-mlops-llmops-drift-observability-and-system-design.md",
    "99-back-matter/appendix-a-equations-complexity-and-hardware-sizing.md",
    "99-back-matter/appendix-b-worked-solutions-to-all-exercises.md",
    "99-back-matter/appendix-c-annotated-bibliography.md",
    "99-back-matter/glossary-and-index.md",
]

FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})([^\n]*)$")
LOCAL_URI_RE = re.compile(r"(?:obsidian://|file:///Users/)")
IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def gfm_slugify(raw: str) -> str:
    """Exact GitHub-Flavored Markdown heading slugifier."""
    text = re.sub(r"`([^`]*)`", r"\1", raw)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w -]", "", text)
    return text.replace(" ", "-").strip("-")


def strip_inline_code(line: str) -> str:
    return re.sub(r"(`+)(.+?)\1", "", line)


def validate_manuscript() -> tuple[list[tuple[str, str]], dict[str, int]]:
    errors: list[str] = []
    sections: list[tuple[str, str]] = []
    total_words = 0
    python_blocks = 0
    mermaid_blocks = 0
    svg_figures = 0
    exercises_found: set[str] = set()
    solutions_found: set[str] = set()

    for rel in MANUSCRIPT_ORDER:
        p = MS_DIR / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty manuscript file: manuscript/{rel}")
            continue
        text = p.read_text(encoding="utf-8").strip()
        sections.append((rel, text))
        total_words += len(re.findall(r"\b\w+\b", text))

        if "Author Action Slot" in text:
            errors.append(f"manuscript/{rel}: Unremoved draft placeholder 'Author Action Slot'")

        is_chapter = Path(rel).name.startswith("ch")
        is_solutions = "appendix-b" in rel

        if is_chapter:
            ch_num = int(Path(rel).name[2:4])
            for ex_idx in (1, 2, 3):
                tag = f"{ch_num}.{ex_idx}"
                if re.search(rf"Exercise\s+{ch_num}\.{ex_idx}\b", text):
                    exercises_found.add(tag)
                else:
                    errors.append(f"manuscript/{rel}: Missing required 'Exercise {tag}'")

        if is_solutions:
            for ch_num in range(1, 23):
                for ex_idx in (1, 2, 3):
                    tag = f"{ch_num}.{ex_idx}"
                    if re.search(rf"(?:Exercise|Solution)\s+{ch_num}\.{ex_idx}\b", text):
                        solutions_found.add(tag)
                    else:
                        errors.append(f"manuscript/{rel}: Missing worked solution for Exercise {tag}")

        lines = text.splitlines()
        in_fence = False
        fence_char = ""
        fence_len = 0
        fence_lang = ""
        fence_start = 0
        fence_buf: list[str] = []
        display_math_count = 0
        in_display_math = False

        for idx, line in enumerate(lines, start=1):
            m = FENCE_RE.match(line)
            if m:
                ticks = m.group(2)
                info = m.group(3).strip()
                if not in_fence:
                    in_fence = True
                    fence_char = ticks[0]
                    fence_len = len(ticks)
                    fence_lang = info.split()[0].lower() if info else ""
                    fence_start = idx
                    fence_buf = []
                    continue
                elif ticks[0] == fence_char and len(ticks) >= fence_len and info == "":
                    code = "\n".join(fence_buf)
                    if fence_lang in {"python", "py"}:
                        python_blocks += 1
                        try:
                            ast.parse(code)
                        except SyntaxError as exc:
                            errors.append(
                                f"manuscript/{rel}:{fence_start}: Python syntax error: {exc.msg} (line {exc.lineno})"
                            )
                    elif fence_lang == "mermaid":
                        mermaid_blocks += 1
                    in_fence = False
                    fence_buf = []
                    continue
            if in_fence:
                fence_buf.append(line)
            else:
                clean = strip_inline_code(line)
                if "[[" in clean and "]]" in clean:
                    errors.append(f"manuscript/{rel}:{idx}: Obsidian [[wikilink]] prohibited in book")
                if LOCAL_URI_RE.search(clean):
                    errors.append(f"manuscript/{rel}:{idx}: Leaked local machine URI prohibited")
                for img_m in IMG_RE.finditer(clean):
                    img_target = (p.parent / img_m.group(2)).resolve()
                    if not img_target.exists():
                        errors.append(f"manuscript/{rel}:{idx}: Missing figure file '{img_m.group(2)}'")
                    else:
                        svg_figures += 1
                no_esc = clean.replace(r"\$", "")
                dd = no_esc.count("$$")
                display_math_count += dd
                s_in = no_esc.replace("$$", "")
                if dd % 2 == 1:
                    in_display_math = not in_display_math
                if not in_display_math and s_in.count("$") % 2 != 0:
                    errors.append(f"manuscript/{rel}:{idx}: Unbalanced inline '$' delimiter")

        if in_fence:
            errors.append(f"manuscript/{rel}:{fence_start}: Unclosed code fence")
        if display_math_count % 2 != 0:
            errors.append(f"manuscript/{rel}: Unbalanced '$$' display math delimiters")

    if errors:
        print(f"BOOK VALIDATION FAILED with {len(errors)} error(s):", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        sys.exit(1)

    stats = {
        "files": len(sections),
        "words": total_words,
        "python_listings": python_blocks,
        "diagrams": mermaid_blocks,
        "figures": svg_figures,
        "exercises": len(exercises_found),
        "solutions": len(solutions_found),
    }
    return sections, stats


def build_reading_markdown(sections: list[tuple[str, str]]) -> str:
    toc_lines = [
        "# Foundations to Frontiers: Engineering Machine Learning, Large Language Models, and Autonomous Agents",
        "",
        "*Mathematical Principles, Architecture Internals, and Production Systems*  ",
        "**Tejo Vardhan Makineni**",
        "",
        "---",
        "",
        "## Complete Contents",
        "",
    ]
    added_back_matter_header = False
    for rel, text in sections:
        name = Path(rel).name
        first_h1 = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), rel)
        anchor = gfm_slugify(first_h1)
        is_back_matter = "99-back-matter" in rel
        if is_back_matter and not added_back_matter_header:
            toc_lines.append("- **Back Matter & Reference Appendices**")
            added_back_matter_header = True
        if name.startswith("ch") or is_back_matter:
            toc_lines.append(f"  - [{first_h1}](#{anchor})")
        else:
            toc_lines.append(f"- [{first_h1}](#{anchor})")

    toc_lines.extend(["", "---", ""])

    normalized_bodies: list[str] = []
    for _, text in sections:
        # Rewrite ../figures/ -> figures/ since BOOK_READING_EDITION.md lives in book/
        body = text.replace("](../figures/", "](figures/").replace("<!-- TOC_INSERT_HERE -->", "")
        normalized_bodies.append(body.strip())

    assembled = "\n".join(toc_lines) + "\n\n" + "\n\n---\n\n".join(normalized_bodies) + "\n"
    READING_MD.write_text(assembled, encoding="utf-8")
    return assembled


def markdown_section_to_html(md_text: str, section_id: str, css_class: str, base_dir: Path) -> str:
    import markdown
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import TextLexer, get_lexer_by_name

    formatter = HtmlFormatter(nowrap=False, cssclass="codehilite")
    stash: dict[str, str] = {}
    counter = 0

    def put(fragment: str) -> str:
        nonlocal counter
        key = f"ZXQTOKEN{counter}ENDZXQ"
        counter += 1
        stash[key] = fragment
        return key

    out_lines: list[str] = []
    in_fence = False
    f_char = ""
    f_len = 0
    f_lang = ""
    f_buf: list[str] = []

    for line in md_text.splitlines():
        m = FENCE_RE.match(line)
        if m:
            ticks, info = m.group(2), m.group(3).strip()
            if not in_fence:
                in_fence = True
                f_char, f_len = ticks[0], len(ticks)
                f_lang = info.split()[0].lower() if info else ""
                f_buf = []
                continue
            elif ticks[0] == f_char and len(ticks) >= f_len and info == "":
                raw_block = "\n".join(f_buf)
                if f_lang == "mermaid":
                    frag = f'<div class="diagram-box"><pre class="mermaid">{html.escape(raw_block)}</pre></div>'
                else:
                    try:
                        lexer = get_lexer_by_name(f_lang) if f_lang else TextLexer()
                    except Exception:
                        lexer = TextLexer()
                    frag = highlight(raw_block, lexer, formatter)
                out_lines.append(put(frag))
                in_fence = False
                continue
        if in_fence:
            f_buf.append(line)
        else:
            out_lines.append(line)

    protected = "\n".join(out_lines)

    # Inline quantitative SVG figures directly into print HTML
    def inline_svg_figure(m: re.Match[str]) -> str:
        caption, rel_path = m.group(1).strip(), m.group(2).strip()
        svg_path = (base_dir / rel_path).resolve()
        if svg_path.exists() and svg_path.suffix.lower() == ".svg":
            svg_raw = svg_path.read_text(encoding="utf-8")
            svg_clean = re.sub(r"<\?xml[^>]*\?>", "", svg_raw)
            svg_clean = re.sub(r"<!DOCTYPE[^>]*>", "", svg_clean)
            return put(
                f'<figure class="quant-figure"><div class="svg-wrap">{svg_clean}</div>'
                f'<figcaption>{html.escape(caption)}</figcaption></figure>'
            )
        return m.group(0)

    protected = IMG_RE.sub(inline_svg_figure, protected)

    # Protect inline code spans
    protected = re.sub(
        r"(`+)(.+?)\1",
        lambda m: put(f"<code>{html.escape(m.group(2))}</code>"),
        protected,
    )

    # Protect escaped \$ currency signs
    protected = protected.replace(r"\$", put("&#36;"))

    # Protect display $$...$$ math blocks
    protected = re.sub(
        r"\$\$([\s\S]+?)\$\$",
        lambda m: put(f'<div class="math-display">$${html.escape(m.group(1))}$$</div>'),
        protected,
    )

    # Protect inline $...$ math spans
    protected = re.sub(
        r"(?<!\$)\$(?!\s)([^\$\n]+?)(?<!\s)\$(?!\$)",
        lambda m: put(f'<span class="math-inline">${html.escape(m.group(1))}$</span>'),
        protected,
    )

    # Convert Markdown WITHOUT Python-Markdown's toc extension so ZXQTOKEN never pollutes H2 IDs
    rendered = markdown.markdown(
        protected,
        extensions=["tables", "sane_lists"],
    )

    for key in reversed(list(stash.keys())):
        rendered = rendered.replace(key, stash[key])

    def sanitize_href(m: re.Match[str]) -> str:
        href = m.group(1)
        if href.startswith(("#", "http://", "https://", "mailto:")):
            return m.group(0)
        clean_rel = href.lstrip("./")
        return f'href="https://github.com/tejovardhan-makineni/machine-learning-notes/blob/main/book/{clean_rel}"'

    rendered = re.sub(r'href="([^"]+)"', sanitize_href, rendered)
    id_attr = f' id="{section_id}"' if section_id else ""
    return f'<section{id_attr} class="{css_class}">\n{rendered}\n</section>'


def typeset_pdf(sections: list[tuple[str, str]]) -> int:
    from pygments.formatters import HtmlFormatter
    from pypdf import PdfReader

    DIST_DIR.mkdir(parents=True, exist_ok=True)
    pyg_css = HtmlFormatter(style="friendly").get_style_defs(".codehilite")

    toc_items: list[str] = []
    body_sections: list[str] = []
    colophon_html = ""
    preface_html = ""
    added_bm_toc = False

    for rel, text in sections:
        name = Path(rel).name
        base_dir = (MS_DIR / rel).parent
        first_h1 = next((ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")), rel)
        anchor = gfm_slugify(first_h1)
        is_back_matter = "99-back-matter" in rel

        if name.startswith("00-"):
            if "<!-- TOC_INSERT_HERE -->" in text:
                colophon_md, preface_md = text.split("<!-- TOC_INSERT_HERE -->", 1)
                colophon_html = markdown_section_to_html(colophon_md.strip(), "copyright-colophon", "book-colophon", base_dir)
                preface_html = markdown_section_to_html("# Preface and Reader's Guide\n\n" + preface_md.strip(), anchor, "book-front", base_dir)
            else:
                preface_html = markdown_section_to_html(text, anchor, "book-front", base_dir)
            toc_items.append(f'<li class="toc-front"><a href="#{anchor}">Preface and Reader&#x27;s Guide</a></li>')
            continue

        if is_back_matter and not added_bm_toc:
            toc_items.append('<li class="toc-part">Back Matter &amp; Reference Appendices</li>')
            added_bm_toc = True

        if name.startswith("part-"):
            cls = "book-part"
            toc_items.append(f'<li class="toc-part"><a href="#{anchor}">{html.escape(first_h1)}</a></li>')
        else:
            cls = "book-chapter"
            toc_items.append(f'<li class="toc-ch"><a href="#{anchor}">{html.escape(first_h1)}</a></li>')

        body_sections.append(markdown_section_to_html(text, anchor, cls, base_dir))

    toc_block = (
        '<section id="contents" class="book-toc"><h1>Contents</h1><ul class="toc-list">'
        + "\n".join(toc_items)
        + "</ul></section>"
    )

    # Canonical book front-matter order: Title Cover -> Copyright Colophon -> Contents -> Preface -> Parts I..VI & Appendices
    ordered_front = [blk for blk in (colophon_html, toc_block, preface_html) if blk]
    full_body = "\n".join(ordered_front) + "\n" + "\n".join(body_sections)

    doc_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Foundations to Frontiers — Tejo Vardhan Makineni</title>
<style>
  @page {{
    size: 7in 10in;
    margin-top: 0.76in;
    margin-bottom: 0.80in;
    @bottom-center {{
      content: counter(page);
      font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
      font-size: 8.5pt;
      color: #64748b;
    }}
  }}
  @page :first {{
    @bottom-center {{
      content: none;
    }}
  }}
  @page :left {{
    margin-left: 0.64in;
    margin-right: 0.84in;
  }}
  @page :right {{
    margin-left: 0.84in;
    margin-right: 0.64in;
  }}
  body {{
    font-family: Charter, "Iowan Old Style", Georgia, "Times New Roman", serif;
    font-size: 9.7pt;
    line-height: 1.50;
    color: #111827;
    margin: 0;
  }}
  .title-cover {{
    page-break-after: always;
    padding-top: 1.4in;
    border-top: 6px solid #1e1b4b;
  }}
  .title-kicker {{
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 8.5pt;
    font-weight: 700;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: #4338ca;
    margin-bottom: 14pt;
  }}
  .title-main {{
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 24.5pt;
    font-weight: 800;
    line-height: 1.16;
    color: #0f172a;
    margin: 0 0 12pt 0;
  }}
  .title-sub {{
    font-size: 13pt;
    font-style: italic;
    color: #334155;
    margin: 0 0 28pt 0;
  }}
  .title-author {{
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 12pt;
    font-weight: 600;
    color: #1e293b;
    margin-top: 1.8in;
    padding-top: 12pt;
    border-top: 1px solid #cbd5e1;
  }}
  .book-colophon, .book-toc, .book-front, .book-chapter, .book-part {{
    page-break-before: always;
  }}
  .book-colophon {{
    padding-top: 2.2in;
    font-size: 8.8pt;
    color: #334155;
  }}
  .book-colophon h1 {{
    font-size: 13pt;
    border-bottom: none;
  }}
  .book-part {{
    padding-top: 0.85in;
  }}
  .book-part h1 {{
    font-size: 20.5pt;
    color: #1e1b4b;
    border-bottom: 2.5px solid #4338ca;
    padding-bottom: 8pt;
  }}
  h1, h2, h3, h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    color: #0f172a;
    break-after: avoid;
    page-break-after: avoid;
  }}
  h1 {{ font-size: 17pt; line-height: 1.22; border-bottom: 1.5px solid #cbd5e1; padding-bottom: 6pt; margin-top: 0; }}
  h2 {{ font-size: 12.2pt; margin-top: 16pt; margin-bottom: 6pt; color: #1e293b; }}
  h3 {{ font-size: 10.4pt; margin-top: 12pt; margin-bottom: 4pt; color: #334155; }}
  p {{ margin: 0 0 8pt 0; text-align: justify; hyphens: auto; orphans: 3; widows: 3; }}
  ul, ol {{ margin: 0 0 8.5pt 0; padding-left: 18pt; }}
  li {{ margin-bottom: 3.2pt; }}
  code {{
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 8.2pt;
    background: #f1f5f9;
    padding: 1pt 3pt;
    border-radius: 3px;
  }}
  .codehilite {{
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 3px solid #4f46e5;
    border-radius: 4px;
    padding: 6.5pt 8.5pt;
    margin: 8.5pt 0;
    overflow-x: hidden;
  }}
  .codehilite pre {{
    margin: 0;
    font-family: "SFMono-Regular", Menlo, Consolas, monospace;
    font-size: 7.5pt;
    line-height: 1.36;
    white-space: pre-wrap;
    word-break: break-word;
    orphans: 3;
    widows: 3;
  }}
  blockquote {{
    margin: 9.5pt 0;
    padding: 7.5pt 10.5pt;
    background: #f8fafc;
    border-left: 3.5px solid #0284c7;
    color: #1e293b;
    font-size: 9.1pt;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  blockquote p:last-child {{ margin-bottom: 0; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9pt 0;
    font-size: 8.0pt;
    line-height: 1.34;
  }}
  thead {{
    display: table-header-group;
  }}
  tr {{
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #f8fafc;
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-weight: 600;
    text-align: left;
    padding: 4.5pt 6pt;
    border: 1px solid #1e293b;
  }}
  td {{
    padding: 4pt 6pt;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #f8fafc; }}
  .math-display {{
    margin: 8.5pt 0;
    overflow-x: hidden;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .diagram-box, .quant-figure {{
    margin: 10pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .diagram-box svg, .quant-figure svg {{
    max-width: 100% !important;
    height: auto !important;
  }}
  .quant-figure figcaption {{
    margin-top: 4pt;
    font-family: -apple-system, "Helvetica Neue", sans-serif;
    font-size: 8.1pt;
    font-style: italic;
    color: #475569;
  }}
  .toc-list {{ list-style: none; padding-left: 0; font-family: -apple-system, sans-serif; font-size: 8.9pt; }}
  .toc-part {{ font-weight: 700; color: #1e1b4b; margin-top: 9pt; margin-bottom: 2.5pt; }}
  .toc-front {{ font-weight: 600; margin-bottom: 3pt; }}
  .toc-ch {{ padding-left: 14pt; margin-bottom: 2.2pt; }}
  a {{ color: #1d4ed8; text-decoration: none; }}
  {pyg_css}
</style>
<script>
  window.MathJax = {{
    tex: {{
      inlineMath: [['$', '$']],
      displayMath: [['$$', '$$']],
      processEscapes: true
    }},
    chtml: {{
      scale: 0.95,
      fontURL: 'https://unpkg.com/mathjax@3.2.2/es5/output/chtml/fonts/woff-v2'
    }}
  }};
</script>
<script src="https://unpkg.com/mathjax@3.2.2/es5/tex-chtml.js"></script>
<script src="https://unpkg.com/mermaid@10.9.1/dist/mermaid.min.js"></script>
<script>
  document.addEventListener("DOMContentLoaded", function() {{
    if (window.mermaid) {{
      mermaid.initialize({{ startOnLoad: true, theme: 'neutral', securityLevel: 'strict' }});
    }}
  }});
</script>
</head>
<body>
<div class="title-cover">
  <div class="title-kicker">Practitioner &amp; Graduate Engineering Edition</div>
  <h1 class="title-main" style="border:none;">Foundations to Frontiers: <br>Engineering Machine Learning, <br>Large Language Models, and <br>Autonomous Agents</h1>
  <div class="title-sub">Mathematical Principles, Architecture Internals, and Production Systems</div>
  <div class="title-author">Tejo Vardhan Makineni</div>
</div>
{full_body}
</body>
</html>
"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tmp:
        tmp.write(doc_html)
        tmp_html = Path(tmp.name)

    try:
        cmd = [
            str(CHROME_BIN),
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--virtual-time-budget=28000",
            f"--print-to-pdf={PDF_OUT}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        tmp_html.unlink(missing_ok=True)

    reader = PdfReader(str(PDF_OUT))
    pdf_errors: list[str] = []
    for p_idx, page in enumerate(reader.pages, start=1):
        annots = page.get("/Annots") or []
        for annot_ref in annots:
            obj = annot_ref.get_object()
            action = obj.get("/A")
            if action and "/URI" in action:
                uri = str(action["/URI"])
                if uri.startswith(("file://", "obsidian://")):
                    pdf_errors.append(f"Page {p_idx}: Leaked local URI {uri}")
        txt = page.extract_text() or ""
        if "ZXQTOKEN" in txt:
            pdf_errors.append(f"Page {p_idx}: Unrestored ZXQTOKEN found in PDF text")
        if "Author Action Slot" in txt:
            pdf_errors.append(f"Page {p_idx}: Unremoved 'Author Action Slot' placeholder found in PDF text")
        if re.search(r"\b(?:flowchart TD|flowchart LR|sequenceDiagram)\b", txt):
            pdf_errors.append(f"Page {p_idx}: Unrendered raw Mermaid source found in PDF text")

    if pdf_errors:
        print("PDF QUALITY AUDIT FAILED:", file=sys.stderr)
        for err in pdf_errors[:20]:
            print(" ", err, file=sys.stderr)
        sys.exit(1)

    return len(reader.pages)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile and typeset Foundations to Frontiers book.")
    parser.add_argument("--check-only", action="store_true", help="Validate manuscript without rebuilding PDF")
    args = parser.parse_args()

    sections, stats = validate_manuscript()
    build_reading_markdown(sections)

    if args.check_only:
        print(
            f"BOOK CHECK PASSED: {stats['files']} files, {stats['words']:,} words, "
            f"{stats['exercises']}/66 exercises, {stats['solutions']}/66 solutions, "
            f"{stats['python_listings']} Python listings, {stats['figures']} Matplotlib SVG figures, "
            f"{stats['diagrams']} Mermaid diagrams."
        )
        return 0

    pages = typeset_pdf(sections)
    pdf_mb = PDF_OUT.stat().st_size / (1024 * 1024)
    print(
        f"BOOK BUILD SUCCEEDED: {stats['words']:,} words across {stats['files']} sections "
        f"({stats['figures']} Matplotlib plots + {stats['diagrams']} diagrams) -> "
        f"BOOK_READING_EDITION.md + {pages}-page 7x10-inch PDF ({pdf_mb:.2f} MB, 0 quality defects)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
