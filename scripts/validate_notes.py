#!/usr/bin/env python3
"""Automated quality gate for The Machine Learning, LLM & Agentic AI Field Guide.

Validates across all Markdown documents (both `docs/` and `book/` when present):
1. Presence of required open-source governance files and all expected handbook chapters.
2. Absence of residual Obsidian [[wikilinks]] or leaked local machine URIs (file:///Users/, obsidian://).
3. Resolution of every internal relative Markdown link (and optional #heading-anchor).
4. Proper closure of all fenced code/diagram blocks.
5. Python 3 AST syntax validity for every ```python code block.
6. Balanced $$ display-math AND inline $ delimiters outside fenced code blocks.
7. GitHub-safe Mermaid syntax (no raw HTML tags or unquoted parentheses in square-bracket nodes).
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_ROOT_FILES = [
    "README.md",
    "LICENSE",
    "LICENSE-DOCS",
    "CITATION.cff",
    ".zenodo.json",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "SECURITY.md",
    "CHANGELOG.md",
    "mkdocs.yml",
    "requirements-docs.txt",
    "assets/banner.svg",
]

EXPECTED_DOCS = [
    "docs/index.md",
    "docs/01-foundations/README.md",
    "docs/01-foundations/01-linear-algebra-and-calculus.md",
    "docs/01-foundations/02-probability-information-theory-and-statistics.md",
    "docs/01-foundations/03-data-centric-ml-eda-and-problem-framing.md",
    "docs/02-classical-ml/README.md",
    "docs/02-classical-ml/01-linear-models-optimization-and-regularization.md",
    "docs/02-classical-ml/02-trees-ensembles-and-gradient-boosting.md",
    "docs/02-classical-ml/03-kernels-neighbors-probabilistic-and-unsupervised.md",
    "docs/02-classical-ml/04-evaluation-calibration-fairness-and-time-series.md",
    "docs/03-deep-learning/README.md",
    "docs/03-deep-learning/01-autodiff-backprop-and-optimization-dynamics.md",
    "docs/03-deep-learning/02-normalization-regularization-and-training-stability.md",
    "docs/03-deep-learning/03-cnns-sequence-models-and-latent-generative-models.md",
    "docs/03-deep-learning/04-graph-neural-networks-and-geometric-dl.md",
    "docs/04-transformers-and-llms/README.md",
    "docs/04-transformers-and-llms/01-attention-mechanisms-and-transformer-architectures.md",
    "docs/04-transformers-and-llms/02-tokenization-pretraining-and-scaling-laws.md",
    "docs/04-transformers-and-llms/03-post-training-peft-rlhf-dpo-and-test-time-compute.md",
    "docs/04-transformers-and-llms/04-rag-embeddings-and-hybrid-retrieval.md",
    "docs/04-transformers-and-llms/05-inference-optimization-kv-cache-and-quantization.md",
    "docs/05-agentic-ai-systems/README.md",
    "docs/05-agentic-ai-systems/01-tool-use-react-planning-and-memory-architectures.md",
    "docs/05-agentic-ai-systems/02-multi-agent-orchestration-and-mcp-protocols.md",
    "docs/05-agentic-ai-systems/03-agent-evaluation-harnesses-guardrails-and-security.md",
    "docs/06-genai-production-and-frontiers/README.md",
    "docs/06-genai-production-and-frontiers/01-diffusion-flow-matching-and-video-generation.md",
    "docs/06-genai-production-and-frontiers/02-multimodal-foundation-models-voice-vla-and-world-models.md",
    "docs/06-genai-production-and-frontiers/03-mlops-llmops-drift-monitoring-and-governance.md",
    "docs/07-reference/README.md",
    "docs/07-reference/math-and-complexity-cheatsheet.md",
    "docs/07-reference/system-design-playbooks.md",
    "docs/07-reference/glossary-and-reading-list.md",
]

FENCE_RE = re.compile(r"^(\s*)(`{3,}|~{3,})([^\n]*)$")
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
WIKILINK_RE = re.compile(r"\[\[[^\]]+\]\]")
LOCAL_URI_RE = re.compile(r"(?:obsidian://|file:///Users/)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def slugify_heading(raw: str) -> str:
    """GitHub-Flavored Markdown heading slug generation (preserving double-hyphens around removed punctuation)."""
    text = re.sub(r"`([^`]*)`", r"\1", raw)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = text.strip().lower()
    text = re.sub(r"[^\w -]", "", text)
    text = text.replace(" ", "-")
    return text.strip("-")


def extract_headings(md_path: Path) -> set[str]:
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    fence_marker = ""
    for line in md_path.read_text(encoding="utf-8").splitlines():
        m = FENCE_RE.match(line)
        if m:
            marker = m.group(2)
            if not in_fence:
                in_fence = True
                fence_marker = marker[0] * len(marker)
            elif line.lstrip().startswith(fence_marker) and m.group(3).strip() == "":
                in_fence = False
                fence_marker = ""
            continue
        if in_fence:
            continue
        hm = HEADING_RE.match(line)
        if hm:
            base = slugify_heading(hm.group(2))
            if base in counts:
                counts[base] += 1
                slugs.add(f"{base}-{counts[base]}")
            else:
                counts[base] = 0
                slugs.add(base)
    return slugs


def strip_inline_code(line: str) -> str:
    return re.sub(r"`+[^`]*`+", "", line)


def main() -> int:
    errors: list[str] = []

    for rel in REQUIRED_ROOT_FILES:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty required root file: {rel}")

    zenodo_path = ROOT / ".zenodo.json"
    if zenodo_path.exists():
        try:
            json.loads(zenodo_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"Invalid JSON in .zenodo.json: {exc}")

    for rel in EXPECTED_DOCS:
        p = ROOT / rel
        if not p.exists() or p.stat().st_size == 0:
            errors.append(f"Missing or empty expected documentation file: {rel}")

    md_files = sorted(
        p
        for p in ROOT.rglob("*.md")
        if ".git" not in p.parts and ".venv" not in p.parts and "site" not in p.parts
    )

    heading_cache: dict[Path, set[str]] = {p: extract_headings(p) for p in md_files}

    total_lines = 0
    checked_links = 0
    python_blocks = 0
    mermaid_blocks = 0

    for md_path in md_files:
        rel_md = md_path.relative_to(ROOT)
        lines = md_path.read_text(encoding="utf-8").splitlines()
        total_lines += len(lines)

        in_fence = False
        fence_char = ""
        fence_len = 0
        fence_lang = ""
        fence_start_line = 0
        fence_buf: list[str] = []
        non_fence_lines: list[tuple[int, str]] = []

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
                    fence_start_line = idx
                    fence_buf = []
                    continue
                elif ticks[0] == fence_char and len(ticks) >= fence_len and info == "":
                    block_code = "\n".join(fence_buf)
                    if fence_lang in {"python", "py"}:
                        python_blocks += 1
                        try:
                            ast.parse(block_code)
                        except SyntaxError as exc:
                            errors.append(
                                f"{rel_md}:{fence_start_line}: Python syntax error in fenced block: {exc.msg} (offset line {exc.lineno})"
                            )
                    elif fence_lang == "mermaid":
                        mermaid_blocks += 1
                        first_non_empty = next(
                            (ln.strip() for ln in fence_buf if ln.strip() and not ln.strip().startswith("%%")),
                            "",
                        )
                        valid_starts = (
                            "flowchart ",
                            "graph ",
                            "sequenceDiagram",
                            "stateDiagram",
                            "classDiagram",
                            "erDiagram",
                            "xychart-beta",
                        )
                        if not first_non_empty.startswith(valid_starts):
                            errors.append(
                                f"{rel_md}:{fence_start_line}: Unsupported or empty Mermaid header: {first_non_empty!r}"
                            )
                        for m_off, m_ln in enumerate(fence_buf):
                            if re.search(r"<(br|b|i|sub|sup)\b", m_ln, re.I):
                                errors.append(
                                    f"{rel_md}:{fence_start_line + 1 + m_off}: Raw HTML tag inside Mermaid diagram: {m_ln.strip()}"
                                )
                            for bm in re.finditer(r'\b[A-Za-z0-9_]+\[([^"\]]+)\]', m_ln):
                                lbl = bm.group(1)
                                if "(" in lbl or ")" in lbl:
                                    errors.append(
                                        f"{rel_md}:{fence_start_line + 1 + m_off}: Unquoted parentheses in Mermaid node [{lbl}]"
                                    )
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                    fence_lang = ""
                    fence_buf = []
                    continue

            if in_fence:
                fence_buf.append(line)
            else:
                non_fence_lines.append((idx, line))

        if in_fence:
            errors.append(f"{rel_md}:{fence_start_line}: Unclosed code fence ({fence_lang or 'plain'})")

        display_math_count = 0
        in_display_math = False
        for idx, raw_line in non_fence_lines:
            clean_line = strip_inline_code(raw_line)

            if WIKILINK_RE.search(clean_line):
                errors.append(f"{rel_md}:{idx}: Residual Obsidian [[wikilink]] found: {raw_line.strip()}")

            if LOCAL_URI_RE.search(clean_line):
                errors.append(f"{rel_md}:{idx}: Leaked machine-local URI found: {raw_line.strip()}")

            no_esc = clean_line.replace(r"\$", "")
            dd = no_esc.count("$$")
            display_math_count += dd
            s_inline = no_esc.replace("$$", "")
            if dd % 2 == 1:
                in_display_math = not in_display_math
            if not in_display_math and s_inline.count("$") % 2 != 0:
                errors.append(f"{rel_md}:{idx}: Unbalanced inline '$' math delimiter: {raw_line[:100]}")

            for lm in LINK_RE.finditer(clean_line):
                target = lm.group(2).strip()
                if target.startswith(("http://", "https://", "mailto:", "tel:")):
                    continue
                checked_links += 1
                if "#" in target:
                    path_part, anchor_part = target.split("#", 1)
                else:
                    path_part, anchor_part = target, ""

                resolved = (md_path.parent / path_part).resolve() if path_part else md_path.resolve()
                if not resolved.exists():
                    errors.append(
                        f"{rel_md}:{idx}: Broken relative link target '{target}' (resolved to {resolved})"
                    )
                    continue

                if resolved.is_dir():
                    errors.append(
                        f"{rel_md}:{idx}: Relative link '{target}' points to directory instead of explicit file"
                    )
                    continue

                if anchor_part and resolved in heading_cache:
                    if anchor_part.lower() not in heading_cache[resolved]:
                        errors.append(
                            f"{rel_md}:{idx}: Broken heading anchor '#{anchor_part}' in '{target}'"
                        )

        if display_math_count % 2 != 0:
            errors.append(
                f"{rel_md}: Unbalanced '$$' display math delimiters (found {display_math_count} occurrences)"
            )

    if errors:
        print(f"VALIDATION FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"VALIDATION PASSED: {len(md_files)} Markdown files ({total_lines:,} lines), "
        f"{checked_links} internal links, {python_blocks} Python AST blocks, "
        f"and {mermaid_blocks} Mermaid diagrams verified cleanly."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
