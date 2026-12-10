## Summary of Changes

<!-- Briefly describe what this PR adds, fixes, or clarifies, and why. -->

## Affected Chapters / Files

- `docs/...`

## Verification Checklist

- [ ] Ran `python3 scripts/validate_notes.py` locally with **zero errors** (all relative links, anchors, `$$` math blocks, Mermaid fences, and Python AST syntax verified).
- [ ] All inline math uses `$...$` (no padded spaces) and display equations use standalone `$$` lines with blank lines before and after.
- [ ] All Mermaid node labels containing parentheses, brackets, or operators are double-quoted (`A["Node (Detail)"]`).
- [ ] All fenced ` ```python ` snippets are syntactically valid Python 3.12+ (`ast.parse` clean).
- [ ] No Obsidian `[[wikilinks]]` or proprietary/unattributed textbook excerpts were introduced.
- [ ] I agree that my prose/diagram contributions are licensed under [CC BY 4.0](../LICENSE-DOCS) and code contributions under the [MIT License](../LICENSE).
