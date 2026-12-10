# Security & Responsible AI Policy

## Scope of This Repository

**The Machine Learning, LLM & Agentic AI Field Guide** is primarily an open-source technical reference containing mathematical derivations, architecture patterns, and self-contained Python/PyTorch educational snippets, along with build/validation tooling (`scripts/validate_notes.py` and GitHub Actions workflows).

Security considerations for this repository fall into three categories:
1. **CI/CD & Build Tooling Vulnerabilities**: Flaws in `.github/workflows/` or `scripts/` that could allow command injection or untrusted code execution during PR validation.
2. **Insecure Reference Code Patterns**: Reference implementations (e.g., agent tool dispatchers, serialization/checkpoint loaders such as unsafe `pickle` usage, or SQL/shell execution helpers) that could introduce vulnerabilities if copied into production systems without warnings.
3. **Dual-Use / Defensive AI Security Content**: Sections covering red-teaming, prompt injection, and agent sandboxing are written strictly from a **defensive threat-modeling and mitigation** standpoint. Contributions introducing actionable exploit payloads targeting live systems will not be accepted.

## Reporting a Security Issue

- **Do not** open a public GitHub issue for active CI/workflow vulnerabilities.
- Use GitHub's **[Private Vulnerability Reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)** tab on this repository (`Security` -> `Report a vulnerability`), or contact [@tejovardhan-makineni](https://github.com/tejovardhan-makineni).
- For non-sensitive improvements to defensive guidance in the notes (e.g., strengthening an agent sandboxing recommendation or replacing `torch.load(..., weights_only=False)` with `weights_only=True`), regular Pull Requests are welcome.

## Response Targets

- **Initial acknowledgment**: Within 72 hours.
- **Triage & remediation**: Within 7 days for verified workflow or insecure-snippet issues.
