# 11: Pre-push security & quality gate

**What to build:** The full pre-push gate run once against the complete codebase before the first push to GitHub main, with every finding either fixed (with a regression test where applicable) or explicitly dispositioned — no open high-severity findings.

**Blocked by:** 01–10 (all code tickets complete)

**Status:** ready-for-agent

- [ ] Baseline: `uv run ruff check . && uv run pytest` green on the full tree
- [ ] `/codebase-audit-pre-push` run: junk files, dead code, security holes, production-readiness issues addressed
- [ ] Cloudflare `security-audit` skill run in full audit mode (report artifacts to an ignored location); confirmed findings fixed, needs_validation items dispositioned in writing
- [ ] Expected-scope honesty: local-only Flask form means mostly low-severity findings (input validation, debug config, image hygiene) — fix them for real; do not inflate or bury
- [ ] `/code-review` (Standards + Spec) over the full diff vs .scratch/diamond-prediction/PRD.md; spec deviations resolved or documented
- [ ] Findings summary + fixes committed; gate completion note appended to this ticket under ## Comments
