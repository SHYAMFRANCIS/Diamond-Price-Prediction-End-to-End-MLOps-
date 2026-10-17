# AGENTS.md

## State
- Pre-implementation repo: only `build_plan_diamond.md` exists — a milestone plan (M0–M10) for a diamond price prediction MLOps project. No code, no pyproject, no tests, no CI, no commits yet. M0 (uv skeleton + first commit) is the usual start.
- This directory (`/home/francis/intern`) is the project root; the plan's `~/code/diamond-price-prediction` path is stale.
- Every command in the plan is **planned, not verified**: `dvc repro`, `uv run pytest`, `mlflow server`, etc. fail until their milestone lands. Verify against the repo before assuming a step exists.

## Plan: `build_plan_diamond.md`
- Source of truth for decisions, stack, milestones, and the command cheat-sheet (§A).
- As milestones complete, tick their checkboxes there — it doubles as status.
- Once code exists, executable config (pyproject, dvc.yaml, workflows) wins over the plan.

## Hard guardrails (plan §4)
- Write every line yourself. The reference repo `github.com/KalyanM45/Diamond-Price-Prediction` is GPL-3.0: read-only inspiration, never copied code; cite guides in README §References.
- README/resume metrics come only from measured MLflow runs — no invented R² or row counts.
- Stack pinned to uv + Python 3.11 (`requires-python = ">=3.11,<3.13"`); upgrading breaks MLflow/sklearn wheels.
- Port map: Flask 5000, MLflow server 5001.

## Agent skills

### Issue tracker

Local markdown files under `.scratch/<feature-slug>/`; external PRs are not a triage surface. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`) recorded as `Status:` lines. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `CONTEXT.md` + `docs/adr/` at repo root, created lazily. See `docs/agents/domain.md`.

### Workflow

mattpocock/skills flow: `/to-spec` → `/to-tickets` → `/implement` per ticket (`/tdd` + `/code-review`, uv-only Python). Pre-push gate before any push to main: ruff+pytest → `/codebase-audit-pre-push` → `security-audit` (Cloudflare) → `/code-review`.
