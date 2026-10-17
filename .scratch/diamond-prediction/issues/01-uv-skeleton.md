# 01: uv project skeleton + quality tooling

**What to build:** A runnable, lint-clean, test-clean Python project skeleton: uv-managed environment pinned to Python 3.11, all declared dependencies installed, package layout under src/, empty test suite that runs, ruff configured, and git hygiene (.gitignore for data, mlruns, venv, sqlite).

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] uv project with `requires-python = ">=3.11,<3.13"` and uv.lock committed
- [ ] `uv run python -c "import sklearn, pandas, numpy, matplotlib, seaborn, flask, mlflow, dvc"` succeeds
- [ ] Source package importable via `uv run python -c "import diamond_price_prediction"` with the planned components/pipeline/utils layout scaffolded
- [ ] `uv run pytest` passes (a placeholder test establishes the pattern) and `uv run ruff check .` reports no findings
- [ ] .gitignore excludes data/, mlruns/, mlruns.db, .venv/, __pycache__/, .dvc artifacts that should not be committed
- [ ] One conventional commit
