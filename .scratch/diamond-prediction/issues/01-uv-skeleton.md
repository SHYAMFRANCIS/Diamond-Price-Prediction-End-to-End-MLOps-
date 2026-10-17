# 01: uv project skeleton + quality tooling

**What to build:** A runnable, lint-clean, test-clean Python project skeleton: uv-managed environment pinned to Python 3.11, all declared dependencies installed, package layout under src/, empty test suite that runs, ruff configured, and git hygiene (.gitignore for data, mlruns, venv, sqlite).

**Blocked by:** None (can start immediately)

**Status:** done

- [x] uv project with `requires-python = ">=3.11,<3.13"` and uv.lock committed
- [x] `uv run python -c "import sklearn, pandas, numpy, matplotlib, seaborn, flask, mlflow, dvc"` succeeds
- [x] Source package importable via `uv run python -c "import diamond_price_prediction"` with the planned components/pipeline/utils layout scaffolded
- [x] `uv run pytest` passes (a placeholder test establishes the pattern) and `uv run ruff check .` reports no findings
- [x] .gitignore excludes data/, mlruns/, mlruns.db, .venv/, __pycache__/, .dvc artifacts that should not be committed
- [x] One conventional commit

## Comments

- pytest moved to the dev dependency group (uv convention) so the Docker runtime install can use `uv sync --no-dev`; ruff rules: E4,E7,E9,F,I,B,UP,C4 at line-length 100, target py311.
- CPython 3.11.17 resolved via uv pin; MLflow 3.17.1, DVC 3.67.1, scikit-learn 1.9.1, pandas 3.0.6.
- Verification: imports OK (version 0.1.0), `uv run ruff check .` → All checks passed, `uv run pytest -q` → 1 passed.
