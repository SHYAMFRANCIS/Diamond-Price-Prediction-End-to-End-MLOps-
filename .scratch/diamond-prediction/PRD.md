# Spec: Diamond Price Prediction — End-to-End MLOps

**Status:** ready-for-agent

## Problem Statement

The user needs an interview-ready, publicly visible MLOps project that proves end-to-end ML engineering skills: a reproducible training pipeline, experiment tracking, data versioning, a served prediction interface, containerization, and CI/CD. Every claim it supports (metrics on the resume, features in the README) must be truthful and defensible line-by-line in an interview. The codebase must be original work — the only reference implementation available is GPL-3.0 and cannot be copied.

## Solution

A diamond price prediction application built as a reproducible MLOps system: raw data versioned with DVC, a staged pipeline (ingest → transform → train) reproducible with one command, experiment tracking in a local MLflow instance, a Flask web form that serves predictions from the best registered model, a Docker image wrapping the app, and GitHub Actions CI/CD. All Python tooling runs through uv with a pinned Python 3.11.

## User Stories

1. As the project owner, I want `dvc repro` to regenerate the trained model and metrics from raw data on a fresh clone, so that I can prove the pipeline is reproducible.
2. As the project owner, I want every headline metric in the README and on my resume to trace back to a logged MLflow run, so that no claim is unverifiable.
3. As an interviewer, I want to ask about any file in the repo and get a first-principles explanation from the owner, so that the project demonstrates genuine understanding.
4. As an interviewer, I want to see experiment comparison across multiple models with parameters and metrics logged, so that I can assess experiment-tracking practice.
5. As a user of the app, I want a web form with the nine diamond features (carat, cut, color, clarity, depth, table, x, y, z), so that I can get an instant price prediction.
6. As a user of the app, I want the predicted price displayed in original dollar units, so that the log-transformed target never leaks into the output.
7. As a developer, I want `uv run pytest` to run the full test suite quickly on a small data sample, so that I get fast feedback without touching the full dataset.
8. As a developer, I want `uv run ruff check .` to lint the whole codebase, so that style and common errors are caught mechanically.
9. As a developer, I want each pipeline stage invocable both by DVC and as a Python module, so that stages are individually testable and composable.
10. As a developer, I want the preprocessing pipeline (imputation, encoding, scaling) persisted as a single artifact consumed identically at training and prediction time, so that training/serving skew is impossible by construction.
11. As a developer, I want categorical features encoded with grade-ordered ordinal mapping, so that the model sees the natural ordering of cut, color, and clarity.
12. As a developer, I want the right-skewed price target log-transformed at training time and inverted with `expm1` at prediction time, so that the model trains on a better-behaved distribution.
13. As a developer, I want model selection by 5-fold cross-validated RMSE rather than a single holdout score, so that the winner is robust.
14. As a data practitioner, I want raw data tracked in DVC with a local remote, so that large binaries stay out of git while `dvc pull` restores them.
15. As a maintainer, I want an EDA notebook documenting the analysis decisions (distributions, correlations, outliers, log-target rationale), so that the design choices have a written record.
16. As a DevOps engineer, I want a `python:3.11-slim` Docker image with dependencies installed via uv and model artifacts baked in, so that `docker run -p 5000:5000` serves a working predictor on a machine with nothing but Docker.
17. As a DevOps engineer, I want CI running ruff, pytest, and a docker build on every push and PR, so that regressions never reach main.
18. As a DevOps engineer, I want the Docker image pushed to Docker Hub from CI on merges to main, so that releases are automated.
19. As the project owner, I want a pre-push security and quality gate (dependency/lint baseline, audit skill, full-diff review) run before the first push to main, so that the public release starts clean.
20. As a project visitor, I want a README with an architecture diagram, dataset description, measured metrics table, and exact run instructions (uv, dvc, docker), so that I can understand and reproduce the project quickly.
21. As a future agent working in this repo, I want an AGENTS.md reflecting the real state of the codebase and its workflow conventions, so that I ramp up without repeating mistakes.
22. As the project owner, I want the plan document's milestone checkboxes ticked as work completes, so that status is never guesswork.
23. As a developer, I want train/test split with a fixed random state, so that results are deterministic across runs.
24. As a developer, I want the training stage to report both cross-validated and holdout metrics (R², RMSE), so that the README table can cite exact numbers.
25. As a user, I want the prediction form to validate required fields client-side, so that empty submissions never hit the model.

## Implementation Decisions

- Clean-room build: the GPL-3.0 reference repository is read-only inspiration; no code copied from it or from tutorials, sources cited in the README references section.
- Dataset: ggplot2 `diamonds` via the seaborn-data mirror (53,940 rows, 9 features — carat, cut, color, clarity, depth, table, x, y, z + price target). UCI dropped: its site serves no raw file endpoint (JS SPA, candidate URLs 404). Resume and README say "9 features"; the Kaggle S3e8 option was explicitly dropped for lack of account/token.
- Toolchain: uv only for Python operations (no bare python/pip/pytest); pinned Python 3.11 via `requires-python = ">=3.11,<3.13"`; no mypy — ruff plus pytest are the entire quality stack (user decision).
- Stack: scikit-learn, pandas, numpy, matplotlib, seaborn, flask, mlflow, dvc, pytest, ruff — all uv-managed.
- Preprocessing: grade-ordered ordinal encoding for cut/color/clarity (justified in code comments), median imputation, StandardScaler, log1p price target reverted with expm1 at prediction.
- Models compared: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor; selection by 5-fold CV RMSE; holdout R²/RMSE reported for the winner.
- Experiment tracking: local MLflow, SQLite backend, artifacts under ./mlruns, server on port 5001 (Flask owns 5000); zero external accounts.
- Data versioning: DVC with staged dvc.yaml, local remote at ~/.dvc-remote; dvc.lock committed.
- Serving: Flask app with an HTML form template; prediction loads persisted preprocessor + best model.
- Deployment: Docker image, python:3.11-slim base, uv-managed install, artifacts baked in, port 5000; target name shyamfrancis/diamond-app.
- CI/CD: GitHub Actions — ruff + pytest + docker build on PR/push; image push to Docker Hub on main.
- Testing seams (approved): transform (DataFrame → matrix), train (data → model + metrics), predict (feature dict → price). Three seams, no more.
- Issue tracking: local markdown under .scratch/; tickets are tracer bullets with declared blocking edges, worked one per fresh context.
- Pre-push gate before any push to main: ruff+pytest baseline → codebase-audit-pre-push → Cloudflare security-audit skill → full-diff code-review; no high-severity findings merged.
- Commits: conventional messages, one per completed ticket.

## Testing Decisions

- Tests assert external behavior at the three seams only — never internal implementation details.
- Transformation tests: ordinal grade ordering produces expected integer mappings, matrix shapes match expectations after fit/transform, preprocessor round-trips via joblib.
- Training tests: smoke train on a ~200-row sample completes and returns a metrics dict with the expected keys; no full-dataset training in tests.
- Prediction tests: predict seam returns a positive price for a realistic raw feature dict; log-inverse is applied (asserting the returned value is in dollar units, not log units).
- Fixtures: small CSV slices derived from the real dataset; no network access in tests.
- Prior art: none (greenfield) — the first test file establishes the pattern all later tickets follow; /tdd drives red-green slices at the seams above.

## Out of Scope

- Editing the resume files (.tex/.md) — they live outside this repo; the build hands the user the measured numbers instead.
- Docker Hub push and GitHub secrets configuration — human-only steps; a /wizard script can be offered later.
- Cloud deployment, authentication, persistence of user data — the app is a local demo form.
- Kaggle S3e8 dataset — replaced by UCI per user decision; any "10 features" claim is invalid.
- mypy / static type checking beyond ruff's rules — explicitly declined by the user.

## Further Notes

- build_plan_diamond.md at the repo root remains the reference for milestone intent; executable config wins where they conflict, and its checkboxes track status.
- Honesty guardrails are project invariants: metrics only from measured MLflow runs; skipped components are removed from claims, never faked.
- The security audit is expected to return mostly low-severity findings for a local-only Flask form; findings are fixed honestly, never padded.
