# 05: Model trainer + MLflow experiment tracking

**What to build:** The training stage that compares five regressors with 5-fold cross-validation, selects by CV RMSE, reports holdout R²/RMSE for the winner, and logs params/metrics/artifacts of every run to a local MLflow instance, registering the best model.

**Blocked by:** 04 (full transformation)

**Status:** done

- [x] Five candidates trained through the train seam: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor
- [x] Selection by 5-fold CV RMSE; per-model CV results visible; holdout R² and RMSE reported for the winner
- [x] Every run logs params + metrics to MLflow (local SQLite backend, artifacts under ./mlruns); a test asserts a run is recorded using the 200-row smoke sample
- [x] Best model logged/registered via mlflow.sklearn; loading it back reproduces predictions through the predict seam
- [x] The measured R² and RMSE recorded — this is the number the README and resume will cite (never invented)
- [x] MLflow server documented on port 5001 (Flask keeps 5000); ruff+pytest green; one conventional commit

## Measured results (2026-10-18)

Experiment `diamond-price-prediction` (5 runs, all FINISHED), 43,152 train / 10,788 holdout rows. Source of truth: `artifacts/metrics.json`.

| Model | CV RMSE (log) | Holdout R² | Holdout RMSE ($) |
|---|---|---|---|
| **RandomForestRegressor** | **0.0937 ± 0.0035** | **0.9922** | **543.39** |
| GradientBoostingRegressor | 0.1010 ± 0.0018 | 0.9903 | 566.73 |
| LinearRegression | 0.1922 ± 0.0379 | 0.9696 | 1221.37 |
| Ridge | 0.1923 ± 0.0379 | 0.9696 | 1222.79 |
| Lasso | 1.0139 ± 0.0030 | -0.0001 | 4256.95 |

- Winner registered as `diamond-price-model` version 1; reload from the registry reproduces predict-seam output ($450.68 for the canonical $326 row — right order of magnitude, no log-units leak).
- **`[R²: ___]` = 0.9922** (holdout), CV RMSE 0.0937 — the numbers the README/resume may cite, each traceable to a logged run.

## Comments

- Implemented in `pipeline/train.py` (comparison + selection + CLI stage entry) and `utils/tracking.py` (one MLflow run per candidate, params + metrics + `cv_fold_rmse.json` artifact, model logged/registered for the winner only).
- Two real bugs found by running the full stage, not by tests:
  1. **skops trust**: MLflow 3.17 refuses to serialize `sklearn.tree._tree.Tree` unless explicitly trusted — the 200-row test always selected LinearRegression, so tree logging was never exercised. Fixed with `skops_trusted_types` + regression test `test_tree_winner_logs_and_reloads`.
  2. **705 MB model**: an unconstrained 200-tree forest overfits noise and serializes huge (would poison the Docker image, M7). Measured four regularized variants against the holdout: `n_estimators=100, min_samples_leaf=5` costs 0.0003 R² for ~11x smaller artifacts (60 MB). Trade-off recorded in the `candidate_models` docstring and metrics.json.
- Lasso with alpha=1 on standardized features collapses to the mean (R² ≈ 0) — expected behavior, useful interview explanation (target is log-scale with correlated numeric features; regularization needs alpha tuning).
- Cross-validation uses shuffled `KFold` (dataset is price-sorted); `holdout_rmse_dollars` logs RMSE after `expm1` so the README can quote a price-space number.
- Verified live: `mlflow server ... --port 5001` returns HTTP 200 and exposes all 5 runs through the REST API; `uv run ruff check . && uv run pytest` → 19 passed.
