# 05: Model trainer + MLflow experiment tracking

**What to build:** The training stage that compares five regressors with 5-fold cross-validation, selects by CV RMSE, reports holdout R²/RMSE for the winner, and logs params/metrics/artifacts of every run to a local MLflow instance, registering the best model.

**Blocked by:** 04 (full transformation)

**Status:** ready-for-agent

- [ ] Five candidates trained through the train seam: LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor
- [ ] Selection by 5-fold CV RMSE; per-model CV results visible; holdout R² and RMSE reported for the winner
- [ ] Every run logs params + metrics to MLflow (local SQLite backend, artifacts under ./mlruns); a test asserts a run is recorded using the 200-row smoke sample
- [ ] Best model logged/registered via mlflow.sklearn; loading it back reproduces predictions through the predict seam
- [ ] The measured R² and RMSE recorded — this is the number the README and resume will cite (never invented)
- [ ] MLflow server documented on port 5001 (Flask keeps 5000); ruff+pytest green; one conventional commit
