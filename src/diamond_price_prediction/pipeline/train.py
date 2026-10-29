"""Train seam: preprocessed splits -> compared models + metrics, tracked in MLflow.

Stage entry point (`python -m diamond_price_prediction.pipeline.train`) loads
the split written by the transform stage, compares five regressors by 5-fold
cross-validated RMSE, reports holdout metrics for the winner, logs every run to
MLflow, and persists the best model + metrics.json for the serving stage.

Cross-validation uses a shuffled KFold because the dataset is block-sorted by
price (see notebooks/01_eda.ipynb): unshuffled folds would each be a contiguous
price band rather than an honest sample.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_validate

from diamond_price_prediction.pipeline.transform import apply_preprocessor
from diamond_price_prediction.utils.artifacts import (
    METRICS_PATH,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DIR,
    load_joblib,
    save_joblib,
)
from diamond_price_prediction.utils.params import load_params
from diamond_price_prediction.utils.tracking import TrackingConfig, log_candidate_runs

logger = logging.getLogger(__name__)

CV_FOLDS = 5
RANDOM_STATE = 42


@dataclass
class CandidateScore:
    """One model's cross-validated and holdout results."""

    name: str
    params: dict[str, Any]
    cv_rmse_mean: float
    cv_rmse_std: float
    cv_r2_mean: float
    holdout_r2: float
    holdout_rmse: float
    holdout_rmse_dollars: float


@dataclass
class TrainResult:
    """The winning (already fitted) model plus the full comparison table."""

    model: Any
    best_name: str
    metrics: dict[str, float]
    candidates: list[CandidateScore]
    cv_folds: int = CV_FOLDS
    run_ids: list[str] = field(default_factory=list)


def candidate_models(
    random_state: int = RANDOM_STATE,
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The five regressors compared by this stage (plan M4 / ticket 05).

    The forest is regularized with min_samples_leaf=5 on purpose: fully-grown
    trees fit training noise and serialize to ~700 MB, which no Docker image or
    Flask worker should carry — pruning leaves costs ~0.0003 R^2 for ~11x
    smaller artifacts (measured, see artifacts/metrics.json).

    `overrides` comes from params.yaml's `models:` section (a DVC `params:`
    dep), so tuning happens in params — not by editing this code — and
    random_state is applied uniformly afterwards.
    """
    models: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            n_jobs=-1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            n_estimators=150,
            max_depth=3,
        ),
    }
    for name, params in (overrides or {}).items():
        if name not in models:
            raise ValueError(f"Unknown model in params: {name} (known: {sorted(models)})")
        models[name].set_params(**params)
    for model in models.values():
        if "random_state" in model.get_params():
            model.set_params(random_state=random_state)
    return models


def _scalar_params(model: Any) -> dict[str, Any]:
    """Hyperparameters worth showing in the MLflow UI (scalars only)."""
    return {
        key: value
        for key, value in model.get_params().items()
        if isinstance(value, int | float | str | bool)
    }


def _dollar_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """RMSE in dollars: invert the log1p target before comparing."""
    return float(np.sqrt(np.mean((np.expm1(y_true) - np.expm1(y_pred)) ** 2)))


def train_model(
    x_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray,
    x_holdout: np.ndarray | pd.DataFrame,
    y_holdout: np.ndarray,
    *,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
    model_overrides: dict[str, dict[str, Any]] | None = None,
    tracking: TrackingConfig | None = None,
) -> TrainResult:
    """Compare five regressors, select by CV RMSE, report holdout metrics.

    With `tracking` set, every candidate becomes an MLflow run and the winner's
    model is logged as an artifact (run IDs come back on the result).
    """
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {"rmse": "neg_root_mean_squared_error", "r2": "r2"}

    candidates: list[CandidateScore] = []
    fold_rmse: dict[str, list[float]] = {}
    fitted: dict[str, Any] = {}

    for name, model in candidate_models(random_state, model_overrides).items():
        scores = cross_validate(model, x_train, y_train, cv=cv, scoring=scoring)
        rmse = -scores["test_rmse"]
        fold_rmse[name] = [float(value) for value in rmse]

        model.fit(x_train, y_train)
        fitted[name] = model
        predictions = model.predict(x_holdout)
        residuals = y_holdout - predictions
        candidates.append(
            CandidateScore(
                name=name,
                params=_scalar_params(model),
                cv_rmse_mean=float(rmse.mean()),
                cv_rmse_std=float(rmse.std()),
                cv_r2_mean=float(scores["test_r2"].mean()),
                holdout_r2=float(model.score(x_holdout, y_holdout)),
                holdout_rmse=float(np.sqrt(np.mean(residuals**2))),
                holdout_rmse_dollars=_dollar_rmse(y_holdout, predictions),
            )
        )
        logger.info(
            "%s: CV RMSE %.4f (+/- %.4f), holdout R^2 %.4f",
            name,
            candidates[-1].cv_rmse_mean,
            candidates[-1].cv_rmse_std,
            candidates[-1].holdout_r2,
        )

    winner = min(candidates, key=lambda candidate: candidate.cv_rmse_mean)
    result = TrainResult(
        model=fitted[winner.name],
        best_name=winner.name,
        metrics={
            "cv_rmse_mean": winner.cv_rmse_mean,
            "cv_rmse_std": winner.cv_rmse_std,
            "cv_r2_mean": winner.cv_r2_mean,
            "holdout_r2": winner.holdout_r2,
            "holdout_rmse": winner.holdout_rmse,
            "holdout_rmse_dollars": winner.holdout_rmse_dollars,
        },
        candidates=candidates,
        cv_folds=cv_folds,
    )
    logger.info("Selected %s by CV RMSE", winner.name)

    if tracking is not None:
        result.run_ids = log_candidate_runs(result, fold_rmse, tracking)
    return result


def load_processed_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Load the transform stage's outputs; returns matrices + preprocessor."""
    preprocessor = load_joblib(PREPROCESSOR_PATH)
    x_train = apply_preprocessor(preprocessor, pd.read_csv(PROCESSED_DIR / "x_train.csv"))
    x_holdout = apply_preprocessor(preprocessor, pd.read_csv(PROCESSED_DIR / "x_holdout.csv"))
    y_train = pd.read_csv(PROCESSED_DIR / "y_train.csv")["log_price"].to_numpy()
    y_holdout = pd.read_csv(PROCESSED_DIR / "y_holdout.csv")["log_price"].to_numpy()
    return x_train, y_train, x_holdout, y_holdout, preprocessor


def main() -> None:
    """Train stage: processed splits -> MLflow runs + best model + metrics.json."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    x_train, y_train, x_holdout, y_holdout, _ = load_processed_data()

    params = load_params()
    train_params = params.get("train", {})
    result = train_model(
        x_train,
        y_train,
        x_holdout,
        y_holdout,
        cv_folds=int(train_params.get("cv_folds", CV_FOLDS)),
        random_state=int(train_params.get("random_state", RANDOM_STATE)),
        model_overrides=params.get("models"),
        tracking=TrackingConfig(registered_model_name="diamond-price-model"),
    )

    save_joblib(result.model, MODEL_PATH)
    summary = {
        "best_model": result.best_name,
        "cv_folds": result.cv_folds,
        "n_train": int(len(x_train)),
        "n_holdout": int(len(x_holdout)),
        "metrics": result.metrics,
        "candidates": [
            {
                "name": candidate.name,
                "cv_rmse_mean": candidate.cv_rmse_mean,
                "cv_rmse_std": candidate.cv_rmse_std,
                "cv_r2_mean": candidate.cv_r2_mean,
                "holdout_r2": candidate.holdout_r2,
                "holdout_rmse": candidate.holdout_rmse,
                "holdout_rmse_dollars": candidate.holdout_rmse_dollars,
            }
            for candidate in result.candidates
        ],
        "mlflow_run_ids": result.run_ids,
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    logger.info(
        "Best model: %s | holdout R^2 %.4f | RMSE (log) %.4f | RMSE ($%.2f) -> %s",
        result.best_name,
        result.metrics["holdout_r2"],
        result.metrics["holdout_rmse"],
        result.metrics["holdout_rmse_dollars"],
        MODEL_PATH,
    )


if __name__ == "__main__":
    main()
