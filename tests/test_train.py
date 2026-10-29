from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import (
    apply_preprocessor,
    build_feature_matrix,
    fit_preprocessor,
    split_data,
)

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "diamonds_sample.csv"

CANDIDATE_NAMES = [
    "LinearRegression",
    "Ridge",
    "Lasso",
    "RandomForestRegressor",
    "GradientBoostingRegressor",
]


def sample_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # The CSV is price-sorted; sample() + the shuffled split keep the holdout
    # in-distribution so R^2 stays meaningful.
    frame = pd.read_csv(FIXTURE_CSV).sample(n=400, random_state=42)
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    return (
        apply_preprocessor(preprocessor, split.x_train),
        split.y_train,
        apply_preprocessor(preprocessor, split.x_holdout),
        split.y_holdout,
    )


def test_all_five_candidates_are_evaluated_and_best_is_lowest_cv_rmse() -> None:
    result = train_model(*sample_splits())

    assert [candidate.name for candidate in result.candidates] == CANDIDATE_NAMES
    winner = min(result.candidates, key=lambda candidate: candidate.cv_rmse_mean)
    assert result.best_name == winner.name
    assert hasattr(result.model, "predict")


def test_metrics_report_cross_validated_and_holdout_values() -> None:
    result = train_model(*sample_splits())

    assert set(result.metrics) == {
        "cv_rmse_mean",
        "cv_rmse_std",
        "cv_r2_mean",
        "holdout_r2",
        "holdout_rmse",
        "holdout_rmse_dollars",
    }
    assert result.metrics["cv_rmse_std"] >= 0.0
    assert -1.0 <= result.metrics["holdout_r2"] <= 1.0
    assert result.metrics["holdout_rmse"] > 0
    # Dollar-space RMSE is a price, not a log unit: it must dwarf the log RMSE.
    assert result.metrics["holdout_rmse_dollars"] > result.metrics["holdout_rmse"]
    for candidate in result.candidates:
        assert candidate.cv_rmse_mean > 0
        assert candidate.params  # hyperparameters recorded for MLflow


def test_training_is_deterministic_for_fixed_seed() -> None:
    splits = sample_splits()
    first = train_model(*splits)
    second = train_model(*splits)

    assert first.best_name == second.best_name
    assert first.metrics["holdout_r2"] == pytest.approx(second.metrics["holdout_r2"])
    assert first.metrics["cv_rmse_mean"] == pytest.approx(second.metrics["cv_rmse_mean"])


def test_no_mlflow_runs_are_created_without_tracking_config() -> None:
    result = train_model(*sample_splits())
    assert result.run_ids == []


def test_model_overrides_from_params_reach_the_candidates() -> None:
    result = train_model(
        *sample_splits(),
        model_overrides={"RandomForestRegressor": {"n_estimators": 5}},
    )

    forest = next(c for c in result.candidates if c.name == "RandomForestRegressor")
    assert forest.params["n_estimators"] == 5
    assert result.cv_folds == 5
