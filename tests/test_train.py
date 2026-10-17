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


def sample_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # The CSV is price-sorted; sample() + the shuffled split keep the holdout
    # in-distribution so R^2 stays meaningful.
    frame = pd.read_csv("data/raw/diamonds.csv").sample(n=400, random_state=42)
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    return (
        apply_preprocessor(preprocessor, split.x_train),
        split.y_train,
        apply_preprocessor(preprocessor, split.x_holdout),
        split.y_holdout,
    )


def test_smoke_train_returns_model_and_metrics() -> None:
    result = train_model(*sample_splits())

    assert set(result.metrics) == {"holdout_r2", "holdout_rmse"}
    assert -1.0 <= result.metrics["holdout_r2"] <= 1.0
    assert result.metrics["holdout_rmse"] > 0
    assert hasattr(result.model, "predict")


def test_training_is_deterministic_for_fixed_seed() -> None:
    splits = sample_splits()
    first = train_model(*splits)
    second = train_model(*splits)
    # Parallel RF (n_jobs=-1) has float-summation-order noise; determinism
    # holds up to floating-point tolerance, not bitwise.
    assert first.metrics["holdout_r2"] == pytest.approx(second.metrics["holdout_r2"])
    assert first.metrics["holdout_rmse"] == pytest.approx(second.metrics["holdout_rmse"])
