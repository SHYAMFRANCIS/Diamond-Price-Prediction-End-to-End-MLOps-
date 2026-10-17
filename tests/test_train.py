import numpy as np
import pandas as pd
import pytest

from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import build_feature_matrix


def frame() -> pd.DataFrame:
    # The CSV is price-sorted; a head() slice is the cheapest prefix and puts
    # the holdout out-of-distribution (r2 goes deeply negative). Sample.
    return pd.read_csv("data/raw/diamonds.csv").sample(n=200, random_state=42)


def sample_data() -> tuple[pd.DataFrame, np.ndarray]:
    return build_feature_matrix(frame())


def test_smoke_train_returns_model_and_metrics() -> None:
    features, target = sample_data()
    result = train_model(features, target)

    assert set(result.metrics) == {"holdout_r2", "holdout_rmse"}
    assert -1.0 <= result.metrics["holdout_r2"] <= 1.0
    assert result.metrics["holdout_rmse"] > 0
    assert hasattr(result.model, "predict")


def test_training_is_deterministic_for_fixed_seed() -> None:
    features, target = sample_data()
    first = train_model(features, target)
    second = train_model(features, target)
    # Parallel RF (n_jobs=-1) has float-summation-order noise; determinism
    # holds up to floating-point tolerance, not bitwise.
    assert first.metrics["holdout_r2"] == pytest.approx(second.metrics["holdout_r2"])
    assert first.metrics["holdout_rmse"] == pytest.approx(second.metrics["holdout_rmse"])
