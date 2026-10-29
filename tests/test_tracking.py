"""MLflow tracking tests: runs recorded, winner reloadable, all offline."""

from pathlib import Path

import mlflow
import pandas as pd
import pytest

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import (
    apply_preprocessor,
    build_feature_matrix,
    fit_preprocessor,
    split_data,
)
from diamond_price_prediction.utils.tracking import TrackingConfig, log_candidate_runs

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "diamonds_sample.csv"

REALISTIC_DIAMOND = {
    "carat": 0.23,
    "cut": "Ideal",
    "color": "E",
    "clarity": "SI2",
    "depth": 61.5,
    "table": 55,
    "x": 3.95,
    "y": 3.98,
    "z": 2.43,
}


@pytest.fixture()
def tracked_result(tmp_path):
    """Train on a 200-row sample against a throwaway local MLflow backend."""
    frame = pd.read_csv(FIXTURE_CSV).sample(n=200, random_state=42)
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    config = TrackingConfig(
        tracking_uri=f"sqlite:///{tmp_path / 'mlruns.db'}",
        experiment_name="test-experiment",
        artifact_root=str(tmp_path / "mlruns"),
        registered_model_name=None,
    )
    result = train_model(
        apply_preprocessor(preprocessor, split.x_train),
        split.y_train,
        apply_preprocessor(preprocessor, split.x_holdout),
        split.y_holdout,
        tracking=config,
    )
    mlflow.set_tracking_uri(config.tracking_uri)
    return result, preprocessor, config


def test_every_candidate_is_recorded_as_a_run(tracked_result) -> None:
    result, _, _ = tracked_result
    runs = mlflow.search_runs()

    assert len(result.run_ids) == 5
    assert len(runs) == 5
    assert set(runs["tags.mlflow.runName"]) == {c.name for c in result.candidates}
    assert "metrics.cv_rmse_mean" in runs.columns  # metrics landed in the backend store


def test_runs_carry_params_and_metrics(tracked_result) -> None:
    result, _, _ = tracked_result
    run = mlflow.get_run(result.run_ids[0])

    assert run.data.params  # hyperparameters logged
    assert {"cv_rmse_mean", "holdout_r2", "holdout_rmse_dollars"} <= set(run.data.metrics)


def test_best_model_round_trips_through_the_predict_seam(tracked_result) -> None:
    result, preprocessor, _ = tracked_result
    best_run_id = result.run_ids[
        [c.name for c in result.candidates].index(result.best_name)
    ]

    loaded = mlflow.sklearn.load_model(f"runs:/{best_run_id}/model")
    expected = predict_price(result.model, preprocessor, REALISTIC_DIAMOND)
    actual = predict_price(loaded, preprocessor, REALISTIC_DIAMOND)
    assert actual == pytest.approx(expected, rel=1e-6)
    assert 100.0 < actual < 100_000.0


def test_tree_winner_logs_and_reloads(tmp_path) -> None:
    """Regression: skops refuses raw sklearn Tree storage unless it's trusted.

    The fixture above wins with LinearRegression, which hides the problem —
    this test pins the case that broke the first full run (a tree model)."""
    from sklearn.ensemble import RandomForestRegressor

    from diamond_price_prediction.pipeline.train import CandidateScore, TrainResult

    frame = pd.read_csv(FIXTURE_CSV).sample(n=200, random_state=42)
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    x_train = apply_preprocessor(preprocessor, split.x_train)
    model = RandomForestRegressor(n_estimators=10, random_state=42, n_jobs=-1)
    model.fit(x_train, split.y_train)

    result = TrainResult(
        model=model,
        best_name="RandomForestRegressor",
        metrics={},
        candidates=[
            CandidateScore(
                name="RandomForestRegressor",
                params={"n_estimators": 10},
                cv_rmse_mean=0.1,
                cv_rmse_std=0.01,
                cv_r2_mean=0.9,
                holdout_r2=0.9,
                holdout_rmse=0.1,
                holdout_rmse_dollars=100.0,
            )
        ],
    )
    config = TrackingConfig(
        tracking_uri=f"sqlite:///{tmp_path / 'mlruns.db'}",
        experiment_name="tree-experiment",
        artifact_root=str(tmp_path / "mlruns"),
        registered_model_name=None,
    )
    run_ids = log_candidate_runs(result, {"RandomForestRegressor": [0.1, 0.11]}, config)

    loaded = mlflow.sklearn.load_model(f"runs:/{run_ids[0]}/model")
    expected = predict_price(result.model, preprocessor, REALISTIC_DIAMOND)
    assert predict_price(loaded, preprocessor, REALISTIC_DIAMOND) == pytest.approx(
        expected, rel=1e-6
    )
