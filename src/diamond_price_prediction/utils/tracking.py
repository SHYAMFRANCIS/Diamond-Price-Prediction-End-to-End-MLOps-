"""MLflow tracking: one run per candidate, model artifact for the winner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import mlflow.sklearn

if TYPE_CHECKING:  # runtime import would be circular (train -> tracking -> train)
    from diamond_price_prediction.pipeline.train import TrainResult

DEFAULT_TRACKING_URI = "sqlite:///mlruns.db"
DEFAULT_EXPERIMENT_NAME = "diamond-price-prediction"
DEFAULT_ARTIFACT_ROOT = "./mlruns"
DEFAULT_REGISTERED_MODEL_NAME = "diamond-price-model"


@dataclass(frozen=True)
class TrackingConfig:
    """Where and what to log. Defaults reproduce the documented local setup:
    SQLite backend store + artifacts under ./mlruns (MLflow server, port 5001)."""

    tracking_uri: str = DEFAULT_TRACKING_URI
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    artifact_root: str = DEFAULT_ARTIFACT_ROOT
    registered_model_name: str | None = None


def _prepare_experiment(config: TrackingConfig) -> None:
    """Point MLflow at the backend store, creating the experiment once.

    The artifact root is pinned at creation time so runs logged before the
    server ever starts land in the directory the server later serves.
    """
    mlflow.set_tracking_uri(config.tracking_uri)
    if mlflow.get_experiment_by_name(config.experiment_name) is None:
        artifact_location = config.artifact_root
        if "://" not in artifact_location:
            artifact_location = str(Path(artifact_location).resolve())
        mlflow.create_experiment(config.experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(config.experiment_name)


def log_candidate_runs(
    result: TrainResult,
    fold_rmse: dict[str, list[float]],
    config: TrackingConfig,
) -> list[str]:
    """Log every evaluated candidate as its own run; return the run IDs.

    Each run carries the model's hyperparameters, its cross-validated and
    holdout metrics, and a small JSON artifact with the per-fold RMSEs. The
    winning run additionally gets the fitted model logged (and registered when
    a name is configured) so it can be reloaded through the predict seam.
    """
    _prepare_experiment(config)
    run_ids: list[str] = []
    for candidate in result.candidates:
        with mlflow.start_run(run_name=candidate.name) as active_run:
            mlflow.log_param("cv_folds", result.cv_folds)
            mlflow.log_params(candidate.params)
            mlflow.log_metrics(
                {
                    "cv_rmse_mean": candidate.cv_rmse_mean,
                    "cv_rmse_std": candidate.cv_rmse_std,
                    "cv_r2_mean": candidate.cv_r2_mean,
                    "holdout_r2": candidate.holdout_r2,
                    "holdout_rmse": candidate.holdout_rmse,
                    "holdout_rmse_dollars": candidate.holdout_rmse_dollars,
                }
            )
            mlflow.log_dict({"fold_rmse": fold_rmse[candidate.name]}, "cv_fold_rmse.json")
            if candidate.name == result.best_name:
                mlflow.sklearn.log_model(
                    result.model,
                    name="model",
                    registered_model_name=config.registered_model_name,
                    # skops (MLflow's default sklearn serializer) refuses raw
                    # Tree node arrays by default. We serialized the model we
                    # just fitted in-process, so trusting this one type is safe.
                    skops_trusted_types=["sklearn.tree._tree.Tree"],
                )
            run_ids.append(active_run.info.run_id)
    return run_ids
