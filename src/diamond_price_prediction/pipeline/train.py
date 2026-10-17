"""Train seam: transformed data -> trained model + metrics dict."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class TrainResult:
    model: RandomForestRegressor
    metrics: dict[str, float]


def train_model(
    features: pd.DataFrame,
    target: np.ndarray,
    random_state: int = 42,
) -> TrainResult:
    """Fit a regressor on transformed data; report holdout metrics (log units).

    Tracer-bullet scope (ticket 05 adds cross-validation, MLflow, model
    comparison): single model, single 80/20 split, R^2 + RMSE on the holdout.
    """
    split = int(len(features) * 0.8)
    x_train, x_holdout = features.iloc[:split], features.iloc[split:]
    y_train, y_holdout = target[:split], target[split:]

    model = RandomForestRegressor(n_estimators=50, random_state=random_state, n_jobs=-1)
    model.fit(x_train, y_train)

    predictions = model.predict(x_holdout)
    residuals = y_holdout - predictions
    metrics = {
        "holdout_r2": float(model.score(x_holdout, y_holdout)),
        "holdout_rmse": float(np.sqrt(np.mean(residuals**2))),
    }
    return TrainResult(model=model, metrics=metrics)
