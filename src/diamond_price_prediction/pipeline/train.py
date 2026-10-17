"""Train seam: preprocessed splits -> trained model + metrics dict.

Split arguments come from the transform stage (ticket 04), which fits the
shared preprocessor on train rows only and hands back the shuffled 80/20 split.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


@dataclass
class TrainResult:
    model: RandomForestRegressor
    metrics: dict[str, float]


def train_model(
    x_train: np.ndarray | pd.DataFrame,
    y_train: np.ndarray,
    x_holdout: np.ndarray | pd.DataFrame,
    y_holdout: np.ndarray,
    *,
    random_state: int = 42,
) -> TrainResult:
    """Fit a regressor on the training split; report holdout metrics.

    Tracer-bullet scope (ticket 05 adds candidate comparison, 5-fold CV and
    MLflow tracking): single model, R^2 + RMSE on the untouched holdout.
    """
    model = RandomForestRegressor(n_estimators=50, random_state=random_state, n_jobs=-1)
    model.fit(x_train, y_train)

    predictions = model.predict(x_holdout)
    residuals = y_holdout - predictions
    metrics = {
        "holdout_r2": float(model.score(x_holdout, y_holdout)),
        "holdout_rmse": float(np.sqrt(np.mean(residuals**2))),
    }
    return TrainResult(model=model, metrics=metrics)
