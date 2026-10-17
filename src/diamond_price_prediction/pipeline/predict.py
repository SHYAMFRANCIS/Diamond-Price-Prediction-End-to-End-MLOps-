"""Predict seam: raw feature dict -> price in dollars.

Ticket 05/06 will load the persisted preprocessor + registered model here;
the tracer bullet trains in memory and injects the model.
"""

from typing import Any

import numpy as np
import pandas as pd

from diamond_price_prediction.pipeline.transform import (
    CATEGORICAL_GRADES,
    NUMERIC_FEATURES,
    encode_grades,
)


def predict_price(model: Any, features: dict[str, Any]) -> float:
    """Predict a diamond's price in dollars from raw feature values."""
    row = pd.DataFrame([features])[NUMERIC_FEATURES + list(CATEGORICAL_GRADES)]
    encoded = encode_grades(row)
    log_price = float(model.predict(encoded)[0])
    return float(np.expm1(log_price))
