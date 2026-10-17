"""Predict seam: raw feature dict -> price in dollars.

Consumes the persisted preprocessor (ticket 04) and the trained model exactly
as the training stage did, so training/serving skew is impossible by
construction; the log1p target is inverted here with expm1.
"""

from typing import Any

import numpy as np
import pandas as pd

from diamond_price_prediction.pipeline.transform import (
    FEATURE_COLUMNS,
    apply_preprocessor,
    encode_grades,
)


def predict_price(model: Any, preprocessor: Any, features: dict[str, Any]) -> float:
    """Predict a diamond's price in dollars from raw feature values."""
    row = pd.DataFrame([features])[FEATURE_COLUMNS]
    encoded = encode_grades(row)
    matrix = apply_preprocessor(preprocessor, encoded)
    log_price = float(model.predict(matrix)[0])
    return float(np.expm1(log_price))
