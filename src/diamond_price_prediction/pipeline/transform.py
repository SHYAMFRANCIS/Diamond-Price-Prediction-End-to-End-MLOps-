"""Transform seam: raw DataFrame -> (feature matrix, log-target).

Tracer-bullet scope (ticket 04 adds imputation, scaling, persistence):
grade-ordered ordinal encoding of cut/color/clarity + log1p price target.
"""

import numpy as np
import pandas as pd

# Grade order, low -> high. Ordinal (not one-hot) because these features are
# ordered grades: the model should see Fair < Good < ... < Ideal as numbers.
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best clarity color
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CATEGORICAL_GRADES = {"cut": CUT_ORDER, "color": COLOR_ORDER, "clarity": CLARITY_ORDER}
NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]
TARGET_COLUMN = "price"


def encode_grades(df: pd.DataFrame) -> pd.DataFrame:
    """Map each categorical grade column to its ordinal integer."""
    out = df.copy()
    for column, order in CATEGORICAL_GRADES.items():
        mapping = {grade: idx for idx, grade in enumerate(order)}
        out[column] = out[column].map(mapping)
        if out[column].isna().any():
            bad = sorted(set(df[column][out[column].isna()]))
            raise ValueError(f"Unknown {column} grades: {bad} (allowed: {order})")
    return out


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Raw diamonds DataFrame -> (encoded feature matrix, log1p target)."""
    missing = set(NUMERIC_FEATURES + list(CATEGORICAL_GRADES) + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    features = encode_grades(df[NUMERIC_FEATURES + list(CATEGORICAL_GRADES)])
    target = np.log1p(df[TARGET_COLUMN].to_numpy())
    return features, target
