"""Transform seam: raw DataFrame -> model-ready matrices + persisted preprocessor.

Stage entry point (`python -m diamond_price_prediction.pipeline.transform`)
reads the DVC-tracked raw CSV and writes the deterministic train/holdout split
plus the fitted preprocessor for the train and predict stages to share.

Why ordinal encoding (not one-hot): cut/color/clarity are ordered grades, so
the model should see Fair < Good < ... < Ideal as increasing numbers.
Why log1p on price: the target is right-skewed (see EDA); prediction inverts
it with expm1 so users always see dollars.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from diamond_price_prediction.components.data_ingestion import RAW_CSV_PATH
from diamond_price_prediction.utils.artifacts import (
    PREPROCESSOR_PATH,
    PROCESSED_DIR,
    save_joblib,
)
from diamond_price_prediction.utils.params import load_params

# Grade order, low -> high. Ordinal (not one-hot) because these features are
# ordered grades: the model should see Fair < Good < ... < Ideal as numbers.
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]  # worst -> best clarity color
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CATEGORICAL_GRADES = {"cut": CUT_ORDER, "color": COLOR_ORDER, "clarity": CLARITY_ORDER}
NUMERIC_FEATURES = ["carat", "depth", "table", "x", "y", "z"]
FEATURE_COLUMNS = NUMERIC_FEATURES + list(CATEGORICAL_GRADES)
TARGET_COLUMN = "price"

TEST_SIZE = 0.2
RANDOM_STATE = 42

logger = logging.getLogger(__name__)


@dataclass
class DataSplit:
    """The deterministic 80/20 train/holdout split shared by all stages."""

    x_train: pd.DataFrame
    x_holdout: pd.DataFrame
    y_train: np.ndarray
    y_holdout: np.ndarray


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
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    features = encode_grades(df[FEATURE_COLUMNS])
    target = np.log1p(df[TARGET_COLUMN].to_numpy())
    return features, target


def split_data(
    features: pd.DataFrame,
    target: np.ndarray,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DataSplit:
    """Shuffled, deterministic 80/20 split.

    Shuffling matters here: the raw CSV is block-sorted by price (ascending
    runs of ~330 rows, then a jump to another price band), so a positional
    split would train on one set of price bands and hold out others. See
    notebooks/01_eda.ipynb for the measured structure.
    """
    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return DataSplit(
        x_train=x_train,
        x_holdout=x_holdout,
        y_train=np.asarray(y_train),
        y_holdout=np.asarray(y_holdout),
    )


def fit_preprocessor(train_features: pd.DataFrame) -> ColumnTransformer:
    """Fit the shared preprocessor on training rows only (no holdout leakage).

    Numerics get median imputation + standard scaling; the ordinal grade codes
    pass through unchanged. Fitted on train, applied to train and holdout —
    training and prediction consume the identical fitted object.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", "passthrough", list(CATEGORICAL_GRADES)),
        ]
    )
    preprocessor.fit(train_features[FEATURE_COLUMNS])
    return preprocessor


def apply_preprocessor(preprocessor: ColumnTransformer, features: pd.DataFrame) -> np.ndarray:
    """Apply the fitted preprocessor -> numeric matrix in FEATURE_COLUMNS order."""
    return preprocessor.transform(features[FEATURE_COLUMNS])


def main() -> None:
    """Transform stage: raw CSV -> split CSVs + persisted preprocessor."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df = pd.read_csv(RAW_CSV_PATH)
    features, target = build_feature_matrix(df)
    split_params = load_params().get("split", {})
    split = split_data(
        features,
        target,
        test_size=float(split_params.get("test_size", TEST_SIZE)),
        random_state=int(split_params.get("random_state", RANDOM_STATE)),
    )
    preprocessor = fit_preprocessor(split.x_train)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    split.x_train.to_csv(PROCESSED_DIR / "x_train.csv", index=False)
    split.x_holdout.to_csv(PROCESSED_DIR / "x_holdout.csv", index=False)
    pd.DataFrame({"log_price": split.y_train}).to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    pd.DataFrame({"log_price": split.y_holdout}).to_csv(
        PROCESSED_DIR / "y_holdout.csv", index=False
    )
    save_joblib(preprocessor, PREPROCESSOR_PATH)

    logger.info(
        "Transform complete: %d train / %d holdout rows -> %s; preprocessor -> %s",
        len(split.x_train),
        len(split.x_holdout),
        PROCESSED_DIR,
        PREPROCESSOR_PATH,
    )


if __name__ == "__main__":
    main()
