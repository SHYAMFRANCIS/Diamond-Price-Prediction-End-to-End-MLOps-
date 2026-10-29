from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from diamond_price_prediction.pipeline.transform import (
    NUMERIC_FEATURES,
    apply_preprocessor,
    build_feature_matrix,
    encode_grades,
    fit_preprocessor,
    split_data,
)
from diamond_price_prediction.utils.artifacts import load_joblib, save_joblib

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "diamonds_sample.csv"


def sample_frame() -> pd.DataFrame:
    """Committed 600-row sample: tests never read DVC data or the network."""
    return pd.read_csv(FIXTURE_CSV).head(200)


def test_grade_mappings_follow_natural_order() -> None:
    df = pd.DataFrame(
        {
            "cut": ["Fair", "Ideal"],
            "color": ["J", "D"],
            "clarity": ["I1", "IF"],
        }
    )
    encoded = encode_grades(df)
    assert encoded["cut"].tolist() == [0, 4]
    assert encoded["color"].tolist() == [0, 6]
    assert encoded["clarity"].tolist() == [0, 7]


def test_unknown_grade_raises() -> None:
    with pytest.raises(ValueError, match="Unknown cut grades"):
        encode_grades(pd.DataFrame({"cut": ["Flawless"], "color": ["E"], "clarity": ["IF"]}))


def test_feature_matrix_shapes_and_log_target() -> None:
    features, target = build_feature_matrix(sample_frame())
    assert features.shape == (200, 9)
    assert target.shape == (200,)
    raw_max = sample_frame()["price"].max()
    assert target.max() == pytest.approx(np.log1p(raw_max))
    assert target.max() < 12  # log units, not dollars


def test_missing_column_raises() -> None:
    with pytest.raises(ValueError, match="Missing columns"):
        build_feature_matrix(pd.DataFrame({"carat": [0.2]}))


def test_split_is_deterministic_80_20_and_shuffled() -> None:
    # The raw file is block-sorted by price (see the EDA notebook), so a
    # positional split would be biased; the holdout must not be the row-order
    # tail of the frame.
    features, target = build_feature_matrix(sample_frame())
    first = split_data(features, target)
    second = split_data(features, target)

    assert len(first.x_train) == 160
    assert len(first.x_holdout) == 40
    assert first.x_train.index.tolist() == second.x_train.index.tolist()
    assert first.x_holdout.index.tolist() == second.x_holdout.index.tolist()
    # Holdout is a shuffled sample, not the price-sorted tail of the frame.
    assert set(first.x_holdout.index) != set(features.index[160:])


def test_preprocessor_fits_on_train_rows_only() -> None:
    frame = sample_frame()
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)

    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    train_medians = split.x_train[NUMERIC_FEATURES].median().to_numpy()
    assert np.allclose(imputer.statistics_, train_medians)

    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    assert np.allclose(scaler.mean_, split.x_train[NUMERIC_FEATURES].mean().to_numpy())


def test_preprocessor_imputes_missing_and_scales_numerics() -> None:
    frame = sample_frame()
    frame.loc[3, "carat"] = np.nan
    frame.loc[7, "depth"] = np.nan
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)

    matrix = apply_preprocessor(preprocessor, split.x_train)
    assert matrix.shape == (160, 9)
    assert np.isfinite(matrix).all()
    # Numeric block (first 6 columns) is standardized...
    assert np.allclose(matrix[:, :6].mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(matrix[:, :6].std(axis=0), 1.0, atol=1e-9)
    # ...while the ordinal grade codes pass through untouched.
    assert set(np.unique(matrix[:, 6:])).issubset(set(range(8)))


def test_preprocessor_round_trips_via_joblib(tmp_path) -> None:
    features, target = build_feature_matrix(sample_frame())
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)

    path = save_joblib(preprocessor, tmp_path / "preprocessor.joblib")
    loaded = load_joblib(path)

    assert np.allclose(
        apply_preprocessor(preprocessor, split.x_holdout),
        apply_preprocessor(loaded, split.x_holdout),
    )
