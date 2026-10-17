import numpy as np
import pandas as pd
import pytest

from diamond_price_prediction.pipeline.transform import (
    build_feature_matrix,
    encode_grades,
)


def sample_frame() -> pd.DataFrame:
    return pd.read_csv("data/raw/diamonds.csv").head(200)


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
