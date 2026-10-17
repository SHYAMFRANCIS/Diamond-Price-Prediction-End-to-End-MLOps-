import pandas as pd

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import build_feature_matrix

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


def trained_model():
    frame = pd.read_csv("data/raw/diamonds.csv").sample(n=500, random_state=42)
    features, target = build_feature_matrix(frame)
    return train_model(features, target).model


def test_prediction_is_in_dollar_units() -> None:
    price = predict_price(trained_model(), REALISTIC_DIAMOND)
    assert isinstance(price, float)
    assert 100.0 < price < 100_000.0  # dollars, not log units (log would be ~6)


def test_prediction_is_sane_for_the_real_row() -> None:
    # This exact row's real price is $326; a 500-row model should land in the
    # right order of magnitude, nowhere near log-units (~5.8) or a huge value.
    price = predict_price(trained_model(), REALISTIC_DIAMOND)
    assert 100.0 < price < 2000.0
