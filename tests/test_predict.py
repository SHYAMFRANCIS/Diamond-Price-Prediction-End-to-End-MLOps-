from pathlib import Path

import pandas as pd

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import (
    apply_preprocessor,
    build_feature_matrix,
    fit_preprocessor,
    split_data,
)

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "diamonds_sample.csv"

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


def trained_model_and_preprocessor() -> tuple[object, object]:
    frame = pd.read_csv(FIXTURE_CSV).sample(n=500, random_state=42)
    features, target = build_feature_matrix(frame)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    result = train_model(
        apply_preprocessor(preprocessor, split.x_train),
        split.y_train,
        apply_preprocessor(preprocessor, split.x_holdout),
        split.y_holdout,
    )
    return result.model, preprocessor


def test_prediction_is_in_dollar_units() -> None:
    model, preprocessor = trained_model_and_preprocessor()
    price = predict_price(model, preprocessor, REALISTIC_DIAMOND)
    assert isinstance(price, float)
    assert 100.0 < price < 100_000.0  # dollars, not log units (log would be ~6)


def test_prediction_is_sane_for_the_real_row() -> None:
    # This exact row's real price is $326; a 500-row model should land in the
    # right order of magnitude, nowhere near log-units (~5.8) or a huge value.
    model, preprocessor = trained_model_and_preprocessor()
    price = predict_price(model, preprocessor, REALISTIC_DIAMOND)
    assert 100.0 < price < 2000.0
