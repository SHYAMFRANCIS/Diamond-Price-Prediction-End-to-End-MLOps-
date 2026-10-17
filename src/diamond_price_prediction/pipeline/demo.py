"""Tracer-bullet demo: raw sample -> trained model -> predicted price.

Run: uv run python -m diamond_price_prediction.pipeline.demo
"""

import pandas as pd

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import (
    apply_preprocessor,
    build_feature_matrix,
    fit_preprocessor,
    split_data,
)


def main() -> None:
    frame = pd.read_csv("data/raw/diamonds.csv")
    sample = frame.sample(n=2_000, random_state=42)

    features, target = build_feature_matrix(sample)
    split = split_data(features, target)
    preprocessor = fit_preprocessor(split.x_train)
    result = train_model(
        apply_preprocessor(preprocessor, split.x_train),
        split.y_train,
        apply_preprocessor(preprocessor, split.x_holdout),
        split.y_holdout,
    )
    print(f"best model: {result.best_name}")
    print(f"holdout R^2: {result.metrics['holdout_r2']:.4f}")
    print(f"holdout RMSE (log units): {result.metrics['holdout_rmse']:.4f}")
    print(f"holdout RMSE (dollars): ${result.metrics['holdout_rmse_dollars']:,.2f}")

    row = sample.iloc[0]
    raw_features = row.drop("price").to_dict()
    predicted = predict_price(result.model, preprocessor, raw_features)
    print(f"predicted: ${predicted:,.2f} | actual: ${row['price']:,.2f}")


if __name__ == "__main__":
    main()
