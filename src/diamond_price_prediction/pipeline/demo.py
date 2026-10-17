"""Tracer-bullet demo: raw sample -> trained model -> predicted price.

Run: uv run python -m diamond_price_prediction.pipeline.demo
"""

import pandas as pd

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.train import train_model
from diamond_price_prediction.pipeline.transform import build_feature_matrix


def main() -> None:
    frame = pd.read_csv("data/raw/diamonds.csv")
    sample = frame.sample(n=2_000, random_state=42)

    features, target = build_feature_matrix(sample)
    result = train_model(features, target)
    print(f"holdout R^2: {result.metrics['holdout_r2']:.4f}")
    print(f"holdout RMSE (log units): {result.metrics['holdout_rmse']:.4f}")

    row = sample.iloc[0]
    raw_features = row.drop("price").to_dict()
    predicted = predict_price(result.model, raw_features)
    print(f"predicted: ${predicted:,.2f} | actual: ${row['price']:,.2f}")


if __name__ == "__main__":
    main()
