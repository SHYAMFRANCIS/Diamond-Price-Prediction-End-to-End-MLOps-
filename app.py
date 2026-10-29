"""Flask serving layer: validated HTML form -> predict seam -> dollars.

The route never preprocesses. It validates raw user input, builds the nine
feature values, and delegates to `predict_price` with the persisted
preprocessor + trained model — the same seam training used, so serving cannot
drift from training.

Bounds come from notebooks/01_eda.ipynb §5: dataset-supported ranges with
headroom. Zero/negative dimensions are data-entry errors in the raw file, so
the form floor for x/y/z is 0.1 mm rather than 0.
"""

import os
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

from flask import Flask, render_template, request

from diamond_price_prediction.pipeline.predict import predict_price
from diamond_price_prediction.pipeline.transform import CATEGORICAL_GRADES
from diamond_price_prediction.utils.artifacts import (
    MODEL_PATH,
    PREPROCESSOR_PATH,
    load_joblib,
)

# field -> (inclusive min, inclusive max); order is the form's numeric order.
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "carat": (0.1, 6.0),
    "depth": (30.0, 80.0),
    "table": (40.0, 100.0),
    "x": (0.1, 15.0),
    "y": (0.1, 15.0),
    "z": (0.1, 10.0),
}

Predictor = Callable[[dict[str, Any]], float]


@lru_cache(maxsize=1)
def load_predictor() -> Predictor:
    """Load the persisted artifacts once per process and bind them to the seam.

    Lazy on purpose: importing this module (tests, `flask --app app`) must not
    require the 60 MB model artifact to exist or pay for loading it.
    """
    model = load_joblib(MODEL_PATH)
    preprocessor = load_joblib(PREPROCESSOR_PATH)

    def predictor(features: dict[str, Any]) -> float:
        return predict_price(model, preprocessor, features)

    return predictor


def _artifact_predictor(features: dict[str, Any]) -> float:
    """Default predictor: the seam bound to the artifacts loaded once per process."""
    return load_predictor()(features)


def validate_form(form: Mapping[str, str]) -> tuple[dict[str, Any], dict[str, str]]:
    """Raw form -> (features, errors). Never raises; empty/invalid stays out.

    Errors are keyed by field so the template can render them next to the
    offending input while preserving everything the user typed.
    """
    features: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for field, (low, high) in NUMERIC_BOUNDS.items():
        raw = (form.get(field) or "").strip()
        if not raw:
            errors[field] = "Required."
            continue
        try:
            value = float(raw)
        except ValueError:
            errors[field] = "Must be a number."
            continue
        if not low <= value <= high:
            errors[field] = f"Must be between {low:g} and {high:g}."
            continue
        features[field] = value

    for field, allowed in CATEGORICAL_GRADES.items():
        raw = (form.get(field) or "").strip()
        if not raw:
            errors[field] = "Required."
        elif raw not in allowed:
            errors[field] = f"Must be one of: {', '.join(allowed)}."
        else:
            features[field] = raw

    return features, errors


def create_app(predictor: Predictor | None = None) -> Flask:
    """Build the app. Tests inject a stub predictor; production uses artifacts."""
    app = Flask(__name__)
    # Nine small fields: reject oversized bodies before form parsing does work.
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    predict = predictor or _artifact_predictor

    @app.route("/", methods=["GET", "POST"])
    def index() -> str | tuple[str, int]:
        context: dict[str, Any] = {
            "options": CATEGORICAL_GRADES,
            "bounds": NUMERIC_BOUNDS,
            "values": {},
            "errors": {},
            "price": None,
        }
        if request.method == "GET":
            return render_template("index.html", **context)

        features, errors = validate_form(request.form)
        context.update(values=request.form, errors=errors)
        if errors:
            # 400 is honest: the request never reached the model.
            return render_template("index.html", **context), 400

        context["price"] = predict(features)
        return render_template("index.html", **context)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        """Liveness probe for the container/CI smoke test; does not load the model."""
        return {"status": "ok"}

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,  # never enable the debugger in a served configuration
    )
