"""Serving tests: validation keeps bad input out; the seam is the only path.

The Flask app is built with a recording stub predictor, so these tests assert
routing/validation behaviour only — the real predict seam is exercised against
the trained artifacts in tests/test_predict.py.
"""

from typing import Any

import app as app_module
import pytest
from app import NUMERIC_BOUNDS, create_app, validate_form
from flask.testing import FlaskClient

VALID_FORM = {
    "carat": "0.23",
    "cut": "Ideal",
    "color": "E",
    "clarity": "SI2",
    "depth": "61.5",
    "table": "55",
    "x": "3.95",
    "y": "3.98",
    "z": "2.43",
}

FORM_FIELDS = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]


class RecordingPredictor:
    """Stand-in for the predict seam: remembers every call."""

    def __init__(self, price: float = 1234.56) -> None:
        self.price = price
        self.calls: list[dict[str, Any]] = []

    def __call__(self, features: dict[str, Any]) -> float:
        self.calls.append(features)
        return self.price


@pytest.fixture()
def predictor() -> RecordingPredictor:
    return RecordingPredictor()


@pytest.fixture()
def client(predictor: RecordingPredictor) -> FlaskClient:
    return create_app(predictor=predictor).test_client()


def test_form_renders_all_nine_fields(client: FlaskClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    for field in FORM_FIELDS:
        assert f'name="{field}"' in html
    # Client-side constraints come from the same bounds the server enforces.
    low, high = NUMERIC_BOUNDS["carat"]
    assert f'min="{low}"' in html
    assert f'max="{high}"' in html
    assert "<option value=\"Ideal\"" in html


def test_valid_submission_calls_the_seam_once_with_coerced_values(
    client: FlaskClient, predictor: RecordingPredictor
) -> None:
    response = client.post("/", data=VALID_FORM)

    assert response.status_code == 200
    assert len(predictor.calls) == 1
    features = predictor.calls[0]
    assert set(features) == set(FORM_FIELDS)
    assert features["carat"] == pytest.approx(0.23)
    assert isinstance(features["depth"], float)
    assert features["cut"] == "Ideal"
    assert "$1,234.56" in response.get_data(as_text=True)


def test_get_never_calls_the_model(client: FlaskClient, predictor: RecordingPredictor) -> None:
    client.get("/")

    assert predictor.calls == []


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("carat", "9", "Must be between 0.1 and 6."),
        ("carat", "abc", "Must be a number."),
        ("depth", "", "Required."),
        ("y", "58.9", "Must be between 0.1 and 15."),
        ("cut", "Superideal", "Must be one of: Fair, Good, Very Good, Premium, Ideal."),
        ("clarity", "", "Required."),
    ],
)
def test_invalid_submissions_never_reach_the_model(
    client: FlaskClient,
    predictor: RecordingPredictor,
    field: str,
    value: str,
    message: str,
) -> None:
    response = client.post("/", data={**VALID_FORM, field: value})

    assert response.status_code == 400
    assert predictor.calls == []
    assert message in response.get_data(as_text=True)


def test_errors_preserve_the_submitted_values(client: FlaskClient) -> None:
    response = client.post("/", data={**VALID_FORM, "carat": "9"})
    html = response.get_data(as_text=True)

    assert 'value="9"' in html
    assert 'value="Ideal" selected' in html
    assert 'value="0.23"' not in html


def test_boundary_values_are_accepted(client: FlaskClient, predictor: RecordingPredictor) -> None:
    for carat in ("0.1", "6"):
        response = client.post("/", data={**VALID_FORM, "carat": carat})
        assert response.status_code == 200

    assert [call["carat"] for call in predictor.calls] == [0.1, 6.0]


def test_validate_form_reports_every_missing_field() -> None:
    _, errors = validate_form({})

    assert set(errors) == set(FORM_FIELDS)


def test_health_endpoint_does_not_touch_the_model(
    client: FlaskClient, predictor: RecordingPredictor
) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}
    assert predictor.calls == []


def test_debug_is_disabled(predictor: RecordingPredictor) -> None:
    app = create_app(predictor=predictor)

    assert app.debug is False
    assert app.config["DEBUG"] is False


def test_default_predictor_is_lazy_and_wired_through_the_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers the real binding path a route test with a stub otherwise skips."""
    app_module.load_predictor.cache_clear()
    loaded: dict[str, object] = {}
    captured: dict[str, Any] = {}

    def fake_load_joblib(path: Any) -> object:
        loaded[str(path)] = object()
        return loaded[str(path)]

    def fake_predict_price(model: Any, preprocessor: Any, features: dict[str, Any]) -> float:
        captured.update(model=model, preprocessor=preprocessor, features=features)
        return 2500.0

    monkeypatch.setattr(app_module, "load_joblib", fake_load_joblib)
    monkeypatch.setattr(app_module, "predict_price", fake_predict_price)

    try:
        client = app_module.create_app().test_client()
        assert loaded == {}  # building the app must not load the artifacts

        response = client.post("/", data=VALID_FORM)

        assert response.status_code == 200
        assert "$2,500.00" in response.get_data(as_text=True)
        assert captured["model"] is loaded["artifacts/model.joblib"]
        assert captured["preprocessor"] is loaded["artifacts/preprocessor.joblib"]
        assert captured["features"]["cut"] == "Ideal"
    finally:
        app_module.load_predictor.cache_clear()
