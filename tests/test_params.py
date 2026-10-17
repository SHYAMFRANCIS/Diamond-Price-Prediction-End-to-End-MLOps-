import pytest

from diamond_price_prediction.pipeline.train import candidate_models
from diamond_price_prediction.utils.params import load_params


def test_params_yaml_exposes_the_declared_sections() -> None:
    params = load_params()
    assert {"split", "train", "models"} <= set(params)
    assert params["split"]["test_size"] == pytest.approx(0.2)
    assert params["split"]["random_state"] == 42
    assert params["train"]["cv_folds"] == 5
    assert set(params["models"]) <= {
        "Ridge",
        "Lasso",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
    }


def test_missing_params_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing params file"):
        load_params(tmp_path / "nope.yaml")


def test_non_mapping_params_raise(tmp_path) -> None:
    path = tmp_path / "params.yaml"
    path.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="mapping"):
        load_params(path)


def test_model_overrides_replace_defaults_without_losing_the_rest() -> None:
    models = candidate_models(overrides={"RandomForestRegressor": {"n_estimators": 7}})

    assert models["RandomForestRegressor"].n_estimators == 7
    # untouched hyperparameters keep their code default
    assert models["RandomForestRegressor"].min_samples_leaf == 5
    # random_state is applied after overrides, never lost
    assert models["RandomForestRegressor"].random_state == 42


def test_unknown_model_in_params_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model in params"):
        candidate_models(overrides={"XGBoost": {"n_estimators": 10}})
