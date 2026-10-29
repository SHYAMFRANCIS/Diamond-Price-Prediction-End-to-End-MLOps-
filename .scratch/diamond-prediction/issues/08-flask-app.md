# 08: Flask prediction app

**What to build:** A Flask web app serving an HTML form with the nine diamond features, validating input, and displaying the predicted price in dollars by going through the predict seam only — never reimplementing preprocessing logic in the route.

**Blocked by:** 05 (best model + persisted preprocessor exist)

**Status:** done

- [x] Form fields: carat, cut, color, clarity, depth, table, x, y, z — categorical fields use the ordinal grade options
- [x] Route validates required fields and numeric ranges client- and server-side; empty/invalid input never reaches the model
- [x] Prediction loads persisted preprocessor + best model through the predict seam; displayed price in dollar units
- [x] `uv run python app.py` serves on port 5000; prediction-pipeline test covers a realistic dict end-to-end
- [x] `uv run flask`/app is not started with debug in any committed configuration
- [x] ruff+pytest green; one conventional commit

## Comments

- **Route contract:** `GET /` renders an empty form. `POST /` validates every field, and on failure returns **400** with per-field errors and the submitted values preserved — the predictor is not called. On success it calls the predictor exactly once and renders the price as `$1,234.56`. `GET /healthz` returns `{"status":"ok"}` for container/CI probes and never loads the model.
- **Bounds** (from `notebooks/01_eda.ipynb` §5, dataset-supported with headroom): carat 0.1–6, depth 30–80 %, table 40–100 %, x/y 0.1–15 mm, z 0.1–10 mm; grades must be one of the transform seam's ordinal lists. The 0.1 mm floor rejects the raw file's zero dimensions as the data-entry errors they are. The notebook prose was updated to match. Both `min`/`max`/`step`/`required` attributes (client side) and `validate_form` (server side) read the same `NUMERIC_BOUNDS`/`CATEGORICAL_GRADES` constants, so they cannot drift.
- **No preprocessing in the route:** `create_app` binds a predictor that calls `predict_price(model, preprocessor, features)`; the template only renders values. Artifacts load lazily via `lru_cache`, so importing `app` (tests, `flask --app`) neither needs nor loads the 60 MB model. The template's grade `<select>` options come from `CATEGORICAL_GRADES`; no duplicated grade lists.
- **Bug found by the live run, fixed with a regression test:** the default predictor stored the `lru_cache`-wrapped `load_predictor` function itself, so the first valid POST called it with the features dict and raised `TypeError: unhashable type: 'dict'` (500). Fixed with `_artifact_predictor`, which calls `load_predictor()`. `test_default_predictor_is_lazy_and_wired_through_the_seam` monkeypatches `load_joblib`/`predict_price` and would have caught it; the stub-predictor route tests could not, since they bypass artifact loading.
- **Debug:** never enabled. `__main__` passes `debug=False`; `test_debug_is_disabled` asserts `app.debug is False`.
- **Test import seam:** `pytest` gained `pythonpath = ["."]` because `app.py` lives at the repo root, outside the installed `diamond_price_prediction` package.
- **Live verification (real artifacts, 2026-10-29):** `GET /healthz` → 200 `{"status":"ok"}`; `GET /` → 200 with nine fields; valid POST (0.23 ct Ideal E SI2, real price $326) → 200 `$450.68`; `carat=99` → 400 `Must be between 0.1 and 6.`; no debug warning other than Flask's development-server notice. `uv run ruff check .` clean; `uv run pytest` → 40 passed.
