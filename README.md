# Diamond Price Prediction

End-to-end MLOps project: DVC-versioned data, a staged training pipeline, and
experiment tracking in a local MLflow instance — all tooling through
[uv](https://docs.astral.sh/uv/) on pinned Python 3.11.

**Dataset:** ggplot2 `diamonds` (53,940 rows; 9 features — carat, cut, color,
clarity, depth, table, x, y, z — plus the `price` target), fetched from the
seaborn-data mirror by the ingestion stage.

## Pipeline stages

| Stage | Command | Writes |
|---|---|---|
| ingest | `uv run python -m diamond_price_prediction.components.data_ingestion` | `data/raw/diamonds.csv` (DVC-tracked) |
| transform | `uv run python -m diamond_price_prediction.pipeline.transform` | `data/processed/*.csv`, `artifacts/preprocessor.joblib` |
| train | `uv run python -m diamond_price_prediction.pipeline.train` | `artifacts/model.joblib`, `artifacts/metrics.json`, MLflow runs |

The transform stage fits the preprocessor (median imputation + standard scaling
of numerics, ordinal grade codes passed through) on **training rows only**, and
training and prediction consume that identical fitted object.

## Reproduce from a fresh clone

```bash
uv sync                      # deps, pinned Python 3.11
uv run dvc repro             # ingest downloads the public CSV, then runs the pipeline
uv run dvc pull              # optional; only works with the author's local DVC remote
uv run dvc metrics show      # measured metrics from artifacts/metrics.json
uv run dvc params show       # the params.yaml values the run used
```

`dvc repro` is incremental: with nothing changed it is a no-op, and touching a
stage re-runs it plus its dependents only. Tunables live in `params.yaml`
(split sizes, CV folds, model hyperparameters) and are declared as DVC `params`
deps, so editing one re-runs exactly the stages that read it.

## Experiment tracking (MLflow)

Runs are recorded in a local SQLite backend (`mlruns.db`) with artifacts under
`./mlruns` — no accounts, no cloud. Compare candidates in the UI:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlruns --port 5001
```

Then open <http://127.0.0.1:5001>. (Port map: MLflow owns **5001**, the Flask app
takes 5000.)

## Prediction app (Flask)

`app.py` serves a form with the nine raw diamond features on port 5000. The
route validates input against the bounds recorded in `notebooks/01_eda.ipynb`,
then calls the predict seam with the persisted preprocessor and trained model —
the route never re-implements preprocessing, and prices are returned in dollars
via `expm1`.

```bash
uv run python app.py          # http://127.0.0.1:5000
curl -s http://127.0.0.1:5000/healthz
```

Empty or implausible submissions are rejected before they reach the model
(client-side constraints plus server-side validation with a `400` response).
Requires the pipeline to have produced `artifacts/model.joblib` and
`artifacts/preprocessor.joblib` (`dvc repro` or `dvc pull`).


## Development

```bash
uv run ruff check . && uv run pytest   # lint + tests
uv run python -m diamond_price_prediction.pipeline.demo   # quick end-to-end demo
```

## References

- Dataset: [seaborn `diamonds`](https://github.com/mwaskom/seaborn-data) (the CSV this repo ingests; originally from ggplot2).
- Tool documentation: [uv](https://docs.astral.sh/uv/), [DVC](https://dvc.org/doc), [MLflow](https://mlflow.org/docs/latest/), [Flask](https://flask.palletsprojects.com/), [scikit-learn](https://scikit-learn.org/stable/user_guide.html).
- Inspiration only: [KalyanM45/Diamond-Price-Prediction](https://github.com/KalyanM45/Diamond-Price-Prediction) (GPL-3.0). No code was copied; this is an independent implementation.
