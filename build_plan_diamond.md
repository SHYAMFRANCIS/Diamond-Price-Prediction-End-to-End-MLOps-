# Build Plan — Diamond Price Prediction (End-to-End MLOps)

**Repo:** `~/code/diamond-price-prediction` → `github.com/SHYAMFRANCIS/diamond-price-prediction`
**Companion plan:** `build_plan_powerbi.md` (E-Commerce Power BI dashboard)
**Estimated effort:** ~2 weekends, part-time (milestones reorderable)
**Reference only (do not copy code):** `github.com/KalyanM45/Diamond-Price-Prediction` (GPL-3.0 — clean-room rebuild keeps your repo license-clean and interview-defensible)

---

## 1. Goal & Exit Criteria

Build a truthful, interview-ready, end-to-end ML project such that:

- [ ] Every line of the repo is yours — you can explain any file in an interview ("talk through it in detail")
- [ ] `docker run -p 5000:5000 <image>` serves a working prediction form
- [ ] `dvc repro` reproduces the full pipeline (ingest → transform → train) from raw data
- [ ] MLflow UI shows experiment comparison; best model registered
- [ ] CI green on GitHub (ruff + pytest + docker build); image pushed to Docker Hub
- [ ] **Resume placeholders filled from your measured results:**
  - `[R²: ___]` (Diamond project)
  - dataset row count added as a metric (e.g., "trained on 27,000+ samples")
- [ ] Repo public with a polished README; resume bullet claims verified against reality

## 2. Decisions (settled)

| Decision | Choice | Rationale |
|---|---|---|
| Strategy | Clean-room rebuild | GPL-3.0 avoidance + interview defensibility |
| Location | `~/code/diamond-price-prediction` | Matches existing `~/code` convention |
| Repo visibility | Private until polished, then public | No half-finished public work |
| Dataset | Kaggle Playground S3e8 (~27k rows, 10 cols incl. `id`) | Exact resume match ("10 features"); free account |
| Fallback dataset | UCI Diamonds (54k rows, 9 features) | If Kaggle unavailable → change resume to "9 features" |
| Python | **uv** + pinned Python 3.11 | System 3.14 too new for MLflow/sklearn wheels |
| Experiment tracking | Local MLflow + SQLite backend, artifacts in `./mlruns` | Zero accounts; demo-able UI; no leaked creds |
| Data versioning | DVC with `dvc.yaml` stages + local remote (`~/.dvc-remote`) | `dvc repro` is the real value; local remote avoids cloud setup |
| Serving | Flask app + HTML template form | Matches resume bullet |
| Deployment | Docker image → Docker Hub (`shyamfrancis/diamond-app`) | Resume says "containerized", not cloud-hosted |
| Lint/test | ruff + pytest | Fast, standard |
| CI/CD | GitHub Actions: lint+test+docker build on PR; image push to Docker Hub on main | Real CI/CD keyword, verifiable |

## 3. Milestones

### M0 — Environment & skeleton (h)
- Install `uv` (single binary to `~/.local/bin`)
- `uv init` in `~/code/diamond-price-prediction`, pin `requires-python = ">=3.11,<3.13"`
- Deps: `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `flask`, `mlflow`, `dvc`, `pytest`, `ruff`
- Create folder skeleton (`src/diamond_price_prediction/{components,pipeline,utils}`, `data/`, `tests/`, `notebooks/`, `templates/`)
- `git init`, `.gitignore` (data/, mlruns/, .venv/, __pycache__), first commit
- **Done when:** `uv run python -c "import sklearn, mlflow, dvc"` works

### M1 — Data ingestion (h)
- Kaggle account + API token (`~/.kaggle/kaggle.json`); download S3e8 `train.csv`
- `data_ingestion.py`: copy raw CSV to `data/raw/`, log row/column counts
- `dvc init`, `dvc add data/raw/train.csv`, local remote configured, first `dvc push`
- **Done when:** raw data tracked by DVC; ingestion logs row count (~27k)

### M2 — EDA notebook (1–2h) — ✅ done (ticket 07)
- [x] `notebooks/01_eda.ipynb`: distributions (price is right-skewed → log-target decision), correlations, category counts (cut/color/clarity), missing/duplicate check, outlier scan (x/y/z dims)
- [x] Document decisions in notebook markdown (this is interview ammo)
- [x] **Done when:** notebook tells the story; target transform decision recorded — executed top-to-bottom via `uv run jupyter nbconvert --execute`; measured skew 1.62 → 0.12, `carat`–price corr 0.922, 146 duplicate rows kept (documented caveat)

### M3 — Data transformation (1–2h) — ✅ done (ticket 04)
- [x] `data_transformation.py` (implemented as `pipeline/transform.py`):
  - Ordinal encoding of cut/color/clarity (grade-ordered dicts — explain why ordinal, not one-hot, in comments)
  - Numerical imputation (median) + scaling (StandardScaler)
  - Log-transform of price target (revert at prediction time with `expm1`)
  - Train/test split (80/20, fixed random_state)
- [x] Persist preprocessor with `joblib` via `utils`
- [x] **Done when:** transformed DataFrame + saved preprocessor artifact; unit-testable

### M4 — Model training + MLflow (2h) — ✅ done (ticket 05)
- [x] `model_trainer.py` (implemented as `pipeline/train.py`): compare **LinearRegression, Ridge, Lasso, RandomForestRegressor, GradientBoostingRegressor**
- [x] Cross-validated (5-fold) RMSE selection; holdout R²/RMSE reported
- [x] MLflow: local server (`mlflow server --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlruns`), log params/metrics/artifacts per run, `mlflow.sklearn.log_model` for best
- [x] **Done when:** MLflow run comparison visible; best model has logged R², RMSE ← **this is your `[R²: ___]`**
  - **Measured (2026-10-18, `artifacts/metrics.json`, experiment `diamond-price-prediction`):** winner **RandomForestRegressor** — holdout **R² = 0.9922**, RMSE **$543.39** (log RMSE 0.0895), CV RMSE 0.0937 ± 0.0035 over 43,152 train / 10,788 holdout rows; runner-up GradientBoostingRegressor R² = 0.9903; Lasso degenerates to the mean (R² ≈ 0) — good interview talking point. Registered as `diamond-price-model` v1.

### M5 — Pipeline orchestration with DVC (1h) — ✅ done (ticket 06)
- [x] `dvc.yaml` stages: `ingest` → `transform` → `train` (each = `uv run python -m ...` entry); `params:` deps from `params.yaml`, `metrics:` out (`cache: false` keeps metrics.json in Git), `.dvcignore` keeps `__pycache__` out of dir deps
- [x] `dvc repro` runs end-to-end; `dvc.lock` committed; `dvc push` sends outputs to the `~/.dvc-remote` local remote
- [x] **Done when:** fresh clone + `dvc pull && dvc repro` regenerates model + metrics — verified 2026-10-18 in `/tmp/opencode/diamond-clone` (clone → `dvc pull data/raw/diamonds.csv` → `dvc repro` ran transform + train, metrics identical to the canonical run: R² 0.99222, RMSE $543.39, `dvc status` clean)

### M6 — Flask prediction app (1–2h) — ✅ done (ticket 08)
- [x] `prediction_pipeline.py` → the existing predict seam (`pipeline/predict.py`) loads the persisted preprocessor, predicts from a raw feature dict, and inverts the log target with `expm1`; the Flask route binds it rather than re-implementing it
- [x] `app.py` + `templates/index.html`: form fields carat, cut, color, clarity, depth, table, x, y, z → predicted price in dollars; server-side validation (400 + per-field errors) and matching client-side constraints
- [x] **Done when:** `uv run python app.py` serves a working prediction in the browser — verified via curl: valid POST → `$450.68` for the real $326 diamond; invalid input → 400 without touching the model

### M7 — Docker (1h) — ⏳ files done, build pending (ticket 09)
- [x] `Dockerfile`: `python:3.11-slim`, pinned uv install (`--frozen --no-dev --no-group pipeline`), preprocessor/model artifacts baked in, `EXPOSE 5000`, non-root user, `CMD [".venv/bin/python","app.py"]`
- [x] `.dockerignore` keeps data/, mlruns/, .venv/, .git, notebooks/, tests/ out of the image; serving install measured at 252 MB (vs 871 MB full venv)
- [ ] **Done when:** `docker build -t diamond-app . && docker run -p 5000:5000 diamond-app` predicts — blocked on the user joining the `docker` group (socket is root:docker); exact commands recorded in ticket 09

### M8 — Tests + CI/CD (1–2h) — ⏳ files done, unrun on GitHub (ticket 10)
- [x] `tests/`: transformation unit tests (ordinal mapping, shape checks), training smoke test on a small sample, prediction-pipeline test; tests now read a committed 600-row fixture, so they are hermetic (no DVC data, no network)
- [x] `.github/workflows/ci.yml`: ruff check + pytest + artifact regeneration + `docker build` + container smoke test on push/PR
- [x] `.github/workflows/cd.yml`: after CI success on main — build & push to Docker Hub (`secrets.DOCKERHUB_USERNAME/TOKEN`), `latest` + `sha-*` tags
- [ ] **Done when:** green CI badge; image visible on Docker Hub — requires the first push (after the ticket-11 gate) and Docker Hub secrets; workflows are actionlint-clean but have never executed on GitHub

### M9 — README + public release (1h)
- README: project intro, mermaid architecture diagram, dataset link, metrics table (your numbers), MLflow screenshot, dashboard/form screenshot, how-to-run (uv, dvc, docker), tech list
- Remove any `.env`/keys; license choice: MIT
- Flip repo public
- **Done when:** README renders clean; repo is your portfolio piece

### M10 — Resume truth pass (30m)
- Fill `[R²: ___]` in `Shyam_Francis_Resume.tex` + `.md` with measured R²
- Add "trained on N samples" (row count) to the Diamond bullet
- Recompile PDF (`~/.local/bin/tectonic -X compile Shyam_Francis_Resume.tex`), verify 1 page
- Rehearse the explain-every-line checklist (§4)
- **Done when:** resume has zero placeholders from this project

## 4. Honesty Guardrails

- Do **not** copy/paste code from the gallery repo or any tutorial — type it yourself, understand it, cite sources in README "References" if you followed a guide
- Every metric on the resume must come from **your** MLflow run on **your** local reproduction
- If you skip a component (e.g., DVC), remove the claim from the resume — the bullet only lists what runs in your repo
- Be ready to explain: why ordinal encoding, why log target, why your best model wins, what cross-validation does, how DVC differs from git, what MLflow tracks, how the Docker image is structured

## 5. Appendices

### A. Command cheat-sheet
```bash
# env
curl -LsSf https://astral.sh/uv/install.sh | sh
uv init && uv python pin 3.11 && uv add scikit-learn pandas numpy matplotlib seaborn flask mlflow dvc pytest ruff

# data (Kaggle)
kaggle competitions download -c playground-series-s3e8 -p data/raw --unzip

# pipeline
dvc init && dvc add data/raw/train.csv && dvc push
dvc repro

# mlflow
mlflow server --backend-store-uri sqlite:///mlruns.db --default-artifact-root ./mlruns --port 5001
mlflow ui

# app & docker
uv run python app.py
docker build -t shyamfrancis/diamond-app:latest .
docker run -p 5000:5000 shyamfrancis/diamond-app:latest
docker push shyamfrancis/diamond-app:latest

# quality
uv run ruff check . && uv run pytest
```

### B. UCI fallback branch
If Kaggle is blocked: `https://archive.ics.uci.edu/ml/datasets/diamonds` (54k rows, features: carat, cut, color, clarity, depth, table, x, y, z → 9 features). **Required follow-up:** edit resume "10 features" → "9 features" in both `.tex` and `.md`.

### C. Risks
| Risk | Mitigation |
|---|---|
| MLflow wheel issues on new Python | uv pins 3.11 — do not upgrade mid-project |
| Docker Hub rate limits on free plan | One image push per main merge is fine |
| Time overrun | M8 CI/CD can slip after M9; everything else is resume-critical |
