# 06: DVC pipeline orchestration

**What to build:** The full pipeline declared as DVC stages (ingest → transform → train) so that a single `dvc repro` regenerates the trained model and metrics from raw data, with the lock file committed.

**Blocked by:** 02 (ingest stage), 04 (transform stage), 05 (train stage)

**Status:** done

- [x] dvc.yaml declares ingest, transform, train stages, each invoking the uv-run module entries; params/metrics outs declared where appropriate
- [x] `uv run dvc repro` runs the full chain end-to-end from raw data
- [x] Incremental correctness: `dvc repro` with no changes is a no-op; touching one stage re-runs it and dependents only
- [x] dvc.lock committed; `dvc pull && dvc repro` documented in the README how-to-run section
- [x] One conventional commit — this ticket's single (amended) commit, which also carries the fresh-clone evidence below

## Comments

- **Graph:** `ingest` → `transform` → `train`. Code (`src/diamond_price_prediction`, dir deps) and `params.yaml` sections are deps; `data/processed/*` + `artifacts/preprocessor.joblib` / `model.joblib` are outs; `artifacts/metrics.json` is a DVC metric.
- **`metrics: cache: false` was required:** DVC caches metrics/params outputs by default, which collides with Git ("output ... is already tracked by SCM" on first `dvc repro`). `cache: false` keeps the small metrics file Git-committed (readable evidence) while `dvc metrics show` still works.
- **`.dvcignore`:** DVC does *not* read `.gitignore`, so `__pycache__/` inside the `src/` dir deps would churn and make `dvc repro` never report "up to date". Added patterns with a comment explaining why.
- **`params.yaml` is real, not decorative:** `split.*` feeds `split_data`, `train.*` feeds `cv_folds`/`random_state`, `models.*` are `set_params` overrides on the candidate estimators (unknown model name → `ValueError`). Tests cover parsing, override semantics, and end-to-end override flow into the MLflow-logged hyperparameters.
- **Verified:** first `dvc repro` ran all 3 stages (identical metrics, model registered v2); second run → "Data and pipelines are up to date"; appending a comment to `pipeline/transform.py` re-ran `transform` + `train` while `ingest` was skipped; a later run hit DVC's run-cache ("stage is cached — skipping run, checking out outputs") because the deterministic outputs were already produced by a stage with the same hash. `dvc push` → 6 files to the `~/.dvc-remote` local remote.
- **MLflow store deliberately not a DVC output:** `mlruns/` + `mlruns.db` are an experiment log (with its own history), not a reproducible pipeline artifact. Noted in `dvc.yaml` comments so the omission reads as a decision, not an oversight.
- **Lesson recorded:** reverted a test marker with `git checkout -- <file>` on a file that had *uncommitted* ticket changes, wiping them — re-applied from the diff. Reverting markers must use a saved copy, not `git checkout`.

## Fresh-clone acceptance (2026-10-18, run against the ticket-06 commit)

`git clone` → `/tmp/opencode/diamond-clone` → `uv run dvc pull data/raw/diamonds.csv` (159 pkgs sync in 369 ms from uv cache, 1 file fetched) → `uv run dvc repro`:

- `ingest` skipped (raw data present), `transform` and `train` both ran from scratch
- regenerated metrics identical to the canonical run: cv_rmse 0.09372, holdout R² 0.99222, RMSE $543.38833, n_train 43152 / n_holdout 10788
- `artifacts/` rebuilt (model.joblib 62.6 MB, preprocessor.joblib, metrics.json); `dvc status` → "Data and pipelines are up to date"

Only difference: the clone's `metrics.json` carries *its own* MLflow run IDs (each `dvc repro` trains and logs 5 new runs — expected, and why `mlruns` is an experiment log rather than a DVC output).
