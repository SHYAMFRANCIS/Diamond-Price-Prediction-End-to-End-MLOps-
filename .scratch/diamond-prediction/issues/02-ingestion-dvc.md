# 02: Data ingestion + DVC versioning

**What to build:** An ingestion stage that fetches the UCI diamonds dataset into the raw-data location, validates row/column counts, and is versioned with DVC using a local remote — reproducible by anyone with a fresh clone via `dvc pull`.

**Blocked by:** 01 (uv skeleton)

**Status:** ready-for-agent

- [ ] Ingestion stage downloads UCI diamonds CSV (no Kaggle account) and logs row count (~54,940) and column count (9 + target), executable via `uv run python -m` entry
- [ ] DVC initialized; raw dataset tracked by DVC; local remote configured and `dvc push` succeeds
- [ ] `dvc.lock` and `dvc.yaml` committed (ingest stage present); large data files absent from git
- [ ] Re-running ingestion is idempotent (same data → no spurious changes)
- [ ] One conventional commit
