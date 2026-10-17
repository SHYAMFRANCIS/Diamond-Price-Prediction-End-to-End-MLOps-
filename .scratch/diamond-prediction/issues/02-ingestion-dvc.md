# 02: Data ingestion + DVC versioning

**What to build:** An ingestion stage that fetches the UCI diamonds dataset into the raw-data location, validates row/column counts, and is versioned with DVC using a local remote — reproducible by anyone with a fresh clone via `dvc pull`.

**Blocked by:** 01 (uv skeleton)

**Status:** done

- [x] Ingestion stage downloads the diamonds dataset (no account needed) and logs row count (53,940) and column count (9 features + target), executable via `uv run python -m` entry
- [x] DVC initialized; raw dataset tracked by DVC; local remote configured and `dvc push` succeeds
- [x] `dvc.lock` and `dvc.yaml` committed (ingest stage present); large data files absent from git
- [x] Re-running ingestion is idempotent (same data → no spurious changes)
- [x] One conventional commit

## Comments

- **Dataset source swapped (honesty note):** the plan's UCI fallback has no raw file endpoint — archive.ics.uci.edu is a JS SPA (all candidate URLs 404). Using the seaborn-data mirror of the ggplot2 `diamonds` dataset instead: same canonical 53,940-row, 9-feature data the fallback pointed at, stable raw-CSV URL, no account. README must cite ggplot2/seaborn-data as the source, not UCI.
- Ticket originally said "~54,940" rows — actual count is 53,940; ingestion validates the exact number and fails loud on drift.
- DVC default remote: `/home/francis/.dvc-remote` (machine-local, per plan). `dvc repro` run twice: second run is a no-op ("Data and pipelines are up to date"); `dvc push` pushed 1 file.
