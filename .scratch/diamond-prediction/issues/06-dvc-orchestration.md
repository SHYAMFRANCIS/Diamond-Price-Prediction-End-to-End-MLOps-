# 06: DVC pipeline orchestration

**What to build:** The full pipeline declared as DVC stages (ingest → transform → train) so that a single `dvc repro` regenerates the trained model and metrics from raw data, with the lock file committed.

**Blocked by:** 02 (ingest stage), 04 (transform stage), 05 (train stage)

**Status:** ready-for-agent

- [ ] dvc.yaml declares ingest, transform, train stages, each invoking the uv-run module entries; params/metrics outs declared where appropriate
- [ ] `uv run dvc repro` runs the full chain end-to-end from raw data on a clean checkout
- [ ] Incremental correctness: `dvc repro` with no changes is a no-op; touching one stage re-runs it and dependents only
- [ ] dvc.lock committed; `dvc pull && dvc repro` documented in the README how-to-run section (or its notes)
- [ ] One conventional commit
