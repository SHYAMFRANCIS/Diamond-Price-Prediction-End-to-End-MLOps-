# 12: README + release polish

**What to build:** A portfolio-ready public release: README with architecture diagram, dataset description, measured metrics table, screenshots, and exact run instructions; repo state files (plan checkboxes, AGENTS.md status) reconciled with reality; all secrets scrubbed.

**Blocked by:** 05 (measured metrics), 06 (reproducible pipeline), 09 (runnable image)

**Status:** ready-for-agent

- [ ] README: intro, mermaid architecture diagram, UCI dataset link, metrics table with measured R²/RMSE and row count from the MLflow run (zero placeholders), how-to-run for uv/dvc/docker/mlflow, tech list, references section citing any followed guides
- [ ] No invented numbers anywhere: every metric traces to the MLflow run from ticket 05
- [ ] build_plan_diamond.md milestone checkboxes ticked for completed milestones; appendix note that Kaggle was replaced by UCI ("9 features" wording enforced — no "10 features" claims survive)
- [ ] AGENTS.md State section updated: repo is no longer pre-implementation; commands listed as verified
- [ ] Scrub check: no .env, keys, mlruns.db, or data files committed; license (MIT) added
- [ ] Measured numbers handed to the user for the out-of-repo resume edit (M10)
- [ ] One conventional commit
