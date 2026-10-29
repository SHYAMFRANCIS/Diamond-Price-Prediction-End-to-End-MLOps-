# 07: EDA notebook

**What to build:** A narrative EDA notebook that analyses the UCI diamonds data — distributions, correlations, category counts, missing/duplicate check, outlier scan — and records the design decisions it justifies (especially the log-target choice on the right-skewed price).

**Blocked by:** 02 (data available; runs independently of 03–05)

**Status:** done

- [x] Notebook covers: price distribution (right-skew evidence → log-target decision stated), feature correlations, cut/color/clarity counts, missing/duplicate check, x/y/z dimension outlier scan
- [x] Decisions documented in markdown cells with the reasoning, using project vocabulary (transform seam, ordinal grade order, log target)
- [x] Notebook executes cleanly top-to-bottom via uv against the DVC-tracked data
- [x] One conventional commit

## Comments

- **Notebook:** `notebooks/01_eda.ipynb` (18 cells, executed in place, outputs committed). Generated with `nbformat` then run with
  `uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb`; executed clean twice. Re-run after any pipeline change to refresh its outputs.
- **Dev-only tooling:** `uv add --dev ipykernel nbconvert` — the runtime dependency set, `dvc.yaml`, and the future Docker image are untouched. Ruff lints notebook code cells (`ruff check .` passes).
- **Dataset wording:** this ticket says "UCI diamonds"; the actual source is the ggplot2 `diamonds` CSV via the seaborn mirror, per the PRD decision (the UCI site serves no raw-file endpoint). The notebook cites the file path, not UCI.
- **Key measured facts recorded in the notebook:** 0 nulls; 146 exact duplicate rows (kept — documented as a split-leakage caveat, not silently dropped); price skew 1.62 raw → 0.12 after `log1p`; `carat`–price correlation 0.922; 20 rows with a zero dimension and one `y = 58.90` error kept for training; form bounds (carat 0.1–6, depth 30–80, table 40–100, x/y 0–15, z 0–10) derived here for ticket 08.
- **Block-sorted input (new finding):** the raw file is *not* globally price-sorted. 99.70% of adjacent pairs ascend, but ascending runs reset 163 times at ~330-row intervals (first at row 390); mean price by tenth of the file is `[2958, 3962, 5109, 7139, 11565, 2890, 849, 1092, 1576, 2189]`. Any contiguous split is therefore badly biased, which is why `split_data` and CV both shuffle. The "price-sorted" shorthand in the `transform.py`/`train.py` docstrings was corrected to "block-sorted"; `dvc repro` then re-ran transform+train with identical results (model artifact md5 unchanged; `metrics.json` churn is float last-digit noise + new MLflow run IDs from the retrain).
- **Grade confound recorded:** median price is not monotone in cut (`Fair` $3,282 vs `Ideal` $1,810) because median carat is 1.00 vs 0.54 — ordinal encoding assumes grade order, not price order. Documented as the intended interview talking point.
- **Verified:** `uv run ruff check .` clean; `uv run pytest` → 25 passed; `uv run dvc status` → "Data and pipelines are up to date"; `uv run dvc push` → up to date.
