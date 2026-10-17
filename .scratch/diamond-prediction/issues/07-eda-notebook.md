# 07: EDA notebook

**What to build:** A narrative EDA notebook that analyses the UCI diamonds data — distributions, correlations, category counts, missing/duplicate check, outlier scan — and records the design decisions it justifies (especially the log-target choice on the right-skewed price).

**Blocked by:** 02 (data available; runs independently of 03–05)

**Status:** ready-for-agent

- [ ] Notebook covers: price distribution (right-skew evidence → log-target decision stated), feature correlations, cut/color/clarity counts, missing/duplicate check, x/y/z dimension outlier scan
- [ ] Decisions documented in markdown cells with the reasoning, using project vocabulary (transform seam, ordinal grade order, log target)
- [ ] Notebook executes cleanly top-to-bottom via uv against the DVC-tracked data
- [ ] One conventional commit
