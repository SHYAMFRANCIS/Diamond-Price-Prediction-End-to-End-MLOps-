# 04: Full data transformation

**What to build:** The production transformation stage: grade-ordered ordinal encoding of cut/color/clarity (rationale in comments), median imputation, standard scaling, log1p target transformation, deterministic 80/20 train/test split, and a preprocessor persisted as a single artifact consumed identically by training and prediction.

**Blocked by:** 03 (seams exist and are tested)

**Status:** ready-for-agent

- [ ] Ordinal mappings encode the real grade order (e.g. Fair < Good < Very Good < Premium < Ideal for cut), each mapping unit-tested with expected integers
- [ ] Imputation uses median; scaling uses StandardScaler; column coverage asserted (no column silently dropped or leaked)
- [ ] Target log1p-transformed; predict seam inverts with expm1 — dollar-unit assertion still passes
- [ ] Fixed random_state split, 80/20, stratification not required; shapes asserted
- [ ] Preprocessor + split artifacts persisted and reloadable; round-trip test
- [ ] `/tdd` red-green at the transform seam; ruff+pytest green; one conventional commit
