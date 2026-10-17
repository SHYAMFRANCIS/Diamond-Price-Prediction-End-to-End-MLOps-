# 04: Full data transformation

**What to build:** The production transformation stage: grade-ordered ordinal encoding of cut/color/clarity (rationale in comments), median imputation, standard scaling, log1p target transformation, deterministic 80/20 train/test split, and a preprocessor persisted as a single artifact consumed identically by training and prediction.

**Blocked by:** 03 (seams exist and are tested)

**Status:** done

- [x] Ordinal mappings encode the real grade order (e.g. Fair < Good < Very Good < Premium < Ideal for cut), each mapping unit-tested with expected integers
- [x] Imputation uses median; scaling uses StandardScaler; column coverage asserted (no column silently dropped or leaked)
- [x] Target log1p-transformed; predict seam inverts with expm1 — dollar-unit assertion still passes
- [x] Fixed random_state split, 80/20, stratification not required; shapes asserted
- [x] Preprocessor + split artifacts persisted and reloadable; round-trip test
- [x] `/tdd` red-green at the transform seam; ruff+pytest green; one conventional commit

## Comments

- Delivered in commit `bc76c61` — implemented as `pipeline/transform.py` (plan said `data_transformation.py`; executable layout wins).
- `ColumnTransformer` = numeric pipeline (median imputer + StandardScaler) + ordinal grades passthrough; fitted on **train rows only** (no holdout leakage — asserted in `test_preprocessor_fits_on_train_rows_only`).
- Split is `train_test_split(shuffle=True, random_state=42)` — shuffling matters because the raw CSV is price-sorted.
- Stage entry `python -m diamond_price_prediction.pipeline.transform` writes `data/processed/{x,y}_{train,holdout}.csv` + `artifacts/preprocessor.joblib` for the train stage to consume (sets up ticket 06/DVC wiring).
- Predict seam signature changed to `predict_price(model, preprocessor, features)` — training/serving share the same fitted preprocessor.
- Added explicit `joblib` dependency (`uv add joblib`).
