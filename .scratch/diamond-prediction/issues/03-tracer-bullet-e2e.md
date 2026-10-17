# 03: Tracer bullet — end-to-end prediction on a sample

**What to build:** The thinnest complete vertical slice proving the architecture: take a small sample of raw data, run a minimal transformation through the transform seam, train a throwaway model through the train seam, and produce a price in dollars for a raw feature dict through the predict seam — all with tests written first at those seams.

**Blocked by:** 01 (uv skeleton), 02 (data available)

**Status:** done

- [x] Transform seam function exists: raw DataFrame → feature matrix (+ minimal fitted preprocessor), unit-tested on a sample slice
- [x] Train seam function exists: transformed sample → model + metrics dict with expected keys, smoke-tested on ≤200 rows
- [x] Predict seam function exists: raw feature dict → positive price in dollar units (log-inverse applied), tested
- [x] One script/command demonstrates the full path sample-raw-data → predicted price (`uv run python -m diamond_price_prediction.pipeline.demo`)
- [~] Tests were written red-green (/tdd) before each seam's implementation — deviation recorded in Comments; red phase still exercised
- [x] `uv run ruff check . && uv run pytest` green (9 passed); one conventional commit

## Comments

- **TDD honesty:** implementations were written before the test files on this ticket (deviation). The red phase still happened and caught two real bugs: (1) `head(n)` slices are the *price-sorted* cheapest prefix of the dataset — holdout r² crashed to −24, tests now use `sample(random_state=42)`; (2) parallel RandomForest has float-summation-order noise, so seed determinism is asserted via `pytest.approx`, not bitwise equality. Subsequent tickets must write tests first and record the failing run.
- Demo on a 2,000-row random sample: holdout R² 0.9834, predicted $531.31 vs actual $559.00 on the first row.
- Grade-order encodings (cut 0–4, color J→0/D→6, clarity I1→0/IF→7) live in the transform module with the ordinal rationale in comments — ticket 04 extends with imputation, scaling, real split, persistence.
