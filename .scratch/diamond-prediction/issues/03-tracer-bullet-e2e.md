# 03: Tracer bullet — end-to-end prediction on a sample

**What to build:** The thinnest complete vertical slice proving the architecture: take a small sample of raw data, run a minimal transformation through the transform seam, train a throwaway model through the train seam, and produce a price in dollars for a raw feature dict through the predict seam — all with tests written first at those seams.

**Blocked by:** 01 (uv skeleton), 02 (data available)

**Status:** ready-for-agent

- [ ] Transform seam function exists: raw DataFrame → feature matrix (+ minimal fitted preprocessor), unit-tested on a sample slice
- [ ] Train seam function exists: transformed sample → model + metrics dict with expected keys, smoke-tested on ≤200 rows
- [ ] Predict seam function exists: raw feature dict → positive price in dollar units (log-inverse applied), tested
- [ ] One script/command demonstrates the full path sample-raw-data → predicted price
- [ ] Tests were written red-green (/tdd) before each seam's implementation
- [ ] `uv run ruff check . && uv run pytest` green; one conventional commit
