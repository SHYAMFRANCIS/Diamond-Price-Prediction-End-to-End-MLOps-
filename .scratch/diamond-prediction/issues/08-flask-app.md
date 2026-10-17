# 08: Flask prediction app

**What to build:** A Flask web app serving an HTML form with the nine diamond features, validating input, and displaying the predicted price in dollars by going through the predict seam only — never reimplementing preprocessing logic in the route.

**Blocked by:** 05 (best model + persisted preprocessor exist)

**Status:** ready-for-agent

- [ ] Form fields: carat, cut, color, clarity, depth, table, x, y, z — categorical fields use the ordinal grade options
- [ ] Route validates required fields and numeric ranges client- and server-side; empty/invalid input never reaches the model
- [ ] Prediction loads persisted preprocessor + best model through the predict seam; displayed price in dollar units
- [ ] `uv run python app.py` serves on port 5000; prediction-pipeline test covers a realistic dict end-to-end
- [ ] `uv run flask`/app is not started with debug in any committed configuration
- [ ] ruff+pytest green; one conventional commit
