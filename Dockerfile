# Serving image: the Flask app plus the two artifacts it predicts with.
#
# The build context must contain artifacts/model.joblib and
# artifacts/preprocessor.joblib (`uv run dvc pull`, or `dvc repro` to rebuild
# them). CI regenerates them from the public dataset before building, because
# the DVC remote is a local path and cannot serve a GitHub runner.
#
# Only the base dependencies are installed: mlflow/dvc live in the `pipeline`
# group and matplotlib/seaborn in `dev`, so the image carries no training or
# notebook tooling. Nothing at runtime calls `uv run` — that would re-resolve
# dependencies over the network on first request.
FROM python:3.11-slim

# uv from the official image, pinned to the version that produced uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    HOST=0.0.0.0 \
    PORT=5000

WORKDIR /app

# Dependency layer: invalidated only by a lockfile change, not by app edits.
# README.md is required because pyproject declares `readme = "README.md"` and
# the second sync builds/installs the project.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-group pipeline --no-install-project --no-cache

# Application layer.
COPY src ./src
COPY app.py ./
COPY templates ./templates
COPY artifacts/model.joblib artifacts/preprocessor.joblib ./artifacts/
RUN uv sync --frozen --no-dev --no-group pipeline --no-cache

# Run unprivileged; the app only reads its artifacts and template.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD ["/app/.venv/bin/python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '5000'), timeout=2)"]

CMD ["/app/.venv/bin/python", "app.py"]
