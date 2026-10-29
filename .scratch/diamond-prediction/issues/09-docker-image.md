# 09: Docker image

**What to build:** A containerized app: python:3.11-slim image with dependencies installed via uv and the preprocessor/model artifacts baked in, so that `docker run -p 5000:5000` serves a working predictor on a machine with only Docker.

**Blocked by:** 08 (Flask app to containerize)

**Status:** ready-for-human — image files complete; `docker build`/`docker run` cannot be executed by the agent (user is not in the `docker` group)

- [x] Dockerfile: python:3.11-slim base, uv-managed dependency install (uv.lock honored), app code + artifacts included, port 5000 exposed, single process started via python entry
- [x] .dockerignore excludes data/, mlruns/, .venv/, .git, tests artifacts as appropriate — image stays minimal
- [ ] `docker build -t shyamfrancis/diamond-app:latest .` succeeds; `docker run -p 5000:5000` returns a working prediction in the browser/curl — **pending human step below**
- [x] Image does not run as root (non-root user configured)
- [x] One conventional commit

## Comments

- **Dependency split:** `pyproject.toml` now separates serving runtime from tooling. `dependencies` = flask, joblib, numpy, pandas, pyyaml, scikit-learn; `pipeline` group = dvc, mlflow; `dev` group = ipykernel, matplotlib, nbconvert, pytest, ruff, seaborn; `[tool.uv] default-groups = ["pipeline", "dev"]` keeps `uv run`/`uv sync` behaviour unchanged locally and in CI.
  - Why: nothing in `app.py` imports mlflow, but mlflow pulls in **pyarrow (152 MB installed)** and mlflow itself is 62 MB; matplotlib (30 MB) and seaborn are notebook-only. The serving install is **252 MB** versus **871 MB** for the full venv.
  - Docker installs with `uv sync --frozen --no-dev --no-group pipeline`, so the image carries no training/notebook tooling and never re-resolves dependencies.
- **Dockerfile shape:** uv copied from the pinned `ghcr.io/astral-sh/uv:0.12.23` image (matches the uv that wrote `uv.lock`); dependencies installed in a layer keyed only by `pyproject.toml`/`uv.lock`; source, template, and `artifacts/{model,preprocessor}.joblib` copied afterwards; `uv --no-cache` so no package cache ships in the image; `USER appuser` (UID 10001); `HOST=0.0.0.0`, `PORT=5000`; `HEALTHCHECK` hits `/healthz`; `CMD ["/app/.venv/bin/python", "app.py"]` (never `uv run`, which would hit the network on start).
- **Proxy verification (the Python layer, not the container):** an isolated environment built with
  `UV_PROJECT_ENVIRONMENT=/tmp/opencode/serve-venv uv sync --frozen --no-dev --no-group pipeline`
  produced a 252 MB venv where `import mlflow` correctly fails, and `.venv/bin/python app.py` served `/healthz` → 200 and the realistic POST → 200 **$450.68** (identical to the full-dependency run). This proves the serving dependency set is sufficient and the image needs no dev/pipeline groups.
- **Build context requirement:** `artifacts/*.joblib` must exist at build time (`dvc pull` or `dvc repro`). They are gitignored and DVC-tracked; CI regenerates them before building because the DVC remote is a local path rather than a URL.
- **Not verified (honest):** `docker build` and `docker run` have not been executed — the Docker daemon socket is root:docker and this user is not a member (`sudo` requires a password). No image size or container run is claimed from this machine.

### Human verification step

```bash
sudo usermod -aG docker $USER    # then log out and back in, restart OpenCode
docker build -t shyamfrancis/diamond-app:latest .
docker run --rm -d --name diamond-app -p 5000:5000 shyamfrancis/diamond-app:latest

curl -s http://127.0.0.1:5000/healthz
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:5000/ \
  --data 'carat=0.23&cut=Ideal&color=E&clarity=SI2&depth=61.5&table=55&x=3.95&y=3.98&z=2.43'
docker inspect --format '{{.State.Health.Status}}' diamond-app
docker exec diamond-app id -u                 # must be 10001, not 0
docker image ls shyamfrancis/diamond-app
docker rm -f diamond-app
```

Expected: health `{"status":"ok"}`, POST `200`, health status `healthy`, UID `10001`. Append the observed output here and flip the status to `done`.
