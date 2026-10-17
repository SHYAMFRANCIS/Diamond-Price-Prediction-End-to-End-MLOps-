# 09: Docker image

**What to build:** A containerized app: python:3.11-slim image with dependencies installed via uv and the preprocessor/model artifacts baked in, so that `docker run -p 5000:5000` serves a working predictor on a machine with only Docker.

**Blocked by:** 08 (Flask app to containerize)

**Status:** ready-for-agent

- [ ] Dockerfile: python:3.11-slim base, uv-managed dependency install (uv.lock honored), app code + artifacts included, port 5000 exposed, single process started via python entry
- [ ] .dockerignore excludes data/, mlruns/, .venv/, .git, tests artifacts as appropriate — image stays minimal
- [ ] `docker build -t shyamfrancis/diamond-app:latest .` succeeds; `docker run -p 5000:5000` returns a working prediction in the browser/curl
- [ ] Image does not run as root (non-root user configured)
- [ ] One conventional commit
