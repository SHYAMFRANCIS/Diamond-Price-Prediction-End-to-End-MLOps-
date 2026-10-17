# 10: CI/CD workflows

**What to build:** GitHub Actions workflows: CI running ruff, pytest, and a docker build on every push/PR, and CD pushing the image to Docker Hub on merges to main — so regressions never reach main and releases are automated.

**Blocked by:** 09 (docker build exists to be built in CI)

**Status:** ready-for-agent

- [ ] CI workflow: on push/PR — uv setup, `uv run ruff check .`, `uv run pytest`, `docker build`; all jobs pass locally-verifiable steps (lint, tests, build)
- [ ] CD workflow: on push to main — build and push shyamfrancis/diamond-app using secrets.DOCKERHUB_USERNAME/TOKEN; referenced but not committed secrets
- [ ] Workflows pin action versions; Python version sourced from the uv pin (3.11), not duplicated drift
- [ ] CI badge placeholder noted for the README ticket
- [ ] Honest note recorded: workflows cannot be fully verified without GitHub/Docker Hub credentials (human step documented)
- [ ] One conventional commit
