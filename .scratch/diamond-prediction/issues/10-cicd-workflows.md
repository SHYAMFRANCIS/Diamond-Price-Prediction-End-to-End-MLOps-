# 10: CI/CD workflows

**What to build:** GitHub Actions workflows: CI running ruff, pytest, and a docker build on every push/PR, and CD pushing the image to Docker Hub on merges to main — so regressions never reach main and releases are automated.

**Blocked by:** 09 (docker build exists to be built in CI)

**Status:** done (workflows authored and statically validated; first real run happens on the first push — see Comments)

- [x] CI workflow: on push/PR — uv setup, `uv run ruff check .`, `uv run pytest`, `docker build`; all jobs pass locally-verifiable steps (lint, tests, build)
- [x] CD workflow: on push to main — build and push shyamfrancis/diamond-app using secrets.DOCKERHUB_USERNAME/TOKEN; referenced but not committed secrets
- [x] Workflows pin action versions; Python version sourced from the uv pin (3.11), not duplicated drift
- [x] CI badge placeholder noted for the README ticket
- [x] Honest note recorded: workflows cannot be fully verified without GitHub/Docker Hub credentials (human step documented)
- [x] One conventional commit

## Comments

- **Hermetic tests first:** every test now reads `tests/fixtures/diamonds_sample.csv` — a committed 600-row random sample (28 KB, seed 42) of the raw dataset. Nothing reads `data/raw/` or the network, which a GitHub runner cannot provide (the DVC remote is `/home/francis/.dvc-remote`). Proof: running `pytest` from `/tmp/opencode` with the project environment gave **39 passed, 1 failed**, and the only failure was `test_params` reading `params.yaml` from the current directory — expected outside the repo root; CI runs at the repo root.
- **`ci.yml`** (`quality` → `image`): `uv sync --frozen` (pipeline + dev groups via `[tool.uv] default-groups`), ruff, pytest; then artifact regeneration with `uv run dvc repro` (ingest downloads the public CSV → transform → train), `docker build`, and a container smoke test that asserts `/healthz`, a `200` POST, and a rendered `$` price. Container logs are dumped on failure.
- **Why CI regenerates rather than pulls:** the DVC remote is a local path and cannot be reached from a runner; committing a 60 MB model is worse. Regeneration is also the reproducibility evidence (`dvc repro` from raw data), and it keeps the image honest — it is built from artifacts that a from-scratch pipeline produced.
- **`cd.yml`** runs on `workflow_run` completion of CI for `main` (plus `workflow_dispatch`), and only when the CI conclusion is `success` — a red build never reaches Docker Hub. It rebuilds artifacts, then `setup-buildx` → `login-action` → `metadata-action` → `build-push-action` with tags `latest` + `sha-<commit>` and GHA layer cache. `secrets.DOCKERHUB_USERNAME`/`DOCKERHUB_TOKEN` are referenced only; nothing is committed.
- **Pinned versions:** `actions/checkout@v7.0.1`, `astral-sh/setup-uv@v10.3.3` (uv `0.12.23`, matching `uv.lock`), `docker/setup-buildx-action@v4.4.1`, `docker/login-action@v4.7.0`, `docker/metadata-action@v6.2.0`, `docker/build-push-action@v7.4.0`. Python comes from `.python-version` (3.11) through uv — no duplicated `python-version` matrix.
- **Static validation:** `actionlint` (1.7.12, via `uvx --from actionlint-py`) passes on both workflows after fixing one unquoted `name:` containing `: `; PyYAML parses both files and lists the expected jobs.
- **Not verified (honest):** neither workflow has executed on GitHub — the repo has no CI runs yet and Docker Hub credentials are not configured. First push (after the ticket-11 gate) is the real test; watch the `quality`, `image`, and `publish` jobs.
- **Badge for README (ticket 12):**
  `![CI](https://github.com/SHYAMFRANCIS/Diamond-Price-Prediction-End-to-End-MLOps-/actions/workflows/ci.yml/badge.svg)`
