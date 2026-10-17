"""Artifact persistence: canonical paths + joblib save/load helpers."""

from pathlib import Path
from typing import Any

import joblib

ARTIFACTS_DIR = Path("artifacts")
PROCESSED_DIR = Path("data/processed")

PREPROCESSOR_PATH = ARTIFACTS_DIR / "preprocessor.joblib"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def save_joblib(obj: Any, path: Path) -> Path:
    """Serialize obj to path (parents created); returns the path written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_joblib(path: Path) -> Any:
    """Load a joblib artifact, failing loudly if it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact: {path} — run the pipeline stage that writes it")
    return joblib.load(path)
