"""Pipeline parameters: params.yaml, the `params:` dependencies in dvc.yaml."""

from pathlib import Path
from typing import Any

import yaml

PARAMS_PATH = Path("params.yaml")


def load_params(path: Path = PARAMS_PATH) -> dict[str, Any]:
    """Load params.yaml, failing loudly when it is missing or malformed."""
    if not path.exists():
        raise FileNotFoundError(f"Missing params file: {path}")
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of parameter sections, got {type(data)}")
    return data
