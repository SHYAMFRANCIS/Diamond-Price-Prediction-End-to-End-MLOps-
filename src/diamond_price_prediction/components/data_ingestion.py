"""Data ingestion: fetch the raw diamonds dataset into data/raw/.

Dataset: ggplot2 `diamonds` (53,940 rows, 9 features + price target),
fetched from the seaborn-data mirror — a stable raw-CSV endpoint. The UCI
site from the original fallback plan serves no raw file endpoint (JS SPA),
so the mirror is the verifiable source; README cites it accordingly.
"""

import logging
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import pandas as pd

DIAMONDS_CSV_URL = (
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"
)
RAW_DATA_DIR = Path("data/raw")
RAW_CSV_PATH = RAW_DATA_DIR / "diamonds.csv"

# Bound the download so a stalled mirror cannot hang a pipeline run or CI job.
DOWNLOAD_TIMEOUT_SECONDS = 60

# 9 features + the price target; no index column in the mirror.
EXPECTED_COLUMNS = ["carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"]
EXPECTED_ROWS = 53_940

logger = logging.getLogger(__name__)


def fetch_raw_dataset(
    url: str = DIAMONDS_CSV_URL,
    dest: Path = RAW_CSV_PATH,
    timeout: int = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path:
    """Download the dataset to dest. Idempotent: skips if dest already exists.

    The body is streamed to a `.part` file and renamed only on success, so an
    interrupted download can never leave a truncated CSV that later stages
    would happily read.
    """
    if dest.exists():
        logger.info("Raw dataset already present at %s — skipping download", dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s -> %s", url, dest)
    try:
        with urlopen(url, timeout=timeout) as response, partial.open("wb") as handle:
            copyfileobj(response, handle)
        partial.replace(dest)
    finally:
        partial.unlink(missing_ok=True)
    return dest


def validate_raw_dataset(path: Path = RAW_CSV_PATH) -> dict[str, int]:
    """Check row/column integrity; log and return the counts."""
    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)} (want {EXPECTED_COLUMNS})")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"Unexpected row count: {len(df)} (want {EXPECTED_ROWS})")
    counts = {"rows": len(df), "columns": len(df.columns)}
    logger.info(
        "Raw dataset validated: %d rows x %d columns (9 features + price target)",
        counts["rows"],
        counts["columns"],
    )
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    fetch_raw_dataset()
    validate_raw_dataset()


if __name__ == "__main__":
    main()
