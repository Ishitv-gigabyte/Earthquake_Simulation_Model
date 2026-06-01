"""
Legacy CSV Loader
=================
Loads the original `query_india_EDA_ready.csv` file and normalizes
column names to match the USGS API output format.
"""

import logging
from pathlib import Path

import pandas as pd

from config import LEGACY_CSV_PATH

logger = logging.getLogger(__name__)


def load_csv(path: str | None = None) -> pd.DataFrame:
    """
    Load earthquake data from a CSV file.

    Handles both:
      - Legacy format (Date(YYYY/MM/DD), Time, Mag, Latitude, Longitude, ...)
      - USGS API CSV format (time, latitude, longitude, depth, mag, ...)

    Parameters
    ----------
    path : str, optional
        Path to CSV file. Defaults to config.LEGACY_CSV_PATH.

    Returns
    -------
    pd.DataFrame with normalized column names.
    """
    if path is None:
        path = LEGACY_CSV_PATH

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path.absolute()}. "
            "Use the USGS API to fetch data instead, or provide a valid path."
        )

    logger.info("Loading CSV from: %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows, %d columns.", len(df), len(df.columns))

    # Normalize USGS-style lowercase columns if present
    usgs_rename = {
        "time": "timestamp",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "depth": "Depth",
        "mag": "Mag",
        "nst": "Nst",
        "place": "Place",
    }
    df = df.rename(columns={k: v for k, v in usgs_rename.items() if k in df.columns})

    return df
