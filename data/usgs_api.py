"""
USGS FDSNWS Earthquake API Client
===================================
Fetches earthquake data from the USGS Earthquake Catalog for the
Indian subcontinent and surrounding areas.

API docs: https://earthquake.usgs.gov/fdsnws/event/1/
"""

import logging
import time
from datetime import datetime, timedelta

import pandas as pd
import requests

from config import USGS_API_BASE, USGS_MAX_RESULTS, BBOX

logger = logging.getLogger(__name__)


def fetch_earthquakes(
    start_date: str,
    end_date: str,
    min_magnitude: float = 2.5,
    max_magnitude: float | None = None,
    bbox: dict | None = None,
    order_by: str = "time",
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> pd.DataFrame:
    """
    Fetch earthquake events from the USGS FDSNWS API.

    Parameters
    ----------
    start_date : str
        ISO format start date (e.g. '2020-01-01').
    end_date : str
        ISO format end date (e.g. '2025-12-31').
    min_magnitude : float
        Minimum magnitude filter.
    max_magnitude : float, optional
        Maximum magnitude filter.
    bbox : dict, optional
        Bounding box override. Defaults to Indian subcontinent.
    order_by : str
        Sort order ('time', 'time-asc', 'magnitude', 'magnitude-asc').
    max_retries : int
        Number of retry attempts on failure.
    retry_delay : float
        Seconds to wait between retries.

    Returns
    -------
    pd.DataFrame
        Earthquake event data with columns like time, latitude, longitude,
        depth, mag, place, etc.
    """
    if bbox is None:
        bbox = BBOX

    params = {
        "format": "csv",
        "starttime": start_date,
        "endtime": end_date,
        "minmagnitude": min_magnitude,
        "minlatitude": bbox["minlatitude"],
        "maxlatitude": bbox["maxlatitude"],
        "minlongitude": bbox["minlongitude"],
        "maxlongitude": bbox["maxlongitude"],
        "orderby": order_by,
    }
    if max_magnitude is not None:
        params["maxmagnitude"] = max_magnitude

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "USGS API request (attempt %d/%d): %s to %s, min_mag=%.1f",
                attempt, max_retries, start_date, end_date, min_magnitude,
            )
            resp = requests.get(USGS_API_BASE, params=params, timeout=60)
            resp.raise_for_status()

            # Check if we hit the 20k limit
            from io import StringIO
            df = pd.read_csv(StringIO(resp.text))

            if len(df) >= USGS_MAX_RESULTS:
                logger.warning(
                    "Hit USGS 20k event limit. Splitting date range for full coverage."
                )
                return _fetch_with_date_splitting(
                    start_date, end_date, min_magnitude, max_magnitude,
                    bbox, order_by, max_retries, retry_delay,
                )

            logger.info("Fetched %d events from USGS.", len(df))
            return _normalize_columns(df)

        except requests.exceptions.HTTPError as e:
            if resp.status_code == 400 and "limit" in resp.text.lower():
                logger.warning("400 Bad Request (likely limit). Splitting date range.")
                return _fetch_with_date_splitting(
                    start_date, end_date, min_magnitude, max_magnitude,
                    bbox, order_by, max_retries, retry_delay,
                )
            logger.error("HTTP error: %s", e)
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
            else:
                raise

        except requests.exceptions.RequestException as e:
            logger.error("Request failed (attempt %d): %s", attempt, e)
            if attempt < max_retries:
                time.sleep(retry_delay * attempt)
            else:
                raise

    return pd.DataFrame()


def _fetch_with_date_splitting(
    start_date, end_date, min_magnitude, max_magnitude,
    bbox, order_by, max_retries, retry_delay,
) -> pd.DataFrame:
    """
    Recursively split the date range in half to stay under the 20k limit.
    """
    start = datetime.fromisoformat(start_date)
    end = datetime.fromisoformat(end_date)

    if (end - start).days <= 1:
        logger.error("Cannot split further — single day still exceeds 20k events.")
        return pd.DataFrame()

    midpoint = start + (end - start) / 2
    mid_str = midpoint.strftime("%Y-%m-%d")

    logger.info("Splitting range: %s → [%s | %s] → %s", start_date, mid_str, mid_str, end_date)

    first_half = fetch_earthquakes(
        start_date, mid_str, min_magnitude, max_magnitude,
        bbox, order_by, max_retries, retry_delay,
    )
    second_half = fetch_earthquakes(
        mid_str, end_date, min_magnitude, max_magnitude,
        bbox, order_by, max_retries, retry_delay,
    )

    combined = pd.concat([first_half, second_half], ignore_index=True)
    # Remove potential duplicates at the midpoint
    if "time" in combined.columns:
        combined = combined.drop_duplicates(subset=["time", "latitude", "longitude"], keep="first")
    return combined


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize USGS CSV column names to match the project's internal convention.

    USGS returns lowercase columns like 'time', 'latitude', 'longitude', 'depth', 'mag'.
    Our project expects 'Latitude', 'Longitude', 'Depth', 'Mag', 'timestamp'.
    """
    rename_map = {
        "time": "timestamp",
        "latitude": "Latitude",
        "longitude": "Longitude",
        "depth": "Depth",
        "mag": "Mag",
        "magType": "MagType",
        "nst": "Nst",
        "gap": "Gap",
        "dmin": "Dmin",
        "rms": "RMS",
        "net": "Net",
        "id": "EventID",
        "updated": "Updated",
        "place": "Place",
        "type": "Type",
        "horizontalError": "HorizontalError",
        "depthError": "DepthError",
        "magError": "MagError",
        "magNst": "MagNst",
        "status": "Status",
        "locationSource": "LocationSource",
        "magSource": "MagSource",
    }

    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Parse timestamp
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        # Convert to timezone-naive for consistency
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)

    return df


def get_available_date_range() -> dict:
    """
    Return the available date range from USGS for our bounding box.
    Useful for the UI date picker.
    """
    return {
        "min_date": "1900-01-01",
        "max_date": datetime.utcnow().strftime("%Y-%m-%d"),
    }
