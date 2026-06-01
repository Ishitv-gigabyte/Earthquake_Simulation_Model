"""
Hotspot Grid Builder
=====================
Builds a historical seismic density grid for risk analysis.
"""

import logging

import numpy as np
import pandas as pd

from config import GRID_CELL_SIZE, MIN_MAG_FOR_RATE

logger = logging.getLogger(__name__)


def build_hotspot_grid(
    df: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
    mag_col: str = "Mag",
    ts_col: str = "timestamp",
    cell_size: float = GRID_CELL_SIZE,
    min_mag_for_rate: float = MIN_MAG_FOR_RATE,
) -> pd.DataFrame:
    """
    Build a historical seismic density grid.

    Each cell is `cell_size` degrees × `cell_size` degrees. Computes:
    - count_all: total events in cell
    - count_mthr: events above magnitude threshold
    - avg_mag, max_mag: magnitude statistics
    - annual_rate_mthr: events per year above threshold
    - risk_index: frequency × log(magnitude)

    Parameters
    ----------
    df : DataFrame with earthquake data
    cell_size : float, grid cell size in degrees
    min_mag_for_rate : float, magnitude threshold for rate calculation

    Returns
    -------
    pd.DataFrame with grid statistics
    """
    cols_needed = [lat_col, lon_col, mag_col, ts_col]
    d = df[cols_needed].dropna().copy()
    d[ts_col] = pd.to_datetime(d[ts_col])
    d["year"] = d[ts_col].dt.year
    n_years = d["year"].nunique()

    d["lat_bin"] = np.floor(d[lat_col] / cell_size) * cell_size
    d["lon_bin"] = np.floor(d[lon_col] / cell_size) * cell_size

    grp = d.groupby(["lat_bin", "lon_bin"])
    stats = grp.agg(
        count_all=(mag_col, "size"),
        count_mthr=(mag_col, lambda x: (x >= min_mag_for_rate).sum()),
        avg_mag=(mag_col, "mean"),
        max_mag=(mag_col, "max"),
    ).reset_index()

    stats["cell_lat_center"] = stats["lat_bin"] + cell_size / 2.0
    stats["cell_lon_center"] = stats["lon_bin"] + cell_size / 2.0
    stats["annual_rate_mthr"] = stats["count_mthr"] / n_years

    # Risk Index = Frequency × log(Magnitude)
    stats["risk_index"] = stats["annual_rate_mthr"] * np.log1p(stats["avg_mag"].clip(lower=0))

    result = stats[stats["count_all"] > 0].reset_index(drop=True)
    logger.info("Built hotspot grid: %d active cells (%.1f° resolution).", len(result), cell_size)

    return result


def grid_to_geojson(grid_df: pd.DataFrame) -> dict:
    """
    Convert the hotspot grid to GeoJSON for the web dashboard map.

    Returns
    -------
    dict : GeoJSON FeatureCollection
    """
    features = []
    for _, row in grid_df.iterrows():
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["cell_lon_center"]), float(row["cell_lat_center"])],
            },
            "properties": {
                "count_all": int(row["count_all"]),
                "count_mthr": int(row["count_mthr"]),
                "avg_mag": round(float(row["avg_mag"]), 2),
                "max_mag": round(float(row["max_mag"]), 2),
                "annual_rate": round(float(row["annual_rate_mthr"]), 3),
                "risk_index": round(float(row["risk_index"]), 4),
            },
        })

    return {"type": "FeatureCollection", "features": features}
