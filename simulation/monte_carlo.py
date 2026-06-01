"""
Monte Carlo Earthquake Simulation
===================================
Simulates future earthquake events based on historical seismic patterns
using Poisson processes and cell-based magnitude resampling.
"""

import logging

import numpy as np
import pandas as pd

from config import (
    SIMULATION_START_YEAR, SIMULATION_END_YEAR,
    GRID_CELL_SIZE, MIN_MAG_FOR_RATE,
)

logger = logging.getLogger(__name__)


def build_simulation_bricks(
    df: pd.DataFrame,
    grid_df: pd.DataFrame,
    lat_col: str = "Latitude",
    lon_col: str = "Longitude",
    mag_col: str = "Mag",
    ts_col: str = "timestamp",
    min_mag_for_rate: float = MIN_MAG_FOR_RATE,
    cell_size: float = GRID_CELL_SIZE,
) -> dict:
    """
    Prepare probability weights and magnitude pools for Monte Carlo simulation.

    Returns
    -------
    dict with keys:
        cell_coords, cell_probs, cell_mags, global_mags,
        total_rate_per_year, cell_size
    """
    d = df.dropna(subset=[lat_col, lon_col, mag_col, ts_col]).copy()
    d[ts_col] = pd.to_datetime(d[ts_col])
    d = d[d[mag_col] >= min_mag_for_rate]

    n_years = d[ts_col].dt.year.nunique()
    total_rate_per_year = len(d) / n_years if n_years > 0 else 0

    d["lat_bin"] = np.floor(d[lat_col] / cell_size) * cell_size
    d["lon_bin"] = np.floor(d[lon_col] / cell_size) * cell_size

    cell_mags = {}
    for (lat_bin, lon_bin), grp in d.groupby(["lat_bin", "lon_bin"]):
        cell_mags[(lat_bin, lon_bin)] = grp[mag_col].values

    weights = grid_df["annual_rate_mthr"].values.copy()
    weights = np.maximum(weights, 0)
    total = weights.sum()
    probs = weights / total if total > 0 else np.ones(len(weights)) / len(weights)

    logger.info(
        "Simulation bricks built: %d cells, %.1f events/year, %d magnitude samples.",
        len(cell_mags), total_rate_per_year, len(d),
    )

    return {
        "cell_coords": grid_df[["lat_bin", "lon_bin"]].to_numpy(),
        "cell_probs": probs,
        "cell_mags": cell_mags,
        "global_mags": d[mag_col].values,
        "total_rate_per_year": total_rate_per_year,
        "cell_size": cell_size,
    }


def simulate_events_for_year(
    year: int,
    sim_bricks: dict,
    random_state=None,
    depth_series: pd.Series | None = None,
    scenario_id: int = 1,
) -> pd.DataFrame:
    """
    Monte Carlo step: simulate earthquakes for a single year.

    Uses Poisson sampling for event count and cell-weighted sampling
    for locations, with historical magnitude resampling.
    """
    rng = np.random.default_rng(random_state)
    n_events = rng.poisson(sim_bricks["total_rate_per_year"])

    if n_events == 0:
        return pd.DataFrame()

    cell_idx = rng.choice(
        len(sim_bricks["cell_coords"]), size=n_events, p=sim_bricks["cell_probs"],
    )
    rows = []

    for idx in cell_idx:
        lat_bin, lon_bin = sim_bricks["cell_coords"][idx]
        lat = float(lat_bin + rng.uniform(0, sim_bricks["cell_size"]))
        lon = float(lon_bin + rng.uniform(0, sim_bricks["cell_size"]))

        key = (lat_bin, lon_bin)
        mags = sim_bricks["cell_mags"].get(key, sim_bricks["global_mags"])
        mag = float(rng.choice(mags))
        depth = float(rng.choice(depth_series.values)) if depth_series is not None else np.nan

        rows.append({
            "year": int(year),
            "Latitude": lat,
            "Longitude": lon,
            "Mag": mag,
            "Depth": depth,
            "scenario_id": int(scenario_id),
        })

    return pd.DataFrame(rows)


def simulate_horizon(
    start_year: int = SIMULATION_START_YEAR,
    end_year: int = SIMULATION_END_YEAR,
    sim_bricks: dict = None,
    random_state: int = None,
    depth_series: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Simulate the full time horizon (default: 2026–2036).

    Returns
    -------
    pd.DataFrame with columns: year, Latitude, Longitude, Mag, Depth, scenario_id
    """
    if sim_bricks is None:
        raise ValueError("sim_bricks is required. Call build_simulation_bricks() first.")

    rng = np.random.default_rng(random_state)
    all_years = []

    for year in range(start_year, end_year + 1):
        df_y = simulate_events_for_year(
            year, sim_bricks,
            random_state=rng.integers(0, 1_000_000),
            depth_series=depth_series,
        )
        all_years.append(df_y)

    result = pd.concat(all_years, ignore_index=True) if all_years else pd.DataFrame()
    logger.info("Simulated %d events over %d–%d.", len(result), start_year, end_year)

    return result


def simulation_to_geojson(sim_df: pd.DataFrame, year: int | None = None) -> dict:
    """
    Convert simulation results to GeoJSON for the web map.

    Parameters
    ----------
    sim_df : simulation DataFrame
    year : optional, filter to specific year

    Returns
    -------
    dict : GeoJSON FeatureCollection
    """
    d = sim_df.copy()
    if year is not None:
        d = d[d["year"] == year]

    features = []
    for _, row in d.iterrows():
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["Longitude"]), float(row["Latitude"])],
            },
            "properties": {
                "year": int(row["year"]),
                "mag": round(float(row["Mag"]), 2),
                "depth": round(float(row["Depth"]), 1) if pd.notna(row["Depth"]) else None,
                "scenario_id": int(row["scenario_id"]),
                "is_scenario": int(row["scenario_id"]) == 999,
            },
        })

    return {"type": "FeatureCollection", "features": features}
