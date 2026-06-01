"""
Extreme Earthquake Scenario Injection
=======================================
Injects 'Great Earthquake' stress-test scenarios into simulation results,
targeting the Himalayan seismic gap.
"""

import logging
import random

import numpy as np
import pandas as pd

from config import (
    SCENARIO_LAT_RANGE, SCENARIO_LON_RANGE, SCENARIO_MAG_RANGE,
    SCENARIO_TARGET_YEARS, SCENARIO_DEPTH, SCENARIO_ID,
)

logger = logging.getLogger(__name__)


def inject_extreme_scenario(
    sim_df: pd.DataFrame,
    num_events: int = 1,
    mag_min: float | None = None,
    mag_max: float | None = None,
    target_years: list[int] | None = None,
    lat_range: tuple[float, float] | None = None,
    lon_range: tuple[float, float] | None = None,
    depth: float | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """
    Inject a 'Great Earthquake' scenario into simulation results.

    Default target: Main Himalayan Thrust seismic gap (Nepal region).

    Parameters
    ----------
    sim_df : existing simulation DataFrame
    num_events : number of scenario events to inject
    mag_min, mag_max : magnitude range for scenario events
    target_years : list of years to randomly place events in
    lat_range, lon_range : geographic range for epicenters
    depth : event depth in km (default: shallow thrust fault)
    random_state : reproducibility seed

    Returns
    -------
    pd.DataFrame with scenario events appended (scenario_id = 999)
    """
    if mag_min is None:
        mag_min = SCENARIO_MAG_RANGE[0]
    if mag_max is None:
        mag_max = SCENARIO_MAG_RANGE[1]
    if target_years is None:
        target_years = SCENARIO_TARGET_YEARS
    if lat_range is None:
        lat_range = SCENARIO_LAT_RANGE
    if lon_range is None:
        lon_range = SCENARIO_LON_RANGE
    if depth is None:
        depth = SCENARIO_DEPTH

    rng = np.random.default_rng(random_state)

    scenario_df = pd.DataFrame({
        "year": [random.choice(target_years) for _ in range(num_events)],
        "Latitude": rng.uniform(lat_range[0], lat_range[1], num_events),
        "Longitude": rng.uniform(lon_range[0], lon_range[1], num_events),
        "Mag": rng.uniform(mag_min, mag_max, num_events),
        "Depth": depth,
        "scenario_id": [SCENARIO_ID] * num_events,
    })

    logger.info(
        "Scenario injected: %d event(s) (Mw %.1f–%.1f) in lat [%.1f, %.1f], lon [%.1f, %.1f].",
        num_events, mag_min, mag_max,
        lat_range[0], lat_range[1], lon_range[0], lon_range[1],
    )

    return pd.concat([sim_df, scenario_df], ignore_index=True)
