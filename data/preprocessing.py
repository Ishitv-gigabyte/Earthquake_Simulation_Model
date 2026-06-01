"""
Data Preprocessing
==================
Consolidates all the duplicated feature engineering from the original
monolithic script into a single, reusable module.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, TimeSeriesSplit

from config import (
    FEATURE_COLS, TARGET_COL, MAG_BINS, MAG_LABELS,
    TEST_SIZE_REGRESSION, TEST_SIZE_CLASSIFICATION, RANDOM_STATE,
)

logger = logging.getLogger(__name__)


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    """
    Robustly parse timestamps from either:
      - USGS API format (single 'timestamp' column, ISO 8601)
      - Legacy CSV format ('Date(YYYY/MM/DD)' + 'Time' columns)

    Returns a copy of df with a clean 'timestamp' column, sorted by time.
    """
    df = df.copy()

    if "timestamp" in df.columns and pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        # Already parsed (e.g. from USGS API client)
        pass
    elif "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    elif "Date(YYYY/MM/DD)" in df.columns and "Time" in df.columns:
        # Legacy CSV format
        date_str = (
            df["Date(YYYY/MM/DD)"].astype(str).str.strip().str.replace("-", "/", regex=False)
            + " "
            + df["Time"].astype(str).str.strip()
        )
        ts = pd.to_datetime(date_str, errors="coerce", format="mixed")

        # Fallback formats
        mask = ts.isna()
        if mask.any():
            for fmt in [
                "%Y/%m/%d %H:%M:%S.%f",
                "%Y/%m/%d %H:%M:%S",
                "%Y/%m/%d %H:%M",
                "%Y-%m-%d %H:%M:%S",
                "%d/%m/%Y %H:%M:%S",
            ]:
                ts.loc[mask] = pd.to_datetime(date_str[mask], errors="coerce", format=fmt)
                mask = ts.isna()
                if not mask.any():
                    break

        df["timestamp"] = ts
    else:
        logger.warning("No timestamp columns found. Generating sequential index.")
        df["timestamp"] = pd.date_range("2000-01-01", periods=len(df), freq="h")

    n_before = len(df)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logger.info("Dropped %d rows with unparseable timestamps.", n_dropped)

    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the feature matrix X and target vector y for regression models.

    Features: Latitude, Longitude, Depth, Nst, Depth_log
    Target: Mag

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    required = ["Latitude", "Longitude", "Depth", "Mag"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}. Available: {df.columns.tolist()}")

    X = df[["Latitude", "Longitude", "Depth"]].copy()
    X["Nst"] = df["Nst"].fillna(0) if "Nst" in df.columns else 0
    X["Depth_log"] = np.log1p(np.clip(X["Depth"], a_min=0, a_max=None))

    # --- NEW FEATURE ENGINEERING ---
    X["Lat_Lon_Interact"] = X["Latitude"] * X["Longitude"]
    X["Lat_Depth_Interact"] = X["Latitude"] * X["Depth_log"]
    X["Lon_Depth_Interact"] = X["Longitude"] * X["Depth_log"]
    X["Depth_sq"] = X["Depth_log"] ** 2
    # -------------------------------

    y = pd.to_numeric(df["Mag"], errors="coerce")

    # Drop rows with NaN target
    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)

    return X, y


def build_classification_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build features and categorical target for classification models.

    Features: Latitude, Longitude, Nst
    Target: MagCategory (Minor/Moderate/Strong/Major)

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series (categorical)
    """
    required = ["Latitude", "Longitude", "Mag"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns {missing}. Available: {df.columns.tolist()}")

    d = df.dropna(subset=["Mag", "Latitude", "Longitude"]).copy()
    d["MagCategory"] = pd.cut(
        d["Mag"], bins=MAG_BINS, labels=MAG_LABELS, right=True, include_lowest=True,
    )

    # Drop empty categories
    value_counts = d["MagCategory"].value_counts().sort_index()
    nonempty = list(value_counts[value_counts > 0].index)
    d = d[d["MagCategory"].isin(nonempty)].copy()
    d["MagCategory"] = d["MagCategory"].cat.remove_unused_categories()

    X = d[["Latitude", "Longitude"]].copy()
    X["Nst"] = d["Nst"].fillna(0) if "Nst" in d.columns else 0
    y = d["MagCategory"]

    return X.reset_index(drop=True), y.reset_index(drop=True)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float | None = None,
    time_aware: bool = False,
    timestamps: pd.Series | None = None,
) -> dict:
    """
    Split data into train/test sets.

    Parameters
    ----------
    X, y : features and target
    test_size : float, override default
    time_aware : bool, if True use chronological split
    timestamps : pd.Series, needed for time-aware split validation

    Returns
    -------
    dict with keys: X_train, X_test, y_train, y_test, cv
    """
    if test_size is None:
        test_size = TEST_SIZE_REGRESSION

    if time_aware and timestamps is not None and timestamps.is_monotonic_increasing:
        split_idx = int(len(X) * (1 - test_size))
        result = {
            "X_train": X.iloc[:split_idx],
            "X_test": X.iloc[split_idx:],
            "y_train": y.iloc[:split_idx],
            "y_test": y.iloc[split_idx:],
            "cv": TimeSeriesSplit(n_splits=3),
        }
        logger.info("Using time-aware split at index %d.", split_idx)
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE,
        )
        result = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "cv": 3,
        }
        logger.info("Using random split (test_size=%.2f).", test_size)

    logger.info(
        "Split shapes — X_train: %s, X_test: %s",
        result["X_train"].shape, result["X_test"].shape,
    )
    return result


def prepare_new_points(points: list[dict]) -> pd.DataFrame:
    """
    Prepare new data points for prediction, matching the feature schema.

    Parameters
    ----------
    points : list of dicts with keys Latitude, Longitude, Depth, Nst

    Returns
    -------
    pd.DataFrame with all required feature columns
    """
    df = pd.DataFrame(points)
    if "Nst" not in df.columns:
        df["Nst"] = 0
    if "Depth" not in df.columns:
        df["Depth"] = 10.0
    df["Depth_log"] = np.log1p(np.clip(df["Depth"], a_min=0, a_max=None))

    # --- NEW FEATURE ENGINEERING ---
    df["Lat_Lon_Interact"] = df["Latitude"] * df["Longitude"]
    df["Lat_Depth_Interact"] = df["Latitude"] * df["Depth_log"]
    df["Lon_Depth_Interact"] = df["Longitude"] * df["Depth_log"]
    df["Depth_sq"] = df["Depth_log"] ** 2
    # -------------------------------
    return df
