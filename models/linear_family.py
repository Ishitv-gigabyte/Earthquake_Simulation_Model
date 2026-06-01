"""
Linear Model Family
====================
Ridge, Lasso, ElasticNet, and Huber regressors with polynomial interactions
and KMeans region clustering.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder

from config import (
    RANDOM_STATE, KMEANS_N_CLUSTERS,
    RIDGE_ALPHAS, LASSO_ALPHAS, ELASTICNET_ALPHAS,
    ELASTICNET_L1_RATIOS, LINEAR_MAX_ITER,
)
from models.evaluation import evaluate_regression

logger = logging.getLogger(__name__)


def _make_ohe():
    """Create a OneHotEncoder compatible with both old and new sklearn."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _add_region_clusters(X_train, X_test):
    """
    Fit KMeans on training lat/lon and add Region feature to both sets.

    Returns
    -------
    X_train, X_test, km : DataFrames with Region column, fitted KMeans
    """
    km = KMeans(n_clusters=KMEANS_N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_train[["Latitude", "Longitude"]])

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["Region"] = pd.Series(km.labels_, index=X_train.index)
    X_test["Region"] = pd.Series(
        km.predict(X_test[["Latitude", "Longitude"]]), index=X_test.index,
    )
    return X_train, X_test, km


def _build_preprocessor(X_train):
    """Build the ColumnTransformer for scaling + one-hot encoding."""
    num_cols = [c for c in ["Latitude", "Longitude", "Depth", "Nst", "Depth_log"] if c in X_train.columns]
    cat_cols = ["Region"] if "Region" in X_train.columns else []

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", _make_ohe(), cat_cols),
        ],
        remainder="drop",
    )


def train_linear_models(X_train, X_test, y_train, y_test) -> dict:
    """
    Train all linear model variants with polynomial interactions.

    Returns
    -------
    dict with keys:
        results : list of evaluation dicts
        best_name : str
        best_pipe : fitted Pipeline
        km : fitted KMeans (for region clustering on new data)
        X_train, X_test : DataFrames with Region column added
    """
    # Add region clusters
    X_train, X_test, km = _add_region_clusters(X_train, X_test)

    # Build preprocessor
    pre = _build_preprocessor(X_train)
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)

    # Define models
    models = {
        "RidgeCV": Pipeline([
            ("pre", pre), ("poly", poly),
            ("model", RidgeCV(alphas=RIDGE_ALPHAS, cv=5)),
        ]),
        "LassoCV": Pipeline([
            ("pre", pre), ("poly", poly),
            ("model", LassoCV(
                alphas=LASSO_ALPHAS, cv=5,
                max_iter=LINEAR_MAX_ITER, random_state=RANDOM_STATE,
            )),
        ]),
        "ElasticNetCV": Pipeline([
            ("pre", pre), ("poly", poly),
            ("model", ElasticNetCV(
                l1_ratio=ELASTICNET_L1_RATIOS,
                alphas=ELASTICNET_ALPHAS,
                cv=5, max_iter=LINEAR_MAX_ITER, random_state=RANDOM_STATE,
            )),
        ]),
        "Huber": Pipeline([
            ("pre", pre), ("poly", poly),
            ("model", HuberRegressor()),
        ]),
    }

    # Train & evaluate
    results = []
    fitted_pipes = {}
    for name, pipe in models.items():
        logger.info("Training %s...", name)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        result = evaluate_regression(name, y_test, y_pred)
        result["pipe"] = pipe
        results.append(result)
        fitted_pipes[name] = pipe
        logger.info("  %s → R²=%.4f, RMSE=%.4f", name, result["R2"], result["RMSE"])

    best = max(results, key=lambda r: r["R2"])
    logger.info("Best linear model: %s (R²=%.4f)", best["model"], best["R2"])

    return {
        "results": results,
        "best_name": best["model"],
        "best_pipe": best["pipe"],
        "km": km,
        "all_pipes": fitted_pipes,
        "X_train": X_train,
        "X_test": X_test,
    }


def predict_new(pipe, km, points_df: pd.DataFrame) -> np.ndarray:
    """
    Predict magnitudes for new points using a trained linear pipeline.

    Parameters
    ----------
    pipe : fitted sklearn Pipeline
    km : fitted KMeans for region assignment
    points_df : DataFrame with Latitude, Longitude, Depth, Nst, Depth_log

    Returns
    -------
    np.ndarray of predicted magnitudes
    """
    df = points_df.copy()
    df["Region"] = pd.Series(
        km.predict(df[["Latitude", "Longitude"]]), index=df.index,
    )
    return pipe.predict(df)
