"""
SVR (Support Vector Regression)
================================
Scaled SVR with RBF kernel and GridSearchCV tuning.
Includes baselines (Dummy, Random Forest) for context.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from config import RANDOM_STATE, SVR_C_VALUES, SVR_GAMMA_VALUES, SVR_EPSILON_VALUES
from models.evaluation import evaluate_regression

logger = logging.getLogger(__name__)


def train_svr(
    X_train, X_test, y_train, y_test,
    cv=3,
    wide_search: bool = False,
) -> dict:
    """
    Train SVR with GridSearchCV and compare against baselines.

    Parameters
    ----------
    X_train, X_test, y_train, y_test : split data
    cv : cross-validation strategy (int or CV splitter)
    wide_search : bool, use wider hyperparameter grid (slower)

    Returns
    -------
    dict with keys: results, best_svr, best_params, baselines
    """
    # --- Baselines for context ---
    logger.info("Training baselines...")

    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    y_dummy = dummy.predict(X_test)
    dummy_result = evaluate_regression("Dummy (mean)", y_test, y_dummy)

    rf_baseline = RandomForestRegressor(
        n_estimators=300, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1,
    ).fit(X_train, y_train)
    y_rf = rf_baseline.predict(X_test)
    rf_result = evaluate_regression("RF Baseline", y_test, y_rf)

    logger.info("  Dummy → R²=%.4f", dummy_result["R2"])
    logger.info("  RF Baseline → R²=%.4f", rf_result["R2"])

    # --- SVR Pipeline ---
    svr_pipe = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        SVR(kernel="rbf"),
    )

    if wide_search:
        Cs = np.logspace(-1, 3, 7).tolist()
        gammas = ["scale", "auto"] + np.logspace(-3, -1, 3).tolist()
        eps = [0.05, 0.1, 0.2, 0.3]
    else:
        Cs = SVR_C_VALUES
        gammas = SVR_GAMMA_VALUES
        eps = SVR_EPSILON_VALUES

    param_grid = {
        "svr__C": Cs,
        "svr__gamma": gammas,
        "svr__epsilon": eps,
    }

    logger.info("Running SVR GridSearchCV (%d combinations)...",
                len(Cs) * len(gammas) * len(eps))

    grid = GridSearchCV(
        estimator=svr_pipe,
        param_grid=param_grid,
        scoring="r2",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
    )
    grid.fit(X_train, y_train)

    best_svr = grid.best_estimator_
    y_svr = best_svr.predict(X_test)
    svr_result = evaluate_regression("SVR (RBF)", y_test, y_svr)

    logger.info("  SVR Best CV R²=%.4f | Test R²=%.4f | params=%s",
                grid.best_score_, svr_result["R2"], grid.best_params_)

    # Feature importances from RF baseline
    importances = pd.Series(
        rf_baseline.feature_importances_, index=X_train.columns,
    ).sort_values(ascending=False)

    return {
        "results": [svr_result],
        "best_svr": best_svr,
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "baselines": [dummy_result, rf_result],
        "feature_importances": importances.to_dict(),
        "y_pred": y_svr,
    }


def predict_new(svr_model, points_df: pd.DataFrame) -> np.ndarray:
    """Predict magnitudes for new points using the trained SVR."""
    return svr_model.predict(points_df)
