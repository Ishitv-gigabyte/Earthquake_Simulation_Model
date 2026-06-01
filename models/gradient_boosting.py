"""
Histogram-based Gradient Boosting Regressor
=============================================
Fast, state-of-the-art gradient boosting for tabular datasets.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint

from config import (
    RANDOM_STATE, HGB_TUNING_N_ITER, HGB_TUNING_PARAM_DIST
)
from models.evaluation import evaluate_regression

logger = logging.getLogger(__name__)


def train_hgb(
    X_train, X_test, y_train, y_test,
    cv=3,
    do_tuning: bool = True,
) -> dict:
    """
    Train a HistGradientBoosting Regressor with optional hyperparameter tuning.

    Parameters
    ----------
    X_train, X_test, y_train, y_test : split data
    cv : cross-validation strategy
    do_tuning : bool, whether to run RandomizedSearchCV

    Returns
    -------
    dict with keys: result, best_hgb, best_params, y_pred
    """
    hgb_base = HistGradientBoostingRegressor(
        random_state=RANDOM_STATE,
        loss='squared_error',
        early_stopping=True,
    )

    if do_tuning:
        logger.info("Running HistGradientBoosting RandomizedSearchCV (%d iterations)...", HGB_TUNING_N_ITER)
        
        # Scipy distributions for RandomizedSearchCV
        param_dist = {
            "learning_rate": HGB_TUNING_PARAM_DIST["learning_rate"],
            "max_iter": randint(*HGB_TUNING_PARAM_DIST["max_iter"]),
            "max_depth": randint(*HGB_TUNING_PARAM_DIST["max_depth"]),
            "min_samples_leaf": randint(*HGB_TUNING_PARAM_DIST["min_samples_leaf"]),
            "l2_regularization": HGB_TUNING_PARAM_DIST["l2_regularization"],
        }

        rsearch = RandomizedSearchCV(
            estimator=hgb_base,
            param_distributions=param_dist,
            n_iter=HGB_TUNING_N_ITER,
            scoring="r2",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        rsearch.fit(X_train, y_train)
        hgb_best = rsearch.best_estimator_
        best_params = rsearch.best_params_
    else:
        logger.info("Training HistGradientBoosting with default params (no tuning)...")
        hgb_base.fit(X_train, y_train)
        hgb_best = hgb_base
        best_params = hgb_base.get_params()

    y_pred = hgb_best.predict(X_test)
    result = evaluate_regression("HistGradientBoosting", y_test, y_pred)

    logger.info("  HGB → R²=%.4f, RMSE=%.4f", result["R2"], result["RMSE"])
    logger.info("  Best params: %s", best_params)

    return {
        "result": result,
        "best_model": hgb_best,
        "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in best_params.items()},
        "y_pred": y_pred,
    }

def predict_new(hgb_model, points_df: pd.DataFrame) -> np.ndarray:
    """Predict magnitudes for new points using the trained HGB."""
    return hgb_model.predict(points_df)
