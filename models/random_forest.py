"""
Random Forest Regressor
========================
Tunable Random Forest with RandomizedSearchCV and feature importance analysis.
"""

import logging

import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV

from config import (
    RANDOM_STATE, RF_N_ESTIMATORS,
    RF_TUNING_PARAM_DIST, RF_TUNING_N_ITER,
)
from models.evaluation import evaluate_regression

logger = logging.getLogger(__name__)


def train_rf(
    X_train, X_test, y_train, y_test,
    cv=3,
    do_tuning: bool = True,
) -> dict:
    """
    Train a Random Forest Regressor with optional hyperparameter tuning.

    Parameters
    ----------
    X_train, X_test, y_train, y_test : split data
    cv : cross-validation strategy
    do_tuning : bool, whether to run RandomizedSearchCV

    Returns
    -------
    dict with keys: result, best_rf, best_params, feature_importances, y_pred
    """
    # Base model
    rf_base = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        oob_score=False,
    )

    if do_tuning:
        logger.info("Running RF RandomizedSearchCV (%d iterations)...", RF_TUNING_N_ITER)
        param_dist = {
            "n_estimators": randint(*RF_TUNING_PARAM_DIST["n_estimators"]),
            "max_depth": randint(*RF_TUNING_PARAM_DIST["max_depth"]),
            "min_samples_split": randint(*RF_TUNING_PARAM_DIST["min_samples_split"]),
            "min_samples_leaf": randint(*RF_TUNING_PARAM_DIST["min_samples_leaf"]),
            "max_features": RF_TUNING_PARAM_DIST["max_features"],
            "bootstrap": [True],
        }

        rsearch = RandomizedSearchCV(
            estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            param_distributions=param_dist,
            n_iter=RF_TUNING_N_ITER,
            scoring="r2",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        rsearch.fit(X_train, y_train)
        rf_best = rsearch.best_estimator_
        best_params = rsearch.best_params_
    else:
        logger.info("Training RF with default params (no tuning)...")
        rf_base.fit(X_train, y_train)
        rf_best = rf_base
        best_params = rf_base.get_params()

    y_pred = rf_best.predict(X_test)
    result = evaluate_regression("Random Forest", y_test, y_pred)

    # Feature importances
    importances = pd.Series(
        rf_best.feature_importances_, index=X_train.columns,
    ).sort_values(ascending=False)

    logger.info("  RF → R²=%.4f, RMSE=%.4f", result["R2"], result["RMSE"])
    logger.info("  Best params: %s", best_params)

    return {
        "result": result,
        "best_rf": rf_best,
        "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in best_params.items()},
        "feature_importances": importances.to_dict(),
        "y_pred": y_pred,
    }


def predict_new(rf_model, points_df: pd.DataFrame) -> np.ndarray:
    """Predict magnitudes for new points using the trained RF."""
    return rf_model.predict(points_df)
