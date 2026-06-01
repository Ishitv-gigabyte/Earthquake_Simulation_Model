"""
Neural Network Regressor
=============================================
Multi-Layer Perceptron (MLP) Regressor for non-linear spatial mapping.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from config import (
    RANDOM_STATE, MLP_TUNING_N_ITER, MLP_TUNING_PARAM_DIST
)
from models.evaluation import evaluate_regression

logger = logging.getLogger(__name__)


def train_mlp(
    X_train, X_test, y_train, y_test,
    cv=3,
    do_tuning: bool = True,
) -> dict:
    """
    Train a MLP Regressor with optional hyperparameter tuning.

    Parameters
    ----------
    X_train, X_test, y_train, y_test : split data
    cv : cross-validation strategy
    do_tuning : bool, whether to run RandomizedSearchCV

    Returns
    -------
    dict with keys: result, best_mlp, best_params, y_pred
    """
    # Neural Networks require feature scaling
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(random_state=RANDOM_STATE, max_iter=500, early_stopping=True))
    ])

    if do_tuning:
        logger.info("Running MLP RandomizedSearchCV (%d iterations)...", MLP_TUNING_N_ITER)
        
        param_dist = {
            "mlp__hidden_layer_sizes": MLP_TUNING_PARAM_DIST["hidden_layer_sizes"],
            "mlp__alpha": MLP_TUNING_PARAM_DIST["alpha"],
            "mlp__learning_rate_init": MLP_TUNING_PARAM_DIST["learning_rate_init"],
        }

        rsearch = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=MLP_TUNING_N_ITER,
            scoring="r2",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=0,
            refit=True,
        )
        rsearch.fit(X_train, y_train)
        mlp_best = rsearch.best_estimator_
        best_params = rsearch.best_params_
    else:
        logger.info("Training MLP with default params (no tuning)...")
        pipe.fit(X_train, y_train)
        mlp_best = pipe
        best_params = pipe.get_params()

    y_pred = mlp_best.predict(X_test)
    result = evaluate_regression("MLP Neural Net", y_test, y_pred)

    logger.info("  MLP → R²=%.4f, RMSE=%.4f", result["R2"], result["RMSE"])
    
    # Clean up param keys for output
    clean_params = {}
    for k, v in best_params.items():
        if k.startswith("mlp__"):
            clean_params[k.replace("mlp__", "")] = v

    return {
        "result": result,
        "best_model": mlp_best,
        "best_params": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in clean_params.items()},
        "y_pred": y_pred,
    }

def predict_new(mlp_model, points_df: pd.DataFrame) -> np.ndarray:
    """Predict magnitudes for new points using the trained MLP."""
    return mlp_model.predict(points_df)
