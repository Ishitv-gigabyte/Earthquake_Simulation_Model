"""
Gaussian Naive Bayes Classifier
=================================
Classifies earthquakes into magnitude categories (Minor/Moderate/Strong/Major)
using GNB with var_smoothing tuning.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from config import RANDOM_STATE, GNB_VAR_SMOOTHING
from models.evaluation import evaluate_classification

logger = logging.getLogger(__name__)


def train_gnb(
    X_train, X_test, y_train, y_test,
) -> dict:
    """
    Train a Gaussian Naive Bayes classifier on magnitude categories.

    Parameters
    ----------
    X_train, X_test : feature DataFrames
    y_train, y_test : categorical Series (MagCategory)

    Returns
    -------
    dict with keys: result, best_gnb, best_params, y_pred
    """
    if y_train.nunique() < 2:
        raise ValueError("Need at least 2 classes after binning to train a classifier.")

    # Tune var_smoothing
    gnb = GaussianNB()
    param_grid = {"var_smoothing": GNB_VAR_SMOOTHING}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    logger.info("Running GNB GridSearchCV...")
    grid = GridSearchCV(
        gnb, param_grid=param_grid,
        scoring="balanced_accuracy", cv=cv, n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    best_gnb = grid.best_estimator_
    y_pred = best_gnb.predict(X_test)

    # Get label order
    labels = list(y_train.cat.categories) if hasattr(y_train, "cat") else sorted(y_train.unique())

    result = evaluate_classification("Gaussian NB", y_test, y_pred, labels)

    logger.info("  GNB → Accuracy=%.4f, Balanced=%.4f, Macro-F1=%.4f",
                result["accuracy"], result["balanced_accuracy"], result["macro_f1"])
    logger.info("  Best params: %s", grid.best_params_)

    return {
        "result": result,
        "best_gnb": best_gnb,
        "best_params": {k: float(v) for k, v in grid.best_params_.items()},
        "y_pred": y_pred.tolist() if hasattr(y_pred, "tolist") else list(y_pred),
    }


def predict_new(gnb_model, points_df: pd.DataFrame) -> np.ndarray:
    """Predict magnitude categories for new points."""
    return gnb_model.predict(points_df)
