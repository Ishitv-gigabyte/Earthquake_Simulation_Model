"""
Shared Model Evaluation Utilities
==================================
Common metrics, comparison tables, and serialization helpers.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score, mean_squared_error,
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report,
)


def rmse(y_true, y_pred) -> float:
    """Compute Root Mean Squared Error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate_regression(name: str, y_true, y_pred) -> dict:
    """
    Evaluate a regression model.

    Returns
    -------
    dict with keys: model, R2, RMSE
    """
    return {
        "model": name,
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(rmse(y_true, y_pred), 4),
    }


def evaluate_classification(name: str, y_true, y_pred, labels: list) -> dict:
    """
    Evaluate a classification model.

    Returns
    -------
    dict with keys: model, accuracy, balanced_accuracy, macro_f1,
                    confusion_matrix, classification_report
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=labels,
        zero_division=0, output_dict=True,
    )

    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "classification_report": report,
    }


def compare_models(results: list[dict]) -> pd.DataFrame:
    """
    Create a sorted comparison table from a list of evaluation dicts.

    Works for both regression (sorts by R²) and classification (sorts by accuracy).
    """
    df = pd.DataFrame(results)

    if "R2" in df.columns:
        df = df.sort_values("R2", ascending=False).reset_index(drop=True)
    elif "accuracy" in df.columns:
        df = df.sort_values("accuracy", ascending=False).reset_index(drop=True)

    return df


def results_to_json(results: list[dict]) -> list[dict]:
    """
    Convert evaluation results to JSON-serializable format.
    Strips non-serializable objects like numpy arrays.
    """
    clean = []
    for r in results:
        entry = {}
        for k, v in r.items():
            if isinstance(v, (np.integer,)):
                entry[k] = int(v)
            elif isinstance(v, (np.floating,)):
                entry[k] = float(v)
            elif isinstance(v, np.ndarray):
                entry[k] = v.tolist()
            elif k == "pipe":
                continue  # skip sklearn pipeline objects
            else:
                entry[k] = v
        clean.append(entry)
    return clean
