"""
Model evaluation metrics for Regression, Classification, and Recommendation systems.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute multi-class accuracy, precision, recall, F1, ROC-AUC, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    prec_w = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    roc_auc = None
    if y_proba is not None and y_proba.shape[1] == len(class_names):
        try:
            roc_auc = round(
                float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")),
                4,
            )
        except Exception:
            roc_auc = None

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = []
    for cname in class_names:
        if cname in report_dict:
            per_class_rows.append(
                {
                    "VisitMode": cname,
                    "Precision": round(report_dict[cname]["precision"], 4),
                    "Recall": round(report_dict[cname]["recall"], 4),
                    "F1-Score": round(report_dict[cname]["f1-score"], 4),
                    "Support": int(report_dict[cname]["support"]),
                }
            )

    return {
        "metrics": {
            "Accuracy": round(acc, 4),
            "Precision (Weighted)": round(prec_w, 4),
            "Recall (Weighted)": round(rec_w, 4),
            "F1-Score (Weighted)": round(f1_w, 4),
            "F1-Score (Macro)": round(f1_m, 4),
            "ROC-AUC (Weighted OvR)": roc_auc,
        },
        "confusion_matrix": cm.tolist(),
        "per_class_report": pd.DataFrame(per_class_rows),
    }


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if k <= 0:
        return 0.0
    recs = list(recommended)[:k]
    hits = sum(1 for item in recs if item in relevant)
    return hits / float(k)


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    recs = list(recommended)[:k]
    hits = sum(1 for item in recs if item in relevant)
    return hits / float(len(relevant))


def average_precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    if not relevant:
        return 0.0
    score = 0.0
    hits = 0
    for i, item in enumerate(list(recommended)[:k], start=1):
        if item in relevant:
            hits += 1
            score += hits / float(i)
    return score / float(min(len(relevant), k))
