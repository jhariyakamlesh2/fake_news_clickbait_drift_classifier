"""
src/model_evaluation.py
Metrics, cross-validation, "Uncertain" analysis and comparison charts.

All functions work on BINARY labels: 1 = positive class (Fake / Clickbait),
0 = negative class (Real / Non-Clickbait). Encoding is done in model_training.
"""
import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

import config
from src.logger import get_logger

logger = get_logger(__name__)

CV_SCORING = ["accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc"]


# ----------------------------------------------------------------------
# Scores and metrics
# ----------------------------------------------------------------------
def positive_scores(model, X) -> np.ndarray:
    """Probability of the positive class for every row (shape: n,)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if hasattr(model, "decision_function"):
        return 1.0 / (1.0 + np.exp(-np.asarray(model.decision_function(X))))
    raise TypeError("Model has neither predict_proba nor decision_function.")


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, precision, recall, F1 (positive class), macro-F1, ROC-AUC ..."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": None,
        "average_precision": None,
    }
    if y_score is not None and len(np.unique(y_true)) == 2:   # AUC needs both classes
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["average_precision"] = float(average_precision_score(y_true, y_score))
    return out


def confusion_matrix_dict(y_true, y_pred, negative_label, positive_label) -> dict:
    """Rows = actual, columns = predicted: [[TN, FP], [FN, TP]]."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {"labels": [negative_label, positive_label],
            "matrix": [[int(v) for v in row] for row in cm]}


def uncertain_summary(y_true, y_score, threshold=config.UNCERTAIN_THRESHOLD) -> dict:
    """What happens if low-confidence predictions are shown as 'Uncertain'.

    confidence = max(p, 1-p). A prediction is 'confident' when confidence >= threshold.
    """
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    confidence = np.maximum(y_score, 1.0 - y_score)
    confident = confidence >= threshold
    pred = (y_score >= 0.5).astype(int)
    correct = pred == y_true
    return {
        "threshold": float(threshold),
        "coverage": float(confident.mean()) if len(confident) else 0.0,
        "uncertain_rate": float(1 - confident.mean()) if len(confident) else 0.0,
        "accuracy_all": float(correct.mean()) if len(correct) else 0.0,
        "accuracy_confident": float(correct[confident].mean()) if confident.any() else None,
    }


def evaluate_model(model, X, y, negative_label, positive_label,
                   threshold=config.UNCERTAIN_THRESHOLD) -> dict:
    """Full evaluation of a FITTED model on (X, y)."""
    y = np.asarray(y)
    y_pred = np.asarray(model.predict(X))
    y_score = positive_scores(model, X)
    names = [negative_label, positive_label]
    return {
        "metrics": compute_metrics(y, y_pred, y_score),
        "confusion_matrix": confusion_matrix_dict(y, y_pred, negative_label, positive_label),
        "classification_report": classification_report(
            y, y_pred, labels=[0, 1], target_names=names, zero_division=0),
        "classification_report_dict": classification_report(
            y, y_pred, labels=[0, 1], target_names=names, zero_division=0, output_dict=True),
        "uncertain": uncertain_summary(y, y_score, threshold),
    }


# ----------------------------------------------------------------------
# Cross-validation
# ----------------------------------------------------------------------
def cross_validate_model(model, X, y, folds=config.CV_FOLDS,
                         seed=config.RANDOM_SEED, n_jobs=1) -> dict:
    """Stratified k-fold CV. The whole pipeline is re-fitted inside every fold,
    so TF-IDF vocabulary and scaling never see the validation fold (no leakage).

    Returns {metric: {"mean", "std", "folds"}} for each metric in CV_SCORING.
    """
    y = np.asarray(y)
    if folds < 2:
        raise ValueError("Cross-validation needs at least 2 folds.")
    counts = np.bincount(y.astype(int), minlength=2)
    if counts.min() < folds:
        raise ValueError(
            f"Smallest class has {counts.min()} rows, fewer than {folds} folds.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    raw = cross_validate(model, X, y, cv=cv, scoring=CV_SCORING,
                         n_jobs=n_jobs, error_score="raise")
    out = {}
    for metric in CV_SCORING:
        arr = raw[f"test_{metric}"]
        out[metric] = {"mean": float(arr.mean()), "std": float(arr.std()),
                       "folds": [float(v) for v in arr]}
    return out


# ----------------------------------------------------------------------
# Charts (Plotly, reused by the Streamlit pages)
# ----------------------------------------------------------------------
def plot_model_comparison(df, metrics=("accuracy", "precision", "recall", "f1", "roc_auc"),
                          prefix="test_", label_col="model_label", title="Model comparison"):
    """Grouped bar chart: one group per metric, one bar per model."""
    fig = go.Figure()
    for _, row in df.iterrows():
        values = [row.get(f"{prefix}{m}") for m in metrics]
        fig.add_bar(name=str(row[label_col]), x=list(metrics),
                    y=[None if v is None else float(v) for v in values])
    fig.update_layout(title=title, barmode="group", yaxis_title="score",
                      yaxis_range=[0, 1.05], legend_title="Model")
    return fig


def plot_confusion_matrix(cm: dict, title="Confusion matrix"):
    """Heatmap of the dict returned by confusion_matrix_dict."""
    labels, matrix = cm["labels"], cm["matrix"]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=[f"Predicted {l}" for l in labels], y=[f"Actual {l}" for l in labels],
        text=matrix, texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(title=title, yaxis_autorange="reversed")
    return fig



# ----------------------------------------------------------------------
# Capital-letter shortcut check
# ----------------------------------------------------------------------
def uppercase_sensitivity(model, X) -> dict:
    """Does writing headlines in CAPITALS change the prediction?

    X: DataFrame with a 'headline' column holding NEGATIVE-class headlines
    (Real / Non-Clickbait). A model that reads language should barely move.
    A large change means it uses capitalisation as a shortcut.
    """
    X = X.assign(headline=X["headline"].astype(str))
    p_original = positive_scores(model, X)
    p_upper = positive_scores(model, X.assign(headline=X["headline"].str.upper()))
    return {
        "n_headlines": int(len(X)),
        "mean_p_original": float(p_original.mean()),
        "mean_p_uppercase": float(p_upper.mean()),
        "mean_abs_change": float(np.abs(p_upper - p_original).mean()),
        "share_flipped": float(((p_original >= 0.5) != (p_upper >= 0.5)).mean()),
    }