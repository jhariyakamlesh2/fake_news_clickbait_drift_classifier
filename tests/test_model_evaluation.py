import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.feature_engineering import build_feature_transformer
from src.model_evaluation import (
    compute_metrics, confusion_matrix_dict, cross_validate_model, evaluate_model,
    plot_confusion_matrix, plot_model_comparison, positive_scores, uncertain_summary,
)


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    pos = ["shocking secret revealed about " + w for w in rng.choice(list("abcdefgh"), n // 2)]
    neg = ["council approves budget for " + w for w in rng.choice(list("abcdefgh"), n // 2)]
    X = pd.DataFrame({"headline": pos + neg})
    y = np.array([1] * (n // 2) + [0] * (n // 2))
    return X, y


def _pipe():
    return Pipeline([("f", build_feature_transformer(tfidf_params={"min_df": 1})),
                     ("c", LogisticRegression(max_iter=500))])


def test_compute_metrics_known_values():
    m = compute_metrics([1, 1, 0, 0], [1, 0, 0, 0], [0.9, 0.4, 0.2, 0.1])
    assert m["accuracy"] == 0.75 and m["precision"] == 1.0 and m["recall"] == 0.5
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == 0.75 and m["roc_auc"] == 1.0


def test_metrics_with_one_class_do_not_crash():
    m = compute_metrics([1, 1, 1], [1, 1, 0], [0.9, 0.8, 0.4])
    assert m["roc_auc"] is None and m["accuracy"] == pytest.approx(2 / 3)


def test_metrics_when_model_never_predicts_positive():
    m = compute_metrics([1, 0, 1, 0], [0, 0, 0, 0], [0.1, 0.1, 0.2, 0.1])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f1"] == 0.0


def test_confusion_matrix_orientation():
    cm = confusion_matrix_dict([1, 1, 0, 0, 0], [1, 0, 0, 0, 1], "Real", "Fake")
    assert cm["labels"] == ["Real", "Fake"]
    assert cm["matrix"] == [[2, 1], [1, 1]]            # [[TN, FP], [FN, TP]]


def test_uncertain_summary():
    s = uncertain_summary([1, 0, 0, 1], [0.95, 0.55, 0.05, 0.45], threshold=0.6)
    assert s["coverage"] == 0.5 and s["uncertain_rate"] == 0.5
    assert s["accuracy_confident"] == 1.0
    assert uncertain_summary([1], [0.5], 0.6)["accuracy_confident"] is None


def test_positive_scores_for_proba_and_decision_only_models():
    X, y = _data()
    pipe = _pipe().fit(X, y)
    p = positive_scores(pipe, X)
    assert p.shape == (len(X),) and ((p >= 0) & (p <= 1)).all()
    svm = Pipeline([("f", build_feature_transformer(tfidf_params={"min_df": 1})),
                    ("c", LinearSVC())]).fit(X, y)
    s = positive_scores(svm, X)
    assert ((s >= 0) & (s <= 1)).all() and s[y == 1].mean() > s[y == 0].mean()


def test_cross_validation_structure_and_range():
    X, y = _data()
    cv = cross_validate_model(_pipe(), X, y, folds=3)
    assert set(cv) == {"accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc"}
    for v in cv.values():
        assert len(v["folds"]) == 3 and 0 <= v["mean"] <= 1 and v["std"] >= 0


def test_cross_validation_rejects_bad_settings():
    X, y = _data(20)
    with pytest.raises(ValueError):
        cross_validate_model(_pipe(), X, y, folds=1)
    with pytest.raises(ValueError):
        cross_validate_model(_pipe(), X.iloc[:12], np.array([1] * 2 + [0] * 10), folds=3)


def test_cross_validation_is_reproducible():
    X, y = _data()
    a = cross_validate_model(_pipe(), X, y, folds=3)
    b = cross_validate_model(_pipe(), X, y, folds=3)
    assert a["f1"]["folds"] == b["f1"]["folds"]


def test_evaluate_model_output_keys():
    X, y = _data()
    pipe = _pipe().fit(X, y)
    ev = evaluate_model(pipe, X, y, "Real", "Fake")
    assert set(ev) == {"metrics", "confusion_matrix", "classification_report",
                       "classification_report_dict", "uncertain"}
    assert "Fake" in ev["classification_report"] and ev["metrics"]["accuracy"] > 0.9


def test_plots_return_figures():
    df = pd.DataFrame({"model_label": ["A", "B"], "test_accuracy": [0.9, 0.8],
                       "test_precision": [0.9, 0.7], "test_recall": [0.8, 0.8],
                       "test_f1": [0.85, 0.75], "test_roc_auc": [0.95, None]})
    assert isinstance(plot_model_comparison(df), go.Figure)
    cm = confusion_matrix_dict([1, 0, 1, 0], [1, 0, 0, 0], "Real", "Fake")
    assert isinstance(plot_confusion_matrix(cm), go.Figure)