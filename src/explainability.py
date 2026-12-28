"""
src/explainability.py
Why did a headline get its prediction?

Three tools, all relative to the POSITIVE class (Fake / Clickbait):
  * linear contributions : weight x value for every word-piece and numeric feature
                           (exact for Logistic Regression and Naive Bayes,
                            approximate for the calibrated linear SVM)
  * word occlusion       : remove one word, see how the probability changes
                           (works for ANY model, because it simply re-runs the model)
  * SHAP (optional)      : needs the optional package 'shap'

Everything here describes what the MODEL reacted to. It is never evidence that
a story is true or false.
"""
import re

import numpy as np
import pandas as pd

import config
from src.feature_engineering import detect_keywords, extract_features
from src.logger import get_logger
from src.preprocessing import preserve_original

logger = get_logger(__name__)


class ExplainError(Exception):
    """Raised when an explanation cannot be produced."""


_WORD_RE = re.compile(r"\S+")
MAX_OCCLUSION_WORDS = 40
DISPLAY_NAMES = {"numtoken": "[number]"}
MIN_EFFECT = 0.02                    # a word must move the probability by >= 2 points to be mentioned

LIMITS = [
    "The model has no access to facts, sources, dates, images or video. It only reads the words of the headline.",
    "A high score means 'the wording looks like the training examples of this class', not 'this story is false'.",
    "A low score does not mean a story is true.",
    "Detected words are language signals, not proof.",
]


def _display(term: str) -> str:
    return " ".join(DISPLAY_NAMES.get(t, t) for t in str(term).split())


def risk_level(p: float) -> str:
    """Plain-language level of the positive-class probability."""
    if p >= 0.80:
        return "High"
    if p >= 0.60:
        return "Medium"
    if p > 0.40:
        return "Uncertain"
    if p > 0.20:
        return "Low"
    return "Very low"


# ----------------------------------------------------------------------
# Linear contributions
# ----------------------------------------------------------------------
def _linear_weights(clf):
    """(weights towards the positive class, bias, method name) or None if not linear."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.svm import LinearSVC

    if isinstance(clf, LogisticRegression):
        return clf.coef_[0].astype(float), float(clf.intercept_[0]), "Logistic Regression coefficients"
    if isinstance(clf, LinearSVC):
        return clf.coef_[0].astype(float), float(clf.intercept_[0]), "linear SVM weights"
    if isinstance(clf, CalibratedClassifierCV):
        bases = [getattr(c, "estimator", None) or getattr(c, "base_estimator", None)
                 for c in clf.calibrated_classifiers_]
        if bases and all(isinstance(b, LinearSVC) for b in bases):
            coef = np.mean([b.coef_[0] for b in bases], axis=0)
            bias = float(np.mean([b.intercept_[0] for b in bases]))
            return coef.astype(float), bias, "linear SVM weights (average of the calibrated models, approximate)"
    if isinstance(clf, MultinomialNB):
        flp = clf.feature_log_prob_
        return (flp[1] - flp[0]).astype(float), float(clf.class_log_prior_[1] - clf.class_log_prior_[0]), \
            "Naive Bayes log-odds"
    return None


_NAMES_CACHE = {}


def _feature_names(pipeline) -> np.ndarray:
    entry = _NAMES_CACHE.get(id(pipeline))
    if entry is None or entry[0] is not pipeline:
        names = np.array(pipeline.named_steps["features"].get_feature_names_out(), dtype=object)
        if len(_NAMES_CACHE) > 8:
            _NAMES_CACHE.clear()
        _NAMES_CACHE[id(pipeline)] = entry = (pipeline, names)
    return entry[1]


def linear_contributions(pipeline, headline) -> dict:
    """weight x value for the words and numeric features present in `headline`.

    Returns None for models without linear weights (e.g. Random Forest).
    'decision_value' = bias + sum of all contributions: the model's log-odds
    (Logistic Regression, Naive Bayes: exact) or margin (SVM: approximate).
    """
    weights = _linear_weights(pipeline.named_steps["clf"])
    if weights is None:
        return None
    coef, bias, method = weights
    X = pipeline.named_steps["features"].transform(pd.DataFrame({"headline": [headline]})).tocsr()
    names = _feature_names(pipeline)
    is_num = np.array([str(n).startswith("num__") for n in names])

    idx = X.indices[~is_num[X.indices]]                       # words present in the headline
    vals = np.asarray(X[0, idx].todense()).ravel() if len(idx) else np.array([])
    terms = pd.DataFrame({"term": [_display(str(names[i]).split("__", 1)[1]) for i in idx],
                          "value": vals, "contribution": vals * coef[idx]})

    num_idx = np.where(is_num)[0]
    if len(num_idx):
        scaled = np.asarray(X[0, num_idx].todense()).ravel()
        raw_all = extract_features(headline).iloc[0]
        feats = [str(names[i]).split("__", 1)[1] for i in num_idx]
        numeric = pd.DataFrame({"feature": feats, "value": [float(raw_all[f]) for f in feats],
                                "scaled_value": scaled, "contribution": scaled * coef[num_idx]})
    else:
        numeric = pd.DataFrame(columns=["feature", "value", "scaled_value", "contribution"])

    total = float(bias + terms["contribution"].sum() + numeric["contribution"].sum())
    return {"terms": terms, "numeric": numeric, "bias": bias, "method": method, "decision_value": total}


# ----------------------------------------------------------------------
# Word occlusion (works for every model)
# ----------------------------------------------------------------------
def word_effects(pipeline, headline, max_words: int = MAX_OCCLUSION_WORDS):
    """How much does each word raise (+) or lower (-) the positive-class probability?

    effect = P(full headline) - P(headline without that word). Words are the
    space-separated pieces of the original headline, in order.
    Returns (DataFrame[word, effect], truncated: bool).
    """
    words = _WORD_RE.findall(preserve_original(headline))
    if not words:
        return pd.DataFrame(columns=["word", "effect"]), False
    truncated = len(words) > max_words
    n = min(len(words), max_words)
    variants = [" ".join(words)] + [" ".join(words[:i] + words[i + 1:]) for i in range(n)]
    p = np.asarray(pipeline.predict_proba(pd.DataFrame({"headline": variants})))[:, 1]
    return pd.DataFrame({"word": words[:n], "effect": p[0] - p[1:]}), truncated


# ----------------------------------------------------------------------
# SHAP (optional)
# ----------------------------------------------------------------------
def shap_word_effects(pipeline, headline, max_evals: int = 300) -> pd.DataFrame:
    """SHAP values per word piece (needs the optional package 'shap')."""
    try:
        import shap
    except Exception as exc:
        raise ExplainError("SHAP is optional and not installed. "
                           "Install it with: pip install -r requirements-optional.txt") from exc
    text = preserve_original(headline)
    if not text:
        raise ExplainError("Nothing to explain: the headline is empty.")

    def predict(texts):
        return np.asarray(pipeline.predict_proba(pd.DataFrame({"headline": list(texts)})))[:, 1]

    try:
        explainer = shap.Explainer(predict, shap.maskers.Text(r"\W+"))
        result = explainer([text], max_evals=max_evals, silent=True)
    except Exception as exc:
        raise ExplainError(f"SHAP could not explain this headline: {exc}") from exc
    tokens = [t.strip() for t in result.data[0]]
    return pd.DataFrame({"token": tokens, "shap_value": np.asarray(result.values[0], dtype=float)})


# ----------------------------------------------------------------------
# The full explanation
# ----------------------------------------------------------------------
def _join(items):
    return ", ".join(f"'{i}'" for i in items)


def explain_headline(predictor, headline, top_n: int = 8) -> dict:
    """Everything the Headline Analyzer shows about one headline."""
    text = preserve_original(headline)
    if not text:
        return {"valid": False, "reason": "The headline is empty, so there is nothing to explain.",
                "disclaimer": config.DISCLAIMER}

    row = predictor.predict([text]).iloc[0]
    p, status = float(row["probability"]), str(row["status"])
    pos = predictor.positive_label
    pipe = predictor.pipeline

    effects, truncated = word_effects(pipe, text)
    up = effects[effects["effect"] >= MIN_EFFECT].sort_values("effect", ascending=False)
    down = effects[effects["effect"] <= -MIN_EFFECT].sort_values("effect")
    lin = linear_contributions(pipe, text)
    keywords = detect_keywords(text)

    lines = [f"The model's estimate: {status} (probability of '{pos}': {p:.0%}, level: {risk_level(p)})."]
    if len(up):
        lines.append(f"Words that raised the estimate: {_join(up['word'].head(top_n).str.strip('.,!?:;'))}.")
    if len(down):
        lines.append(f"Words that lowered it: {_join(down['word'].head(top_n).str.strip('.,!?:;'))}.")
    if not len(up) and not len(down):
        lines.append("No single word changes the estimate much; it comes from the overall wording.")
    found = []
    if keywords["sensational"]:
        found.append(f"sensational wording ({_join(keywords['sensational'])})")
    if keywords["clickbait"]:
        found.append(f"clickbait phrasing ({_join(keywords['clickbait'])})")
    if keywords["numbers"]:
        found.append(f"numbers ({_join(keywords['numbers'])})")
    if found:
        lines.append("Detected: " + "; ".join(found) + ". These are language signals, not proof.")
    lines.append("This reflects word patterns learned from training headlines. It does not check facts, "
                 "sources or dates.")

    return {
        "valid": True, "headline": text, "probability": p, "status": status,
        "positive_label": pos, "risk_level": risk_level(p),
        "method": lin["method"] if lin else "word occlusion only (model has no linear weights)",
        "bias": lin["bias"] if lin else None,
        "decision_value": lin["decision_value"] if lin else None,
        "terms": (lin["terms"].reindex(lin["terms"]["contribution"].abs().sort_values(ascending=False).index)
                  .head(top_n).reset_index(drop=True)) if lin else None,
        "numeric": (lin["numeric"].reindex(lin["numeric"]["contribution"].abs().sort_values(ascending=False).index)
                    .reset_index(drop=True)) if lin else None,
        "word_effects": effects.reset_index(drop=True), "word_effects_truncated": bool(truncated),
        "keywords": keywords, "summary": " ".join(lines),
        "limits": LIMITS, "model_limitations": list(predictor.metadata.get("limitations", [])),
        "disclaimer": config.DISCLAIMER,
    }


# ----------------------------------------------------------------------
# Global feature importance (for the Model Performance page)
# ----------------------------------------------------------------------
def global_importance(predictor, n: int = 15) -> dict:
    """Which words and numeric features matter most for the model overall?

    Linear models: signed weights {'positive', 'negative', 'numeric'}.
    Tree models: unsigned importances {'importance'}. Others: ExplainError.
    """
    pipe = predictor.pipeline
    names = _feature_names(pipe)
    weights = _linear_weights(pipe.named_steps["clf"])
    is_num = np.array([str(x).startswith("num__") for x in names])
    clean = np.array([_display(str(x).split("__", 1)[1]) for x in names], dtype=object)

    if weights is not None:
        coef, _, method = weights
        text_idx = np.where(~is_num)[0]
        order = text_idx[np.argsort(coef[text_idx])]
        make = lambda idx: pd.DataFrame({"term": clean[idx], "weight": coef[idx].round(4)})
        num = pd.DataFrame({"feature": clean[is_num], "weight": coef[is_num].round(4)})
        num = num.reindex(num["weight"].abs().sort_values(ascending=False).index).reset_index(drop=True)
        return {"method": method, "positive": make(order[::-1][:n]), "negative": make(order[:n]), "numeric": num}

    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_)
        top = np.argsort(imp)[::-1][:n]
        return {"method": "tree feature importance (unsigned)",
                "importance": pd.DataFrame({"feature": clean[top], "importance": imp[top].round(5)})}
    raise ExplainError("This model type has no global feature importance.")