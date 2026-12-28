import numpy as np
import pandas as pd
import pytest

import config
from src import explainability as ex
from src.explainability import (
    ExplainError, explain_headline, global_importance, linear_contributions, risk_level,
    shap_word_effects, word_effects,
)
from src.model_training import build_pipeline, encode_labels
from src.prediction import Predictor

TF = {"min_df": 1}
FAST = {"random_forest": {"n_estimators": 25, "n_jobs": 1}}
try:
    import shap  # noqa: F401
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(40)]
    rows = []
    for _ in range(n):
        pos = rng.random() < 0.5
        words = list(rng.choice(base, 6))
        words.insert(int(rng.integers(0, 7)), "shocking" if pos else "council")
        if rng.random() < 0.15:
            words.insert(0, "council" if pos else "shocking")
        rows.append((" ".join(words), int(pos)))
    return pd.DataFrame(rows, columns=["headline", "y"])


@pytest.fixture(scope="module")
def models():
    df = _data()
    out = {}
    for name in ("logistic_regression", "naive_bayes", "svm", "random_forest"):
        pipe = build_pipeline(name, tfidf_params=TF, classifier_params=FAST.get(name)).fit(df[["headline"]], df["y"])
        out[name] = Predictor("fake", pipe, {"limitations": ["Toy limitation."]}, "Fake", "Real", 0.6)
    return out


def _predictor_tfidf_only():
    df = _data(200, 1)
    pipe = build_pipeline("logistic_regression", "tfidf_only", TF).fit(df[["headline"]], df["y"])
    return Predictor("fake", pipe, {}, "Fake", "Real", 0.6)


HEADLINES = ["shocking secret w3 w9 council", "council budget w1 w2 w3", "w5 w6 w7", "SHOCKING!!! 10 reasons w2"]


# ---------------- exactness of the linear decomposition ----------------
@pytest.mark.parametrize("h", HEADLINES)
def test_logistic_regression_contributions_add_up_to_the_decision_exactly(models, h):
    pipe = models["logistic_regression"].pipeline
    lin = linear_contributions(pipe, h)
    assert lin["decision_value"] == pytest.approx(float(pipe.decision_function(pd.DataFrame({"headline": [h]}))[0]), abs=1e-9)
    assert lin["method"].startswith("Logistic Regression")


@pytest.mark.parametrize("h", HEADLINES)
def test_naive_bayes_contributions_add_up_to_the_log_odds_exactly(models, h):
    pipe = models["naive_bayes"].pipeline
    lin = linear_contributions(pipe, h)
    lp = pipe.predict_log_proba(pd.DataFrame({"headline": [h]}))[0]
    assert lin["decision_value"] == pytest.approx(float(lp[1] - lp[0]), abs=1e-9)


def test_svm_contributions_point_the_same_way_as_the_probability(models):
    pr = models["svm"]
    for h, expected_up in (("shocking secret w3 w9", True), ("council budget w1 w2", False)):
        lin = linear_contributions(pr.pipeline, h)
        p = float(pr.predict([h])["probability"].iloc[0])
        assert (lin["decision_value"] > 0) == (p > 0.5) == expected_up
    assert "approximate" in lin["method"]


def test_random_forest_has_no_linear_weights_but_still_gets_word_effects(models):
    pr = models["random_forest"]
    assert linear_contributions(pr.pipeline, "shocking w1") is None
    out = explain_headline(pr, "shocking secret w3 w9")
    assert out["valid"] and out["terms"] is None and out["numeric"] is None
    assert "occlusion only" in out["method"] and len(out["word_effects"]) == 4


def test_the_driving_word_is_among_the_top_terms_with_the_right_sign(models):
    # terms can also be two-word pieces (bigrams), so check the top few, not only the first
    for name in ("logistic_regression", "naive_bayes", "svm"):
        up = explain_headline(models[name], "shocking w3 w9 w11", top_n=6)["terms"]
        row = up[up["term"] == "shock"]                                       # lemma of 'shocking'
        assert len(row) == 1 and row["contribution"].iloc[0] > 0, name
        down = explain_headline(models[name], "council w3 w9 w11", top_n=6)["terms"]
        row = down[down["term"] == "council"]
        assert len(row) == 1 and row["contribution"].iloc[0] < 0, name


# ---------------- occlusion ----------------
def test_word_effects_find_the_word_that_matters(models):
    for name, pr in models.items():
        eff, truncated = word_effects(pr.pipeline, "w3 shocking w9 w11")
        by = dict(zip(eff["word"], eff["effect"]))
        assert list(eff["word"]) == ["w3", "shocking", "w9", "w11"] and not truncated
        assert by["shocking"] == max(by.values()) and by["shocking"] > 0.05, name


def test_word_effects_edge_cases(models):
    pipe = models["logistic_regression"].pipeline
    assert word_effects(pipe, "")[0].empty and word_effects(pipe, None)[0].empty
    one, _ = word_effects(pipe, "shocking")
    assert len(one) == 1
    eff, truncated = word_effects(pipe, " ".join(["shocking"] * 100))
    assert truncated and len(eff) == ex.MAX_OCCLUSION_WORDS
    eff2, _ = word_effects(pipe, "Shocking!!! secret, w1.")
    assert list(eff2["word"]) == ["Shocking!!!", "secret,", "w1."]              # original words, in order


# ---------------- full explanation ----------------
def test_explanation_structure_and_wording(models):
    out = explain_headline(models["svm"], "SHOCKING secret exposed: 10 reasons w3", top_n=3)
    for key in ("valid", "headline", "probability", "status", "risk_level", "method", "terms", "numeric",
                "word_effects", "keywords", "summary", "limits", "model_limitations", "disclaimer"):
        assert key in out
    assert out["disclaimer"] == config.DISCLAIMER and out["model_limitations"] == ["Toy limitation."]
    assert len(out["terms"]) <= 3 and len(out["numeric"]) == 8                  # all no_style numeric features
    text = out["summary"]
    assert "does not check facts" in text and "not proof" in text
    assert "Words that raised the estimate" in text and "Detected:" in text
    assert out["keywords"]["sensational"] and out["keywords"]["numbers"] == ["10"]
    assert all("verif" in s.lower() or "model" in s.lower() or "score" in s.lower() or "word" in s.lower()
               for s in out["limits"])


def test_numbers_are_shown_in_plain_words():
    assert ex._display("numtoken") == "[number]" and ex._display("numtoken things") == "[number] things"
    assert ex._display("shock w1") == "shock w1"


def test_invalid_and_odd_headlines(models):
    pr = models["svm"]
    for bad in (None, "", "   "):
        r = explain_headline(pr, bad)
        assert r["valid"] is False and "empty" in r["reason"] and r["disclaimer"] == config.DISCLAIMER
    for odd in ("भारत ने मैच जीता", "这是一个新闻标题", "!!! ???", "x" * 3000, 12345):
        assert explain_headline(pr, odd)["valid"] is True


def test_tfidf_only_model_has_no_numeric_features():
    out = explain_headline(_predictor_tfidf_only(), "shocking w1 w2")
    assert out["numeric"].empty and len(out["terms"]) > 0


def test_explanations_are_deterministic(models):
    a = explain_headline(models["svm"], "shocking secret w3")
    b = explain_headline(models["svm"], "shocking secret w3")
    assert a["summary"] == b["summary"]
    pd.testing.assert_frame_equal(a["word_effects"], b["word_effects"])


@pytest.mark.parametrize("p,level", [(0.99, "High"), (0.8, "High"), (0.7, "Medium"), (0.6, "Medium"),
                                     (0.5, "Uncertain"), (0.41, "Uncertain"), (0.3, "Low"), (0.05, "Very low")])
def test_risk_levels(p, level):
    assert risk_level(p) == level


# ---------------- global importance ----------------
def test_global_importance_for_linear_and_tree_models(models):
    for name in ("logistic_regression", "naive_bayes", "svm"):
        g = global_importance(models[name], n=5)
        assert any("shock" in t for t in g["positive"]["term"]) and any("council" in t for t in g["negative"]["term"])
        assert len(g["numeric"]) == 8 and g["method"]
    rf = global_importance(models["random_forest"], n=5)
    assert list(rf) == ["method", "importance"] and len(rf["importance"]) == 5
    assert rf["importance"]["importance"].is_monotonic_decreasing


def test_global_importance_unsupported_model(models):
    from sklearn.neighbors import KNeighborsClassifier
    pipe = build_pipeline("logistic_regression", tfidf_params=TF)
    df = _data(100, 3)
    pipe.steps[-1] = ("clf", KNeighborsClassifier(3))
    pipe.fit(df[["headline"]], df["y"])
    with pytest.raises(ExplainError):
        global_importance(Predictor("fake", pipe, {}, "Fake", "Real", 0.6))


# ---------------- SHAP (optional) ----------------
@pytest.mark.skipif(not HAS_SHAP, reason="shap not installed (optional)")
def test_shap_effects_find_the_driving_word(models):
    df = shap_word_effects(models["logistic_regression"].pipeline, "w3 shocking w9 w11", max_evals=200)
    assert set(df.columns) == {"token", "shap_value"} and len(df) >= 4
    top = df.iloc[df["shap_value"].abs().argmax()]
    assert top["token"].strip().lower() == "shocking" and top["shap_value"] > 0


def test_shap_missing_package_is_a_clear_error(models, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "shap", None)
    with pytest.raises(ExplainError, match="optional"):
        shap_word_effects(models["svm"].pipeline, "shocking w1")
    with pytest.raises(ExplainError):
        shap_word_effects(models["svm"].pipeline, "")


def test_svm_weights_are_the_average_of_all_calibrated_fold_models(models):
    clf = models["svm"].pipeline.named_steps["clf"]
    bases = [c.estimator for c in clf.calibrated_classifiers_]
    assert len(bases) == 3
    assert not np.allclose(bases[0].coef_, bases[1].coef_)          # the folds really differ
    coef, bias, method = ex._linear_weights(clf)
    np.testing.assert_allclose(coef, np.mean([b.coef_[0] for b in bases], axis=0))
    assert bias == pytest.approx(np.mean([b.intercept_[0] for b in bases]))
    assert not np.allclose(coef, bases[0].coef_[0])
    assert "average" in method and "approximate" in method