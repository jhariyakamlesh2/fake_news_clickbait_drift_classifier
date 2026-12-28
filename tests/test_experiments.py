import json

import numpy as np
import pandas as pd
import pytest

import config
from src.data_loader import DatasetError
from src.experiments import (
    STYLE_VARIANTS, chronological_stress_test, compare_style_sensitivity,
    run_ablation, smoke_predict, style_sensitivity, top_terms,
)
from src.model_training import build_pipeline, encode_labels, train_task

TF = {"min_df": 1}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}


def _content_split(n, seed, spec, share_pos=0.5):
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(30)]
    rows = []
    for i in range(n):
        is_pos = rng.random() < share_pos
        words = list(rng.choice(base, 5)) + (["shocking"] if is_pos else ["council"])
        rows.append((" ".join(words), spec["positive_label"] if is_pos else spec["negative_label"]))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


def _style_only_split(n, seed, spec):
    """Class is decided ONLY by capitalisation; the words are identical noise."""
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(30)]
    rows = []
    for i in range(n):
        is_pos = i % 2 == 0
        text = " ".join(rng.choice(base, 6))
        rows.append((text.upper() if is_pos else text.capitalize(),
                     spec["positive_label"] if is_pos else spec["negative_label"]))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


@pytest.fixture
def data_dir(tmp_path):
    spec = config.TASKS["fake"]
    _content_split(160, 1, spec).to_csv(tmp_path / spec["train_file"], index=False)
    _content_split(60, 2, spec).to_csv(tmp_path / spec["test_file"], index=False)
    _content_split(160, 3, spec, share_pos=0.5).to_csv(tmp_path / "fake_news_chrono_train.csv", index=False)
    _content_split(100, 4, spec, share_pos=0.15).to_csv(tmp_path / "fake_news_chrono_test.csv", index=False)
    return tmp_path


@pytest.fixture
def style_dir(tmp_path):
    spec = config.TASKS["fake"]
    _style_only_split(300, 1, spec).to_csv(tmp_path / spec["train_file"], index=False)
    _style_only_split(100, 2, spec).to_csv(tmp_path / spec["test_file"], index=False)
    return tmp_path


# ---------- ablation ----------
def test_ablation_table_shape_and_delta(data_dir):
    df = run_ablation("fake", models=("logistic_regression", "naive_bayes"), cv_folds=3,
                      data_dir=data_dir, tfidf_params=TF)
    assert len(df) == 2 * 3
    assert set(df["feature_set"]) == {"tfidf_only", "tfidf_numeric_all", "tfidf_numeric_no_style"}
    full = df[df["feature_set"] == "tfidf_numeric_all"]
    assert (full["delta_cv_f1_macro_vs_all"].abs() < 1e-12).all()
    assert df["cv_f1_macro_mean"].between(0, 1).all()


def test_ablation_detects_style_dependence(style_dir):
    df = run_ablation("fake", models=("logistic_regression",), cv_folds=3,
                      data_dir=style_dir, tfidf_params=TF)
    get = lambda fs: df[df["feature_set"] == fs]["cv_f1_macro_mean"].iloc[0]
    assert get("tfidf_numeric_all") > 0.95          # style features give the answer away
    assert get("tfidf_only") < 0.75                 # words alone carry nothing
    assert df[df["feature_set"] == "tfidf_only"]["delta_cv_f1_macro_vs_all"].iloc[0] < -0.2


# ---------- chronological ----------
def test_chrono_uses_chrono_files_and_reports_baseline(data_dir):
    df = chronological_stress_test(models=("logistic_regression",),
                                   feature_sets=("tfidf_numeric_all",), data_dir=data_dir,
                                   tfidf_params=TF)
    r = df.iloc[0]
    assert r["train_rows"] == 160 and r["test_rows"] == 100
    assert 0.05 < r["test_share_positive"] < 0.30
    assert r["majority_baseline_accuracy"] == pytest.approx(1 - r["test_share_positive"])
    for col in ("recall_positive", "recall_negative", "balanced_accuracy"):
        assert 0 <= r[col] <= 1


def test_chrono_missing_files(tmp_path):
    with pytest.raises(DatasetError, match="data_split"):
        chronological_stress_test(data_dir=tmp_path)


# ---------- style sensitivity ----------
def test_sensitivity_exposes_style_reliance(style_dir):
    df = compare_style_sensitivity("fake", model="logistic_regression", n=50,
                                   data_dir=style_dir, tfidf_params=TF)
    up = df[df["variant"] == "uppercase"].set_index("feature_set")
    assert up.loc["tfidf_numeric_all", "delta_mean_p"] > 0.5     # flips Real -> Fake by case alone
    assert up.loc["tfidf_only", "delta_mean_p"] == pytest.approx(0.0, abs=1e-9)
    assert up.loc["tfidf_numeric_no_style", "delta_mean_p"] == pytest.approx(0.0, abs=1e-9)
    orig = df[df["variant"] == "original"]
    assert (orig["delta_mean_p"] == 0).all()


def test_style_sensitivity_input_checks(data_dir):
    spec = config.TASKS["fake"]
    df = _content_split(80, 5, spec)
    pipe = build_pipeline("logistic_regression", tfidf_params=TF).fit(
        df[["headline"]], encode_labels(df["label"], "Fake", "Real"))
    res = style_sensitivity(pipe, ["a b c", None, 123])
    assert list(res["variant"]) == list(STYLE_VARIANTS)
    with pytest.raises(ValueError):
        style_sensitivity(pipe, [])


# ---------- top terms ----------
def test_top_terms_find_discriminative_words(data_dir):
    from src.experiments import fit_for_terms
    pipe = fit_for_terms("fake", "tfidf_numeric_all", data_dir=data_dir, tfidf_params=TF)
    t = top_terms(pipe, n=5)
    # terms are shown in the lemmatised form the model sees ('shocking' -> 'shock')
    assert "shock" in t["positive"]["term"].tolist()
    assert "council" in t["negative"]["term"].tolist()
    assert len(t["numeric"]) == 12 and not any("__" in f for f in t["numeric"]["feature"])


def test_top_terms_rejects_non_linear_models(data_dir):
    spec = config.TASKS["fake"]
    df = _content_split(80, 5, spec)
    y = encode_labels(df["label"], "Fake", "Real")
    pipe = build_pipeline("svm", tfidf_params=TF).fit(df[["headline"]], y)
    with pytest.raises(ValueError):
        top_terms(pipe)


# ---------- smoke test with a saved model ----------
def test_smoke_predict_with_saved_model(data_dir, tmp_path):
    out = tmp_path / "m"
    train_task("fake", models=["logistic_regression"], cv_folds=3, tfidf_params=TF,
               data_dir=data_dir, model_dir=out)
    df = smoke_predict("fake", ["shocking secret w1 w2", "council budget w3", "", None], model_dir=out)
    assert list(df.columns) == ["headline", "p_Fake", "prediction"]
    assert df["prediction"].isin(["Fake", "Real", "Uncertain"]).all() and len(df) == 4
    meta = json.loads((out / "metadata.json").read_text())
    meta["uncertain_threshold"] = 0.9999
    (out / "metadata.json").write_text(json.dumps(meta))
    assert (smoke_predict("fake", ["shocking w1", "council w2"], model_dir=out)["prediction"] == "Uncertain").all()


def test_smoke_predict_without_model_raises(tmp_path):
    from src.model_training import ModelNotFoundError
    with pytest.raises(ModelNotFoundError):
        smoke_predict("fake", ["x"], model_dir=tmp_path / "none")