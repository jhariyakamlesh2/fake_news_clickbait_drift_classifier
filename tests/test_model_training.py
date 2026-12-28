import json

import numpy as np
import pandas as pd
import pytest

import config
from src.data_loader import DatasetError
from src.feature_engineering import FEATURE_NAMES
from src.model_training import (
    FEATURE_SETS, MODEL_LABELS, ModelNotFoundError, build_classifier, build_pipeline,
    encode_labels, load_model_artifacts, load_task_data, train_task,
)

FAST = {"random_forest": {"n_estimators": 15, "n_jobs": 1}}
TF = {"min_df": 1}


def _make_split(n, seed, spec, flip=False):
    rng = np.random.default_rng(seed)
    pos, neg = spec["positive_label"], spec["negative_label"]
    rows = []
    for i in range(n):
        is_pos = i % 2 == 0
        filler = " ".join(rng.choice(list("abcdefghijklmnop"), 3))
        text = (f"shocking secret revealed {filler}" if is_pos
                else f"council approves budget {filler}")
        label = pos if is_pos else neg
        if flip:
            label = neg if is_pos else pos
        rows.append((text, label))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


@pytest.fixture
def data_dir(tmp_path):
    for task, spec in config.TASKS.items():
        _make_split(120, 1, spec).to_csv(tmp_path / spec["train_file"], index=False)
        _make_split(40, 2, spec).to_csv(tmp_path / spec["test_file"], index=False)
        (tmp_path / spec["cleaning_report"]).write_text(json.dumps({"dataset_version": "abc123"}))
    return tmp_path


# ---------- labels / models / pipelines ----------
def test_encode_labels():
    out = encode_labels(["Fake", "Real", "Fake"], "Fake", "Real")
    assert out.tolist() == [1, 0, 1]
    with pytest.raises(ValueError):
        encode_labels(["Fake", "Maybe"], "Fake", "Real")
    with pytest.raises(ValueError):
        encode_labels(["Fake", None], "Fake", "Real")


def test_unknown_names_raise():
    with pytest.raises(ValueError):
        build_classifier("deep_magic")
    with pytest.raises(ValueError):
        build_pipeline("svm", feature_set="nope")


def test_feature_sets_definition():
    assert FEATURE_SETS["tfidf_only"] == {"use_numeric": False}
    kept = FEATURE_SETS["tfidf_numeric_no_style"]["numeric_features"]
    assert not set(kept) & set(config.STYLE_PRONE_FEATURES)
    assert len(kept) == len(FEATURE_NAMES) - len(config.STYLE_PRONE_FEATURES)


@pytest.mark.parametrize("name", list(MODEL_LABELS))
@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_every_model_and_feature_set_gives_valid_probabilities(name, fs):
    spec = config.TASKS["fake"]
    df = _make_split(60, 3, spec)
    y = encode_labels(df["label"], "Fake", "Real")
    pipe = build_pipeline(name, fs, TF, FAST.get(name)).fit(df[["headline"]], y)
    proba = pipe.predict_proba(df[["headline"]])
    assert proba.shape == (60, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert (pipe.predict(df[["headline"]]) == y).mean() > 0.9


def test_pipeline_accepts_missing_headlines_at_prediction():
    spec = config.TASKS["fake"]
    df = _make_split(60, 3, spec)
    pipe = build_pipeline("logistic_regression", tfidf_params=TF).fit(
        df[["headline"]], encode_labels(df["label"], "Fake", "Real"))
    out = pipe.predict_proba(pd.DataFrame({"headline": [None, "", np.nan, "x" * 5000]}))
    assert out.shape == (4, 2) and not np.isnan(out).any()


# ---------- data loading ----------
def test_load_task_data_and_errors(data_dir, tmp_path_factory):
    tr, te = load_task_data("fake", data_dir)
    assert len(tr) == 120 and len(te) == 40
    with pytest.raises(DatasetError, match="data_split"):
        load_task_data("fake", tmp_path_factory.mktemp("empty"))
    with pytest.raises(ValueError):
        load_task_data("sports", data_dir)


def test_wrong_label_values_in_file_raise(data_dir):
    spec = config.TASKS["fake"]
    df = _make_split(120, 1, spec)
    df.loc[0, "label"] = "Satire"
    df.to_csv(data_dir / spec["train_file"], index=False)
    with pytest.raises(ValueError):
        train_task("fake", models=["naive_bayes"], cv_folds=3, tfidf_params=TF,
                   data_dir=data_dir, save=False)


# ---------- end-to-end ----------
def _run(task, data_dir, model_dir=None, **kw):
    return train_task(task, cv_folds=3, tfidf_params=TF, classifier_params=FAST,
                      data_dir=data_dir, model_dir=model_dir, save=model_dir is not None, **kw)


@pytest.mark.parametrize("task", ["fake", "clickbait"])
def test_train_task_end_to_end_saves_everything(task, data_dir, tmp_path):
    out = tmp_path / "model"
    res = _run(task, data_dir, out)
    assert len(res["comparison"]) == 4 and res["comparison"]["selected"].sum() == 1
    for f in ("pipeline.joblib", "metadata.json", "model_comparison.csv"):
        assert (out / f).is_file()
    assert not list(out.glob("*.tmp"))

    pipe, meta = load_model_artifacts(out)
    assert meta["dataset"]["dataset_version"] == "abc123"
    assert meta["model_name"] == res["best"]
    assert meta["label_mapping"]["encoding"] == {
        "0": config.TASKS[task]["negative_label"], "1": config.TASKS[task]["positive_label"]}
    for key in ("training_date", "model_version", "feature_config", "library_versions",
                "cv_metrics", "test_metrics", "limitations", "uncertain_summary"):
        assert key in meta
    X = pd.DataFrame({"headline": ["shocking secret revealed a b c", "council approves budget a b c"]})
    assert pipe.predict(X).tolist() == [1, 0]


def _noisy_split(n, seed, spec, flip=False):
    """Overlapping classes, so different algorithms get DIFFERENT scores."""
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(25)]
    pos, neg = spec["positive_label"], spec["negative_label"]
    rows = []
    for i in range(n):
        is_pos = i % 2 == 0
        words = list(rng.choice(base, 6))
        if rng.random() < 0.70:
            words.append("shocking" if is_pos else "council")
        if rng.random() < 0.25:
            words.append("council" if is_pos else "shocking")        # misleading word
        label = pos if is_pos else neg
        if flip:
            label = neg if is_pos else pos
        rows.append((" ".join(words), label))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


def test_best_model_is_chosen_by_cv_not_by_test(data_dir):
    spec = config.TASKS["fake"]
    _noisy_split(400, 1, spec).to_csv(data_dir / spec["train_file"], index=False)
    _noisy_split(300, 2, spec).to_csv(data_dir / spec["test_file"], index=False)
    normal = _run("fake", data_dir)

    # corrupt ONLY the test labels: test scores collapse, the choice must not change
    _noisy_split(300, 2, spec, flip=True).to_csv(data_dir / spec["test_file"], index=False)
    flipped = _run("fake", data_dir)

    # precondition: this test has power, i.e. choosing by test score WOULD pick another model
    by_test = max(flipped["results"], key=lambda r: r["test"]["metrics"]["f1_macro"])["name"]
    assert by_test != flipped["best"], "data too easy: test cannot tell the two rules apart"

    assert flipped["best"] == normal["best"]
    assert flipped["metadata"]["cv_metrics"]["f1_macro"]["mean"] == \
        normal["metadata"]["cv_metrics"]["f1_macro"]["mean"]
    assert flipped["metadata"]["test_metrics"]["accuracy"] < 0.5
    cv_scores = {r["name"]: r["cv"]["f1_macro"]["mean"] for r in flipped["results"]}
    assert flipped["best"] == max(cv_scores, key=cv_scores.get)


def test_training_is_reproducible(data_dir):
    a = _run("fake", data_dir, models=["logistic_regression", "naive_bayes"])
    b = _run("fake", data_dir, models=["logistic_regression", "naive_bayes"])
    assert a["comparison"]["cv_f1_macro_mean"].tolist() == b["comparison"]["cv_f1_macro_mean"].tolist()
    assert a["comparison"]["test_f1"].tolist() == b["comparison"]["test_f1"].tolist()


def test_sample_option_and_model_subset(data_dir):
    res = _run("clickbait", data_dir, models=["naive_bayes"], sample=60)
    assert res["metadata"]["dataset"]["train_rows"] == 60
    assert res["metadata"]["dataset"]["train_rows_full"] == 120
    assert res["metadata"]["dataset"]["train_subsampled"] is True
    assert list(res["comparison"]["model"]) == ["naive_bayes"]
    with pytest.raises(ValueError):
        _run("clickbait", data_dir, models=["nope"])


def test_feature_set_is_recorded_in_metadata(data_dir):
    res = _run("fake", data_dir, models=["logistic_regression"], feature_set="tfidf_only")
    assert res["metadata"]["feature_set"] == "tfidf_only"
    assert res["metadata"]["feature_config"]["numeric_features"] == []


def test_missing_model_files_raise(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model_artifacts(tmp_path / "nothing_here")


def test_corrupt_model_file_raises_clean_error(tmp_path):
    (tmp_path / "pipeline.joblib").write_bytes(b"not a model")
    (tmp_path / "metadata.json").write_text("{}")
    with pytest.raises(ModelNotFoundError):
        load_model_artifacts(tmp_path)