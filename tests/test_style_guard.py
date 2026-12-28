"""Regression guard: the classifiers must not use capitalisation as a shortcut."""
import json

import numpy as np
import pandas as pd
import pytest

import config
from src.model_evaluation import uppercase_sensitivity
from src.model_training import FEATURE_SETS, build_pipeline, encode_labels, train_task

TF = {"min_df": 1}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}


def _style_only(n, seed, spec):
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
def style_dir(tmp_path):
    for spec in config.TASKS.values():
        _style_only(300, 1, spec).to_csv(tmp_path / spec["train_file"], index=False)
        _style_only(100, 2, spec).to_csv(tmp_path / spec["test_file"], index=False)
        (tmp_path / spec["cleaning_report"]).write_text(json.dumps({"dataset_version": "v1"}))
    return tmp_path


def _fit(feature_set, spec=config.TASKS["fake"]):
    df = _style_only(300, 1, spec)
    y = encode_labels(df[spec["label_col"]], spec["positive_label"], spec["negative_label"])
    return build_pipeline("logistic_regression", feature_set, TF).fit(df[["headline"]], y), df, y


def test_default_feature_set_has_no_style_features():
    assert config.DEFAULT_FEATURE_SET == "tfidf_numeric_no_style"
    kept = FEATURE_SETS[config.DEFAULT_FEATURE_SET]["numeric_features"]
    for banned in config.STYLE_PRONE_FEATURES:
        assert banned not in kept
    pipe, _, _ = _fit(config.DEFAULT_FEATURE_SET)
    names = pipe.named_steps["features"].get_feature_names_out()
    assert not any(n == f"num__{b}" for n in names for b in config.STYLE_PRONE_FEATURES)


def test_default_pipeline_ignores_capitalisation():
    pipe, df, y = _fit(config.DEFAULT_FEATURE_SET)
    neg = df.loc[y == 0, ["headline"]]
    r = uppercase_sensitivity(pipe, neg)
    assert r["share_flipped"] == 0.0 and r["mean_abs_change"] < 1e-9


def test_guard_has_power_old_feature_set_is_caught():
    pipe, df, y = _fit("tfidf_numeric_all")
    r = uppercase_sensitivity(pipe, df.loc[y == 0, ["headline"]])
    assert r["share_flipped"] > 0.9 and r["mean_p_uppercase"] > 0.9


def test_uppercase_sensitivity_input_handling():
    pipe, df, y = _fit(config.DEFAULT_FEATURE_SET)
    r = uppercase_sensitivity(pipe, pd.DataFrame({"headline": ["abc def", None, 123]}))
    assert r["n_headlines"] == 3 and 0 <= r["share_flipped"] <= 1


@pytest.mark.parametrize("task", ["fake", "clickbait"])
def test_train_task_default_is_not_flagged(task, style_dir):
    res = train_task(task, models=["logistic_regression"], cv_folds=3, tfidf_params=TF,
                     classifier_params=FAST, data_dir=style_dir, save=False)
    md = res["metadata"]
    assert md["feature_set"] == "tfidf_numeric_no_style"
    assert md["style_check"]["flagged"] is False
    assert md["style_check"]["uppercase_probe"]["share_flipped"] == 0.0


def test_train_task_flags_the_shortcut_and_prints_warning(style_dir, capsys):
    from src.model_training import print_summary
    res = train_task("fake", feature_set="tfidf_numeric_all", models=["logistic_regression"],
                     cv_folds=3, tfidf_params=TF, classifier_params=FAST,
                     data_dir=style_dir, save=False)
    assert res["metadata"]["style_check"]["flagged"] is True
    print_summary(res)
    out = capsys.readouterr().out
    assert "Uppercase check" in out and "WARNING" in out