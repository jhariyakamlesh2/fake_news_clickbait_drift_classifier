import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import config
from src import prediction
from src.model_training import ModelNotFoundError, train_task
from src.prediction import (
    STATUS_INVALID, STATUS_UNCERTAIN, clear_predictor_cache, load_predictor, status_from_scores,
)

TF = {"min_df": 1}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}


def _split(n, seed, spec):
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(30)]
    rows = []
    for i in range(n):
        is_pos = rng.random() < 0.5
        words = list(rng.choice(base, 5)) + (["shocking"] if is_pos else ["council"])
        if rng.random() < 0.2:
            words.append("council" if is_pos else "shocking")
        rows.append((" ".join(words), spec["positive_label"] if is_pos else spec["negative_label"]))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


@pytest.fixture
def model_dir(tmp_path):
    spec = config.TASKS["fake"]
    data = tmp_path / "data"
    data.mkdir()
    _split(300, 1, spec).to_csv(data / spec["train_file"], index=False)
    _split(100, 2, spec).to_csv(data / spec["test_file"], index=False)
    out = tmp_path / "model"
    train_task("fake", models=["logistic_regression"], cv_folds=3, tfidf_params=TF,
               classifier_params=FAST, data_dir=data, model_dir=out)
    clear_predictor_cache()
    return out


def test_status_from_scores_thresholds():
    s = status_from_scores([0.95, 0.55, 0.05, 0.45, 0.5], "Fake", "Real", threshold=0.6)
    assert s.tolist() == ["Fake", STATUS_UNCERTAIN, "Real", STATUS_UNCERTAIN, STATUS_UNCERTAIN]
    assert status_from_scores([0.55], "Fake", "Real", threshold=0.5).tolist() == ["Fake"]


def test_predict_columns_order_and_ranges(model_dir):
    pr = load_predictor("fake", model_dir)
    heads = ["shocking w1 w2", "council w3 w4", "shocking w5", "council w6"]
    df = pr.predict(heads)
    assert list(df.columns) == ["headline", "probability", "confidence", "status"]
    assert df["headline"].tolist() == heads
    assert df["probability"].between(0, 1).all()
    assert np.allclose(df["confidence"], np.maximum(df["probability"], 1 - df["probability"]))
    assert df.loc[0, "probability"] > df.loc[1, "probability"]
    assert df["status"].isin(["Fake", "Real", STATUS_UNCERTAIN]).all()


@pytest.mark.parametrize("bad", [None, "", "   ", np.nan])
def test_empty_or_missing_headlines_are_invalid_not_predicted(bad, model_dir):
    df = load_predictor("fake", model_dir).predict(["shocking w1", bad, "council w2"])
    assert df.loc[1, "status"] == STATUS_INVALID
    assert np.isnan(df.loc[1, "probability"]) and np.isnan(df.loc[1, "confidence"])
    assert df.loc[[0, 2], "status"].ne(STATUS_INVALID).all()


def test_all_invalid_and_empty_input(model_dir):
    pr = load_predictor("fake", model_dir)
    assert (pr.predict([None, ""])["status"] == STATUS_INVALID).all()
    empty = pr.predict([])
    assert len(empty) == 0 and list(empty.columns) == ["headline", "probability", "confidence", "status"]
    assert len(pr.predict("shocking w1")) == 1               # single string accepted


def test_custom_threshold_changes_uncertain_count(model_dir):
    pr = load_predictor("fake", model_dir)
    heads = ["shocking council w1", "council shocking w2", "w3 w4 w5"] * 10
    strict = (pr.predict(heads, threshold=0.99)["status"] == STATUS_UNCERTAIN).sum()
    lax = (pr.predict(heads, threshold=0.5)["status"] == STATUS_UNCERTAIN).sum()
    assert strict > lax == 0


def test_odd_text_does_not_crash(model_dir):
    pr = load_predictor("fake", model_dir)
    df = pr.predict(["भारत ने मैच जीता", "这是一个新闻标题", "x" * 5000, "!!! ???", 12345])
    assert len(df) == 5 and df["probability"].notna().all()


def test_chunking_gives_identical_results(model_dir, monkeypatch):
    pr = load_predictor("fake", model_dir)
    heads = [f"shocking w{i}" if i % 2 else f"council w{i}" for i in range(10)]
    whole = pr.predict(heads)
    monkeypatch.setattr(prediction, "CHUNK_SIZE", 3)
    pd.testing.assert_frame_equal(whole, pr.predict(heads))


def test_model_is_cached_and_reloaded_after_retraining(model_dir):
    a, b = load_predictor("fake", model_dir), load_predictor("fake", model_dir)
    assert a is b                                           # not loaded twice
    f = model_dir / "pipeline.joblib"
    later = time.time() + 5
    os.utime(f, (later, later))                             # pretend a new model was saved
    assert load_predictor("fake", model_dir) is not a


def test_threshold_and_labels_come_from_metadata(model_dir):
    meta = json.loads((model_dir / "metadata.json").read_text())
    meta["uncertain_threshold"] = 0.9
    (model_dir / "metadata.json").write_text(json.dumps(meta))
    clear_predictor_cache()
    pr = load_predictor("fake", model_dir)
    assert pr.threshold == 0.9 and (pr.positive_label, pr.negative_label) == ("Fake", "Real")


def test_missing_model_and_unknown_task(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_predictor("fake", tmp_path / "nothing")
    with pytest.raises(ValueError):
        load_predictor("sports")