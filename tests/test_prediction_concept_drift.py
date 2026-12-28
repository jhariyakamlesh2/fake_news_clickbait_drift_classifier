import json
import sys

import numpy as np
import pandas as pd
import pytest

import config
from src import drift_detection as dd
from src.drift_detection import (
    DriftError, DriftThresholds, adwin_changes, assess_concept_drift,
    compare_prediction_distributions, detect_degradation, labelled_predictions,
    performance_over_time, prediction_drift_by_period, run_isot_demo,
)
from src.model_training import train_task
from src.prediction import clear_predictor_cache, load_predictor

TF = {"min_df": 1}
FAST = {"random_forest": {"n_estimators": 10, "n_jobs": 1}}
HAS_RIVER = True
try:
    import river  # noqa: F401
except Exception:
    HAS_RIVER = False


def _statuses(n, fake=0.5, unc=0.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    return np.where(u < unc, "Uncertain", np.where(rng.random(n) < fake, "Fake", "Real")).tolist()


# ---------------- prediction drift ----------------
def test_same_mix_is_no_drift():
    r = compare_prediction_distributions(_statuses(2000, 0.5, seed=1), _statuses(2000, 0.5, seed=2))
    assert r["status"] == "No drift" and r["psi"] < 0.02
    assert sum(r["shares_reference"].values()) == pytest.approx(1.0, abs=1e-3)


def test_big_shift_in_mix_is_drift_with_all_numbers():
    r = compare_prediction_distributions(_statuses(1000, 0.55, seed=1), _statuses(1000, 0.10, seed=2),
                                         categories=["Fake", "Real", "Uncertain"])
    assert r["status"] == "Drift detected" and r["psi"] > 0.25 and r["chi2_p_value"] < 1e-6
    assert r["shares_reference"]["Fake"] > 0.45 > 0.2 > r["shares_current"]["Fake"]
    assert r["max_abs_share_change"] > 0.3 and r["categories"] == ["Fake", "Real", "Uncertain"]


def test_rise_in_uncertain_share_is_noticed():
    r = compare_prediction_distributions(_statuses(2000, 0.5, unc=0.02, seed=1),
                                         _statuses(2000, 0.5, unc=0.30, seed=2),
                                         categories=["Fake", "Real", "Uncertain"])
    assert r["status"] in ("Warning", "Drift detected")
    assert r["shares_current"]["Uncertain"] > r["shares_reference"]["Uncertain"] + 0.2


def test_invalid_rows_excluded_unseen_categories_and_small_samples():
    r = compare_prediction_distributions(["Fake", "Real", "Invalid", None, np.nan] * 40,
                                         ["Fake", "Real", "Uncertain"] * 40)
    assert r["n_invalid_reference"] == 40 and r["n_reference"] == 80
    assert "Invalid" not in r["categories"] and "Uncertain" in r["categories"]
    assert r["counts_reference"]["Uncertain"] == 0                  # unseen in reference, no crash
    tiny = compare_prediction_distributions(["Fake"] * 5, ["Real"] * 5)
    assert tiny["status"] == "Insufficient data"


def test_prediction_drift_errors():
    ok = _statuses(100)
    with pytest.raises(DriftError, match="reference"):
        compare_prediction_distributions(None, ok)
    with pytest.raises(DriftError, match="current"):
        compare_prediction_distributions(ok, [None, "Invalid", np.nan])
    with pytest.raises(DriftError):
        compare_prediction_distributions([], ok)


def _dated(n_per_month, fake_by_month, start="2017-01-01"):
    frames = []
    for i, fake in enumerate(fake_by_month):
        month = pd.Timestamp(start) + pd.DateOffset(months=i)
        frames.append(pd.DataFrame({"date": [month + pd.Timedelta(days=j % 27) for j in range(n_per_month)],
                                    "status": _statuses(n_per_month, fake, seed=i)}))
    return pd.concat(frames, ignore_index=True)


def test_prediction_drift_by_period_flags_the_shifted_month():
    df = _dated(300, [0.5, 0.5, 0.5, 0.08])
    out = prediction_drift_by_period(df, "date", "status", ("2017-01-01", "2017-02-28"),
                                     categories=["Fake", "Real", "Uncertain"])
    assert out["period"].tolist() == ["2017-01", "2017-02", "2017-03", "2017-04"]
    assert out.loc[0:2, "status"].eq("No drift").all()
    assert out.loc[3, "status"] == "Drift detected" and out.loc[3, "share_Fake"] < 0.15
    assert {"share_Fake", "share_Real", "share_Uncertain", "psi", "chi2_p_value", "n"} <= set(out.columns)


def test_by_period_handles_bad_dates_and_missing_reference():
    df = _dated(100, [0.5, 0.5])
    df["date"] = df["date"].astype(object)
    df.loc[0, "date"] = "not a date"
    out = prediction_drift_by_period(df, "date", "status", ("2017-01-01", "2017-01-31"))
    assert out.attrs["n_invalid_dates"] == 1
    with pytest.raises(DriftError, match="reference period"):
        prediction_drift_by_period(df, "date", "status", ("2010-01-01", "2010-12-31"))
    with pytest.raises(DriftError, match="missing"):
        prediction_drift_by_period(df, "nope", "status", ("2017-01-01", "2017-01-31"))


# ---------------- performance over time ----------------
def _perf_frame(spec):
    """spec: {month: (tp, fp, fn, tn)} -> rows with y_true / y_pred."""
    rows = []
    for i, (tp, fp, fn, tn) in enumerate(spec):
        d = pd.Timestamp("2017-01-15") + pd.DateOffset(months=i)
        rows += [(d, 1, 1)] * tp + [(d, 0, 1)] * fp + [(d, 1, 0)] * fn + [(d, 0, 0)] * tn
    return pd.DataFrame(rows, columns=["date", "y_true", "y_pred"])


def test_performance_values_match_hand_calculation():
    perf = performance_over_time(_perf_frame([(40, 10, 10, 40), (0, 0, 0, 50)]))
    a = perf.iloc[0]
    assert a["n"] == 100 and a["n_positive"] == 50 and a["accuracy"] == 0.8
    assert a["precision"] == 0.8 and a["recall"] == 0.8 and a["f1"] == pytest.approx(0.8)
    b = perf.iloc[1]                                                   # no positives at all
    assert b["accuracy"] == 1.0 and np.isnan(b["precision"]) and np.isnan(b["recall"]) and np.isnan(b["f1"])
    assert not perf["low_sample"].any()
    assert performance_over_time(_perf_frame([(5, 1, 1, 3)]))["low_sample"].all()


def test_performance_ignores_unlabelled_rows_and_validates_input():
    df = _perf_frame([(40, 10, 10, 40)])
    df.loc[0, "y_true"] = np.nan
    assert performance_over_time(df).iloc[0]["n"] == 99
    with pytest.raises(DriftError):
        performance_over_time(df.drop(columns="y_pred"))
    with pytest.raises(DriftError, match="No labelled"):
        performance_over_time(df.assign(y_true=np.nan))


def test_detect_degradation_rules():
    perf = performance_over_time(_perf_frame([(45, 5, 5, 45), (44, 6, 6, 44), (30, 20, 20, 30), (3, 1, 1, 2)]))
    table, info = detect_degradation(perf, baseline=0.9, drop_threshold=0.05)
    assert table["degraded"].tolist() == [False, False, True, False]     # last one: too few rows
    assert info["baseline"] == 0.9 and info["baseline_source"] == "given"
    t2, i2 = detect_degradation(perf)                                    # baseline = first usable period
    assert i2["baseline"] == pytest.approx(0.9) and "first" in i2["baseline_source"]
    assert not detect_degradation(perf, baseline=0.9, drop_threshold=0.9)[0]["degraded"].any()
    with pytest.raises(DriftError):
        detect_degradation(perf, metric="nope")


# ---------------- concept drift assessment ----------------
def test_without_labels_concept_drift_is_not_assessable():
    unl = _perf_frame([(40, 10, 10, 40)]).assign(y_true=np.nan)
    for data in (unl, None, unl.drop(columns="y_true")):
        r = assess_concept_drift(data)
        assert r["assessable"] is False and r["status"] == "Not assessable"
        assert "No verified labels" in r["reason"] and "unlabelled" in r["reason"]
        assert r["table"] is None and r["degraded_periods"] == []
    few = assess_concept_drift(_perf_frame([(5, 1, 1, 3)]))
    assert few["status"] == "Not assessable" and "Only 10 labelled rows" in few["reason"]


def test_stable_vs_degraded_vs_insufficient():
    stable = assess_concept_drift(_perf_frame([(45, 5, 5, 45)] * 4), baseline_f1=0.9)
    assert stable["assessable"] and stable["status"] == "No degradation" and stable["degraded_periods"] == []
    bad = assess_concept_drift(_perf_frame([(45, 5, 5, 45), (45, 5, 5, 45), (25, 25, 25, 25)]), baseline_f1=0.9)
    assert bad["status"] == "Performance degradation" and bad["degraded_periods"] == ["2017-03"]
    assert "WHY" in bad["note"]
    low = assess_concept_drift(pd.concat([_perf_frame([(8, 2, 2, 8)]), _perf_frame([(8, 2, 2, 8)]).assign(
        date=pd.Timestamp("2017-03-10"))]))
    assert low["status"] == "Insufficient data"


# ---------------- ADWIN (optional) ----------------
@pytest.mark.skipif(not HAS_RIVER, reason="river not installed (optional)")
def test_adwin_finds_change_in_error_rate():
    rng = np.random.default_rng(0)
    errors = np.r_[(rng.random(1500) < 0.05), (rng.random(1500) < 0.45)].astype(int)
    changes = adwin_changes(errors)
    assert changes and 1500 <= changes[0] < 1900
    assert adwin_changes((rng.random(3000) < 0.05).astype(int)) == []


@pytest.mark.skipif(not HAS_RIVER, reason="river not installed (optional)")
def test_assess_with_adwin_reports_change_points():
    rng = np.random.default_rng(1)
    flip = np.r_[(rng.random(800) < 0.05), (rng.random(800) < 0.45)]
    y_true = rng.integers(0, 2, 1600)
    df = pd.DataFrame({"date": pd.date_range("2017-01-01", periods=1600, freq="6h"),
                       "y_true": y_true, "y_pred": np.where(flip, 1 - y_true, y_true)})
    r = assess_concept_drift(df, baseline_f1=0.95, use_adwin=True)
    assert r["adwin"]["available"] and r["adwin"]["n_changes"] >= 1
    assert r["status"] == "Performance degradation"


def test_adwin_missing_package_is_a_clean_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "river", None)
    monkeypatch.setitem(sys.modules, "river.drift", None)
    with pytest.raises(DriftError, match="river"):
        adwin_changes([0, 1, 0])
    r = assess_concept_drift(_perf_frame([(45, 5, 5, 45)] * 2), baseline_f1=0.9, use_adwin=True)
    assert r["adwin"]["available"] is False and "river" in r["adwin"]["error"]
    assert r["status"] == "No degradation"                               # rest still works


# ---------------- labelled predictions ----------------
def _split(n, seed, spec):
    rng = np.random.default_rng(seed)
    base = [f"w{i}" for i in range(30)]
    rows = []
    for i in range(n):
        is_pos = rng.random() < 0.5
        words = list(rng.choice(base, 5)) + (["shocking"] if is_pos else ["council"])
        rows.append((" ".join(words), spec["positive_label"] if is_pos else spec["negative_label"]))
    return pd.DataFrame(rows, columns=["headline", spec["label_col"]])


@pytest.fixture
def predictor(tmp_path):
    spec = config.TASKS["fake"]
    data = tmp_path / "d"
    data.mkdir()
    _split(300, 1, spec).to_csv(data / spec["train_file"], index=False)
    _split(100, 2, spec).to_csv(data / spec["test_file"], index=False)
    train_task("fake", models=["logistic_regression"], cv_folds=3, tfidf_params=TF,
               classifier_params=FAST, data_dir=data, model_dir=tmp_path / "m")
    clear_predictor_cache()
    return load_predictor("fake", tmp_path / "m")


def test_labelled_predictions_pairs_labels_and_drops_invalid(predictor):
    heads = ["shocking w1", "council w2", "", None, "shocking w3", "council w4"]
    labels = ["Fake", "Real", "Fake", "Real", None, "Satire"]
    dates = ["2017-01-05", "2017-01-06", "2017-01-07", "2017-01-08", "2017-01-09", "bad date"]
    df, info = labelled_predictions(predictor, heads, labels, dates)
    assert info == {"n_input": 6, "n_invalid_headlines": 2, "n_unlabelled": 1, "n_unknown_labels": 1}
    assert list(df.index) == [0, 1, 4, 5]                                 # original positions kept
    assert df.loc[0, "y_true"] == 1.0 and df.loc[1, "y_true"] == 0.0
    assert np.isnan(df.loc[4, "y_true"]) and np.isnan(df.loc[5, "y_true"]) and pd.isna(df.loc[5, "date"])
    assert set(df["y_pred"].unique()) <= {0.0, 1.0}
    with pytest.raises(DriftError):
        labelled_predictions(predictor, heads, labels[:3])


def test_labelled_predictions_feed_the_concept_assessment(predictor):
    spec = config.TASKS["fake"]
    data = _split(200, 9, spec)
    dates = pd.Series(pd.date_range("2017-01-01", periods=200, freq="D"))
    df, _ = labelled_predictions(predictor, data["headline"], data["label"], dates)
    r = assess_concept_drift(df, baseline_f1=0.9)
    assert r["assessable"] and r["table"]["f1"].dropna().between(0, 1).all()
    unl, _ = labelled_predictions(predictor, data["headline"], [None] * 200, dates)
    assert assess_concept_drift(unl)["status"] == "Not assessable"       # no labels -> no claim


# ---------------- ISOT demo on synthetic ISOT-shaped files ----------------
def _isot_files(tmp_path):
    rng = np.random.default_rng(3)
    base = [f"w{i}" for i in range(40)]
    rows = []
    for d in pd.date_range("2016-01-01", "2018-02-01", freq="D"):
        late = d >= pd.Timestamp("2017-10-17")
        is_fake = rng.random() < (0.12 if late else 0.5)
        words = list(rng.choice(base, 6)) + (["shocking"] if is_fake else ["council"])
        if late:
            words += list(rng.choice(["rohingya", "catalan", "kurdish"], 1))
        rows.append((" ".join(words), "Fake" if is_fake else "Real", "ISOT", d.date().isoformat()))
    clean = pd.DataFrame(rows, columns=["headline", "label", "source", "date"])
    clean.to_csv(tmp_path / "fake_news_clean.csv", index=False)
    cut = pd.Timestamp("2017-10-17")
    d = pd.to_datetime(clean["date"])
    clean[d < cut].to_csv(tmp_path / "fake_news_chrono_train.csv", index=False)
    clean[d >= cut].to_csv(tmp_path / "fake_news_chrono_test.csv", index=False)
    return tmp_path


def test_isot_demo_end_to_end_on_synthetic_files(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _isot_files(data)
    out = tmp_path / "out"
    res = run_isot_demo(data, out, use_evidently=False, cv_folds=3, tfidf_params=TF)
    first_test_day = str(pd.read_csv(data / "fake_news_chrono_test.csv")["date"].min())
    assert res["cutoff_date"] == first_test_day and res["current_range"][0] == first_test_day
    assert res["current_headlines_seen_in_training"] < 0.5
    assert res["data_drift"]["status"] in ("Warning", "Drift detected")        # class mix + new words
    assert res["data_drift"]["text"]["domain_auc"] > 0.6
    pdrift = res["prediction_drift"]
    assert pdrift["shares_reference"]["Fake"] > pdrift["shares_current"]["Fake"]
    assert res["concept_drift"]["assessable"] is True
    assert res["concept_drift"]["status"] in ("No degradation", "Performance degradation")
    for f in ("isot_data_drift_numeric.csv", "isot_prediction_drift_by_period.csv",
              "isot_concept_performance.csv", "isot_drift_summary.json"):
        assert (out / f).is_file()
    summary = json.loads((out / "isot_drift_summary.json").read_text())
    assert summary["cutoff_date"] == first_test_day and "concept_status" in summary


def test_isot_demo_range_errors(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _isot_files(data)
    with pytest.raises(DriftError, match="no rows"):
        run_isot_demo(data, tmp_path / "o", reference=("2001-01-01", "2001-12-31"), use_evidently=False,
                      cv_folds=3, tfidf_params=TF)
    with pytest.raises(DriftError, match="START|look like"):
        dd._parse_range("2016-01-01")