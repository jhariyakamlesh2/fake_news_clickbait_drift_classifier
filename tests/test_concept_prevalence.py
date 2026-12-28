"""Concept-drift checks that must not be fooled by a change in the class mix."""
import json

import numpy as np
import pandas as pd
import pytest

from src.drift_detection import assess_concept_drift, performance_over_time, run_isot_demo

TF = {"min_df": 1}


def _perf_frame(spec):
    """spec: list of (tp, fp, fn, tn), one tuple per month -> rows with y_true / y_pred."""
    rows = []
    for i, (tp, fp, fn, tn) in enumerate(spec):
        d = pd.Timestamp("2017-01-15") + pd.DateOffset(months=i)
        rows += [(d, 1, 1)] * tp + [(d, 0, 1)] * fp + [(d, 1, 0)] * fn + [(d, 0, 0)] * tn
    return pd.DataFrame(rows, columns=["date", "y_true", "y_pred"])


def _isot_files(tmp_path):
    """Small ISOT-shaped files: ~50% Fake before 2017-10-17, ~12% Fake after, new words later."""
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
    cut, dates = pd.Timestamp("2017-10-17"), pd.to_datetime(clean["date"])
    clean[dates < cut].to_csv(tmp_path / "fake_news_chrono_train.csv", index=False)
    clean[dates >= cut].to_csv(tmp_path / "fake_news_chrono_test.csv", index=False)


# Same classifier quality everywhere: sensitivity 0.95, specificity ~0.97
BALANCED = (475, 15, 25, 485)     # 50% positives  -> F1 0.960, balanced accuracy 0.960
RARE_POS = (114, 26, 6, 854)      # 12% positives  -> F1 0.877, balanced accuracy 0.960 (precision falls)
WEAK = (300, 15, 200, 485)        # 50% positives, sensitivity only 0.60 -> a REAL loss of quality
BASELINE = dict(baseline_f1=0.9596, baseline_balanced_accuracy=0.96, baseline_prevalence=0.5)


def test_performance_table_has_prevalence_independent_columns():
    perf = performance_over_time(_perf_frame([(40, 10, 10, 40), (0, 0, 0, 50)]))
    a, b = perf.iloc[0], perf.iloc[1]
    assert a["recall"] == 0.8 and a["recall_negative"] == 0.8 and a["balanced_accuracy"] == pytest.approx(0.8)
    assert a["prevalence"] == 0.5
    assert b["prevalence"] == 0.0 and b["recall_negative"] == 1.0
    assert np.isnan(b["recall"]) and np.isnan(b["balanced_accuracy"])          # undefined, not 0


def test_balanced_accuracy_is_the_mean_of_the_two_recalls_not_precision():
    # precision is 0.5 here, but both recalls are 1.0 -> balanced accuracy must be 1.0
    perf = performance_over_time(_perf_frame([(10, 10, 0, 980)]))
    assert perf.iloc[0]["precision"] == 0.5 and perf.iloc[0]["balanced_accuracy"] == pytest.approx(
        (1.0 + 980 / 990) / 2)


def test_f1_drop_caused_only_by_rarer_positives_is_explained():
    r = assess_concept_drift(_perf_frame([RARE_POS] * 3), **BASELINE)
    assert r["by_metric"]["f1"]["status"] == "Performance degradation"            # F1 verdict unchanged
    assert r["by_metric"]["balanced_accuracy"]["status"] == "No degradation"      # quality is the same
    warning = r["prevalence_warning"]
    assert warning and "50%" in warning and "12%" in warning
    assert r["table_balanced_accuracy"]["degraded"].sum() == 0


def test_real_quality_loss_is_flagged_by_both_metrics_without_a_prevalence_note():
    r = assess_concept_drift(_perf_frame([WEAK] * 3), **BASELINE)
    assert r["by_metric"]["f1"]["status"] == "Performance degradation"
    assert r["by_metric"]["balanced_accuracy"]["status"] == "Performance degradation"
    assert r["prevalence_warning"] is None


def test_unchanged_model_and_mix_is_stable_on_every_metric():
    r = assess_concept_drift(_perf_frame([BALANCED] * 3), **BASELINE)
    assert {v["status"] for v in r["by_metric"].values()} == {"No degradation"}
    assert r["prevalence_warning"] is None


def test_optional_baselines_can_be_left_out():
    r = assess_concept_drift(_perf_frame([RARE_POS] * 2), baseline_f1=0.96)
    assert list(r["by_metric"]) == ["f1"]
    assert r["table_balanced_accuracy"] is None and r["prevalence_warning"] is None


def test_new_result_keys_exist_even_when_not_assessable():
    r = assess_concept_drift(None)
    assert r["by_metric"] == {} and r["prevalence_warning"] is None and r["table_balanced_accuracy"] is None


def test_demo_reports_both_baselines_and_the_prevalence_note(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    _isot_files(data)
    res = run_isot_demo(data, tmp_path / "out", use_evidently=False, cv_folds=3, tfidf_params=TF)
    assert 0 < res["baseline_cv_balanced_accuracy"] <= 1 and 0.3 < res["baseline_prevalence"] < 0.7
    cd = res["concept_drift"]
    assert set(cd["by_metric"]) == {"f1", "balanced_accuracy"}
    assert cd["prevalence_warning"]                       # 50% -> 12% in the synthetic data too
    summary = json.loads((tmp_path / "out" / "isot_drift_summary.json").read_text())
    assert set(summary["concept_status_by_metric"]) == {"f1", "balanced_accuracy"}
    assert summary["concept_prevalence_warning"]