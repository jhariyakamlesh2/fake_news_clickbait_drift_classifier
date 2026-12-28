import numpy as np
import pandas as pd
import pytest

import config
from src import drift_detection as dd
from src.drift_detection import (
    DriftError, DriftThresholds, ks_result, numeric_drift_report, psi, psi_level,
    run_data_drift, run_evidently_drift, summarize_numeric_drift, text_drift_report,
)
from src.feature_engineering import extract_features

RNG = np.random.default_rng(0)
VOCAB_A = [f"alpha{i}" for i in range(60)]
VOCAB_B = [f"beta{i}" for i in range(60)]


def _headlines(n, vocab, lo=6, hi=10, seed=0, upper=False, bang=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        h = " ".join(rng.choice(vocab, rng.integers(lo, hi + 1)))
        h = h.upper() if upper else h
        out.append(h + ("!!!" if bang else ""))
    return out


# ---------------- PSI ----------------
def test_psi_identical_and_same_distribution_is_tiny():
    a = RNG.normal(0, 1, 5000)
    assert psi(a, a) == pytest.approx(0.0, abs=1e-12)
    assert psi(a, RNG.normal(0, 1, 5000)) < 0.05


def test_psi_grows_with_shift_and_is_non_negative():
    a = RNG.normal(0, 1, 5000)
    small, big = psi(a, a + 0.3), psi(a, a + 2.0)
    assert 0 <= small < big and big > 0.25


def test_psi_constant_reference_and_discrete_counts():
    assert psi([5] * 100, [5] * 100) == pytest.approx(0.0, abs=1e-12)
    assert psi([5] * 100, [9] * 100) > 1.0                       # everything moved
    ref = np.r_[np.zeros(980), np.ones(20)]                        # 98% zeros (like '!' counts)
    cur = np.r_[np.zeros(800), np.ones(150), np.full(50, 2)]
    assert psi(ref, cur) > 0.25


def test_psi_ignores_nan_inf_and_rejects_empty_or_bad_bins():
    a = np.r_[RNG.normal(0, 1, 500), np.nan, np.inf]
    assert np.isfinite(psi(a, a))
    with pytest.raises(DriftError):
        psi([], [1, 2, 3])
    with pytest.raises(DriftError):
        psi([1, 2, 3], [np.nan, np.nan])
    with pytest.raises(DriftError):
        psi([1, 2, 3], [1, 2, 3], bins=1)


def test_psi_levels_follow_thresholds():
    assert psi_level(0.05) == "stable" and psi_level(0.15) == "moderate" and psi_level(0.3) == "high"
    assert psi_level(0.3, DriftThresholds(psi_high=0.5, psi_moderate=0.4)) == "stable"


# ---------------- KS ----------------
def test_ks_detects_shift_not_noise():
    a = RNG.normal(0, 1, 2000)
    d0, p0 = ks_result(a, RNG.normal(0, 1, 2000))
    d1, p1 = ks_result(a, RNG.normal(1, 1, 2000))
    assert p0 > 0.01 and d0 < 0.1 and p1 < 1e-10 and d1 > 0.3


# ---------------- numeric report ----------------
def _feat(n, seed=0, shift=False):
    h = _headlines(n, VOCAB_A, seed=seed) if not shift else \
        _headlines(n, VOCAB_A + VOCAB_B, lo=14, hi=20, seed=seed, upper=True, bang=True)
    return extract_features(h)


def test_numeric_report_columns_and_stable_data():
    rep = numeric_drift_report(_feat(400, 1), _feat(400, 2))
    assert list(rep["feature"]) == dd.MONITORED_FEATURES
    for col in ("psi", "psi_level", "ks_statistic", "ks_p_value", "status", "drifted", "ref_mean", "cur_mean"):
        assert col in rep.columns
    assert rep["status"].eq("stable").all()
    s = summarize_numeric_drift(rep)
    assert s["status"] == "No drift" and s["drift_score"] == 0.0


def test_numeric_report_detects_shifted_features():
    rep = numeric_drift_report(_feat(400, 1), _feat(400, 2, shift=True))
    by = rep.set_index("feature")
    for f in ("word_count", "char_length", "uppercase_ratio", "exclamation_count"):
        assert by.loc[f, "drifted"], f
    s = summarize_numeric_drift(rep)
    assert s["status"] == "Drift detected" and s["drift_score"] >= 0.5
    assert "word_count" in s["drifted_features"]


def test_numeric_report_is_reproducible_and_validates_columns():
    a, b = _feat(300, 1), _feat(300, 2, shift=True)
    pd.testing.assert_frame_equal(numeric_drift_report(a, b), numeric_drift_report(a, b))
    with pytest.raises(DriftError):
        numeric_drift_report(a.drop(columns="word_count"), b)


def test_few_rows_gives_insufficient_data_status():
    rep = numeric_drift_report(_feat(10, 1), _feat(10, 2, shift=True))
    assert rep["low_sample"].all()
    assert summarize_numeric_drift(rep)["status"] == "Insufficient data"


def test_custom_thresholds_change_decisions():
    a, b = _feat(400, 1), _feat(400, 2, shift=True)
    lenient = DriftThresholds(psi_high=1e6, psi_moderate=1e6, ks_min_statistic=2.0)
    rep = numeric_drift_report(a, b, thresholds=lenient)
    assert rep["status"].eq("stable").all()
    assert summarize_numeric_drift(rep, lenient)["status"] == "No drift"


def test_warning_status_for_moderate_shift():
    ref = pd.DataFrame({"word_count": RNG.normal(10, 2, 3000)})
    cur = pd.DataFrame({"word_count": RNG.normal(10.9, 2, 3000)})
    rep = numeric_drift_report(ref, cur, ["word_count"])
    assert rep.loc[0, "status"] in ("warning", "drift")


def test_ks_effect_size_guard_prevents_alarm_on_tiny_shift():
    ref = pd.DataFrame({"word_count": RNG.normal(10, 2, 50000)})
    cur = pd.DataFrame({"word_count": RNG.normal(10.05, 2, 50000)})   # tiny but 'significant'
    row = numeric_drift_report(ref, cur, ["word_count"]).iloc[0]
    assert row["ks_p_value"] < 0.05 and row["ks_statistic"] < 0.1
    assert row["ks_drift"] is False or row["ks_drift"] == False       # noqa: E712
    assert row["status"] == "stable"


# ---------------- text drift ----------------
def test_text_drift_same_distribution_is_no_drift():
    r = text_drift_report(_headlines(400, VOCAB_A, seed=1), _headlines(400, VOCAB_A, seed=2))
    assert r["status"] == "No drift" and r["domain_auc"] < 0.6
    assert r["oov_increase"] < 0.05


def test_text_drift_new_vocabulary_is_detected_and_explained():
    r = text_drift_report(_headlines(400, VOCAB_A, seed=1), _headlines(400, VOCAB_B, seed=2))
    assert r["status"] == "Drift detected" and r["domain_auc"] > 0.9
    assert r["oov_increase"] > 0.5
    assert any(t.startswith("beta") for t in r["terms_more_in_current"])
    assert any(t.startswith("alpha") for t in r["terms_more_in_reference"])
    assert r["drifted_terms"]["psi"].is_monotonic_decreasing and len(r["drifted_terms"]) <= 15


def test_text_drift_needs_enough_text():
    with pytest.raises(DriftError, match="at least"):
        text_drift_report(_headlines(5, VOCAB_A), _headlines(400, VOCAB_A))
    with pytest.raises(DriftError):
        text_drift_report(["the of and"] * 100, _headlines(100, VOCAB_A))   # all stop-words


# ---------------- Evidently ----------------
def test_evidently_report_and_html(tmp_path):
    out = tmp_path / "ev.html"
    r = run_evidently_drift(_feat(300, 1), _feat(300, 2, shift=True), dd.MONITORED_FEATURES, html_path=out)
    assert r["available"] and out.is_file() and out.stat().st_size > 1000
    assert r["drifted_columns_count"] >= 3 and 0 <= r["drifted_columns_share"] <= 1
    cols = {c["column"]: c for c in r["columns"]}
    assert cols["word_count"]["drifted"] is True


def test_evidently_falls_back_to_legacy_api(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("new API broke")
    monkeypatch.setattr(dd, "_evidently_new", boom)
    r = run_evidently_drift(_feat(300, 1), _feat(300, 2, shift=True), ["word_count", "char_length"])
    assert r["api"] == "evidently.legacy" and r["drifted_columns_count"] >= 1


def test_evidently_failure_is_reported_not_raised(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("nope")
    monkeypatch.setattr(dd, "_evidently_new", boom)
    monkeypatch.setattr(dd, "_evidently_legacy", boom)
    with pytest.raises(DriftError, match="Evidently could not run"):
        run_evidently_drift(_feat(50, 1), _feat(50, 2), ["word_count"])
    res = run_data_drift(_headlines(100, VOCAB_A, seed=1), _headlines(100, VOCAB_A, seed=2),
                         use_text=False)
    assert res["evidently"]["available"] is False and "error" in res["evidently"]
    assert res["status"] in ("No drift", "Warning")             # the rest still worked


# ---------------- end to end ----------------
def test_run_data_drift_no_drift_and_drift():
    ok = run_data_drift(_headlines(400, VOCAB_A, seed=1), _headlines(400, VOCAB_A, seed=2),
                        use_evidently=False)
    assert ok["status"] == "No drift" and ok["drift_score"] == 0.0
    bad = run_data_drift(_headlines(400, VOCAB_A, seed=1),
                         _headlines(400, VOCAB_A + VOCAB_B, lo=14, hi=20, seed=2, upper=True, bang=True),
                         use_evidently=False)
    assert bad["status"] == "Drift detected" and bad["drift_score"] > 0.5
    for key in ("numeric", "numeric_summary", "reference_stats", "current_stats", "text",
                "thresholds", "limitations", "n_reference", "n_current"):
        assert key in bad
    assert list(bad["reference_stats"].index) == dd.MONITORED_FEATURES
    assert bad["limitations"] and bad["thresholds"]["psi_high"] == config.PSI_THRESHOLD_HIGH


def test_run_data_drift_input_errors():
    good = _headlines(100, VOCAB_A)
    with pytest.raises(DriftError, match="reference"):
        run_data_drift(None, good)
    with pytest.raises(DriftError, match="reference"):
        run_data_drift([], good)
    with pytest.raises(DriftError, match="current"):
        run_data_drift(good, [])
    with pytest.raises(DriftError, match="current"):
        run_data_drift(good, [None, "", "   ", np.nan])
    with pytest.raises(DriftError, match="headline"):
        run_data_drift(good, pd.DataFrame({"title": good}))


def test_run_data_drift_accepts_dataframe_and_dirty_rows():
    ref = pd.DataFrame({"headline": _headlines(200, VOCAB_A, seed=1) + [None, "", "  "]})
    cur = pd.DataFrame({"headline": _headlines(200, VOCAB_A, seed=2) + [np.nan]})
    res = run_data_drift(ref, cur, use_evidently=False)
    assert res["n_reference"] == 200 and res["n_current"] == 200


def test_run_data_drift_odd_text_and_tiny_data():
    odd = ["भारत ने मैच जीता", "这是一个新闻标题", "x" * 5000, "!!! ???", "Plain headline"] * 20
    res = run_data_drift(odd, odd, use_evidently=False)
    assert res["status"] in ("No drift", "Warning")
    tiny = run_data_drift(["a b c", "d e f"], ["g h i", "j k l"], use_evidently=False)
    assert tiny["status"] == "Insufficient data" and "error" in tiny["text"]


def test_run_data_drift_is_deterministic_and_samples_large_inputs():
    a, b = _headlines(300, VOCAB_A, seed=1), _headlines(300, VOCAB_B, seed=2)
    r1 = run_data_drift(a, b, use_evidently=False, max_rows=150)
    r2 = run_data_drift(a, b, use_evidently=False, max_rows=150)
    assert r1["n_reference"] == 150 == r1["n_current"]
    pd.testing.assert_frame_equal(r1["numeric"], r2["numeric"])
    assert r1["text"]["domain_auc"] == r2["text"]["domain_auc"]


def test_run_data_drift_with_evidently_html(tmp_path):
    out = tmp_path / "d" / "r.html"
    res = run_data_drift(_headlines(200, VOCAB_A, seed=1), _headlines(200, VOCAB_B, seed=2),
                         use_text=False, evidently_html_path=out)
    assert res["evidently"]["available"] and out.is_file()


def _zipf_headlines(n, seed, n_words=3000, length=8):
    """Long-tailed vocabulary like real headlines: many rare words."""
    rng = np.random.default_rng(seed)
    p = 1.0 / np.arange(1, n_words + 1)
    p /= p.sum()
    words = np.array([f"w{i}" for i in range(n_words)])
    return [" ".join(rng.choice(words, length, p=p)) for _ in range(n)]


def test_oov_baseline_is_fair_on_long_tailed_vocabulary():
    # Same distribution => no drift, even though many words are naturally unseen.
    r = text_drift_report(_zipf_headlines(800, 1), _zipf_headlines(800, 2))
    assert r["oov_rate_reference"] > 0.05                     # natural OOV is substantial here
    assert abs(r["oov_increase"]) < 0.05
    assert r["status"] == "No drift"