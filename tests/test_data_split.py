import pandas as pd
import pytest

from src.data_loader import DatasetError
from src.data_split import (
    check_overlap, chronological_split, split_summary, stratified_split,
)


def _df(n=200, frac_pos=0.3):
    npos = int(n * frac_pos)
    return pd.DataFrame({
        "headline": [f"headline number {i}" for i in range(n)],
        "label": ["Fake"] * npos + ["Real"] * (n - npos),
        "date": pd.date_range("2016-01-01", periods=n, freq="D").astype(str),
    })


def test_stratified_keeps_class_share():
    tr, te = stratified_split(_df(), "label", test_size=0.2)
    assert len(tr) == 160 and len(te) == 40
    assert abs((tr["label"] == "Fake").mean() - 0.3) < 0.02
    assert abs((te["label"] == "Fake").mean() - 0.3) < 0.03


def test_stratified_is_reproducible_and_disjoint():
    a_tr, a_te = stratified_split(_df(), "label", seed=7)
    b_tr, b_te = stratified_split(_df(), "label", seed=7)
    assert a_tr["headline"].tolist() == b_tr["headline"].tolist()
    assert set(a_tr["headline"]).isdisjoint(set(a_te["headline"]))


def test_stratified_errors():
    with pytest.raises(DatasetError):
        stratified_split(_df().drop(columns="label"), "label")
    with pytest.raises(DatasetError):
        stratified_split(_df().assign(label="Fake"), "label")      # one class
    with pytest.raises(DatasetError):
        stratified_split(_df(), "label", test_size=1.5)
    tiny = pd.DataFrame({"headline": ["a b c", "d e f", "g h i"], "label": ["Fake", "Real", "Real"]})
    with pytest.raises(DatasetError):
        stratified_split(tiny, "label")                            # 1 Fake row


def test_chronological_no_time_leak():
    tr, te, info = chronological_split(_df(), "date", test_size=0.2)
    assert tr["date"].max() < te["date"].min()
    assert abs(len(te) / 200 - 0.2) < 0.02
    assert info["cutoff_date"] == te["date"].min().date().isoformat()


def test_chronological_drops_invalid_dates():
    df = _df()
    df.loc[0:4, "date"] = ["not a date", None, "", "2016-13-45", "??"]
    tr, te, info = chronological_split(df, "date")
    assert info["rows_dropped_missing_date"] == 5
    assert len(tr) + len(te) == 195


def test_chronological_same_day_not_split():
    df = _df(100)
    df["date"] = ["2016-01-01"] * 50 + ["2016-01-02"] * 50
    tr, te, _ = chronological_split(df, "date", test_size=0.3)
    assert set(tr["date"].dt.date).isdisjoint(set(te["date"].dt.date))


def test_chronological_errors():
    with pytest.raises(DatasetError):
        chronological_split(_df().assign(date=None), "date")
    with pytest.raises(DatasetError):
        chronological_split(_df().assign(date="2016-01-01"), "date")   # single day


def test_overlap_detects_case_and_punctuation():
    a = pd.DataFrame({"headline": ["Hello World!", "Other one"]})
    b = pd.DataFrame({"headline": ["hello   world", "New thing"]})
    assert check_overlap(a, b) == 1


def test_summary_warns_on_missing_class_and_shift():
    df = _df()
    tr = df[df["label"] == "Real"]
    te = df[df["label"] == "Fake"]
    s = split_summary(tr, te, "label")
    assert any("absent from the train" in w for w in s["warnings"])
    assert any("absent from the test" in w for w in s["warnings"])


def test_summary_clean_split_has_no_warnings():
    tr, te = stratified_split(_df(), "label")
    s = split_summary(tr, te, "label")
    assert s["warnings"] == [] and s["overlap_train_test"] == 0