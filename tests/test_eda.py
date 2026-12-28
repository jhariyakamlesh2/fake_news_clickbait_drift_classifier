import pandas as pd
import pytest

from src.data_loader import DatasetError
from src.eda import (
    headline_style_by_label, long_headlines, monthly_label_counts,
    plot_class_distribution, top_distinguishing_tokens,
)


def _df():
    rows = []
    for i in range(60):
        rows.append((f"Trump says policy number {i}", "Real", "2016-01-15"))
        rows.append((f"WATCH: shocking video number {i}?", "Fake", "2017-03-10"))
    return pd.DataFrame(rows, columns=["headline", "label", "date"])


def test_style_table_finds_gap():
    t = headline_style_by_label(_df(), "label")
    assert t.loc["ends_with_question", "Fake"] == 100.0
    assert t.loc["ends_with_question", "Real"] == 0.0
    assert t.loc["has_all_caps_word", "gap_points"] == 100.0


def test_top_tokens_separate_classes():
    res = top_distinguishing_tokens(_df(), "label", n=5, min_df=5)
    assert "says" in res["Real"]["token"].tolist()
    assert "watch" in res["Fake"]["token"].tolist()


def test_top_tokens_needs_two_classes():
    with pytest.raises(DatasetError):
        top_distinguishing_tokens(_df().assign(label="Fake"), "label")


def test_top_tokens_empty_vocab_raises():
    df = pd.DataFrame({"headline": ["a b", "c d"], "label": ["x", "y"]})
    with pytest.raises(DatasetError):
        top_distinguishing_tokens(df, "label", min_df=50)


def test_long_headlines_found():
    df = pd.DataFrame({"headline": ["short one", "x" * 400]})
    assert len(long_headlines(df)) == 1


def test_monthly_counts_and_no_dates():
    m = monthly_label_counts(_df(), "label")
    assert m.loc["2016-01", "Real"] == 60 and m.loc["2017-03", "Fake"] == 60
    with pytest.raises(DatasetError):
        monthly_label_counts(_df().assign(date=None), "label")


def test_plot_saved(tmp_path):
    p = plot_class_distribution(_df(), "label", "t", tmp_path / "a.png")
    assert p.exists() and p.stat().st_size > 0