import pandas as pd
import pytest

import config
from src.data_cleaning import (
    CLICKBAIT_LABELS, clean_dataset, compute_dataset_version,
    quality_report, save_processed,
)
from src.data_loader import DatasetError


def _df(rows):
    return pd.DataFrame(rows, columns=["headline", "clickbait"])


def test_removes_empty_and_missing_headlines():
    df = _df([("Good headline here", "Clickbait"), ("", "Clickbait"),
              (None, "Clickbait"), ("   ", "Non-Clickbait"), ("ab", "Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 1
    assert rep["removed"]["empty_headline"] == 4


def test_invalid_and_missing_labels_removed_not_guessed():
    df = _df([("A real headline", "Clickbait"), ("Another one here", "maybe"),
              ("Third one here", None)])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 1
    assert rep["removed"]["invalid_label"] == 2


def test_duplicates_ignore_case_punctuation_and_spaces():
    df = _df([("Breaking: Markets Rally!", "Non-Clickbait"),
              ("breaking markets rally", "Non-Clickbait"),
              ("  BREAKING  MARKETS RALLY ", "Non-Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 1
    assert rep["removed"]["duplicate"] == 2


def test_conflicting_labels_all_removed():
    df = _df([("Same headline text", "Clickbait"),
              ("same headline text", "Non-Clickbait"),
              ("Different one here", "Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 1
    assert rep["removed"]["conflicting_labels"] == 2


def test_too_long_headline_removed_not_truncated():
    df = _df([("a" * (config.DROP_HEADLINE_CHARS + 1), "Clickbait"),
              ("Normal headline here", "Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert out["headline"].tolist() == ["Normal headline here"]
    assert rep["removed"]["too_long"] == 1


def test_headline_exactly_at_limit_is_kept():
    h = "a" * config.DROP_HEADLINE_CHARS
    out, rep = clean_dataset(_df([(h, "Clickbait")]), "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 1 and rep["removed"]["too_long"] == 0


def test_scraped_boilerplate_removed_even_if_short():
    df = _df([("Sections Shows Live Yahoo!-ABC News Network | \u00a9 2017 ABC News", "Clickbait"),
              ("Site name. ALL RIGHTS RESERVED.", "Non-Clickbait"),
              ("Mayor opens new bridge today", "Non-Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert out["headline"].tolist() == ["Mayor opens new bridge today"]
    assert rep["removed"]["boilerplate"] == 2


def test_report_numbers_add_up():
    df = _df([("Good headline one", "Clickbait"), ("", "Clickbait"),
              ("Bad label headline", "maybe"), ("Dup headline here", "Clickbait"),
              ("dup headline here!", "Clickbait"), ("Conflict headline", "Clickbait"),
              ("conflict headline", "Non-Clickbait"), ("x" * 400, "Clickbait"),
              ("(c) All rights reserved", "Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert rep["rows_out"] == 2
    assert rep["rows_in"] - sum(rep["removed"].values()) == rep["rows_out"]


def test_missing_label_column_raises():
    with pytest.raises(DatasetError):
        clean_dataset(pd.DataFrame({"headline": ["x y z"]}), "clickbait", CLICKBAIT_LABELS)


def test_non_english_headlines_survive():
    df = _df([("भारत ने मैच जीता", "Non-Clickbait"), ("这是一个新闻标题", "Non-Clickbait")])
    out, rep = clean_dataset(df, "clickbait", CLICKBAIT_LABELS)
    assert len(out) == 2
    assert rep["removed"]["duplicate"] == 0


def test_all_rows_removed_raises():
    with pytest.raises(DatasetError):
        clean_dataset(_df([("", "Clickbait"), (None, "Clickbait")]),
                      "clickbait", CLICKBAIT_LABELS)


def test_dataset_version_is_deterministic():
    df = _df([("Some headline here", "Clickbait")])
    assert compute_dataset_version(df) == compute_dataset_version(df.copy())


def test_dataset_version_changes_with_data():
    a = _df([("Some headline here", "Clickbait")])
    b = _df([("Some other headline", "Clickbait")])
    assert compute_dataset_version(a) != compute_dataset_version(b)


def test_quality_report_basic():
    df = _df([("Hello world", "Clickbait"), ("Hello world!", "Clickbait"),
              ("Other one here", "Non-Clickbait")])
    r = quality_report(df, "clickbait")
    assert r["rows"] == 3
    assert r["duplicate_headlines"] == 1
    assert r["class_distribution"] == {"Clickbait": 2, "Non-Clickbait": 1}
    assert r["imbalance_ratio"] == 2.0


def test_save_processed_writes_csv(tmp_path):
    df = _df([("a b c", "Clickbait")])
    path, version = save_processed(df, "t", tmp_path)
    assert path.exists()
    assert len(pd.read_csv(path)) == 1
    assert len(version) == 10