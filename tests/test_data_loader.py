"""Tests for src/data_loader.py (use tiny temporary files, not real datasets)."""
import pandas as pd
import pytest

import config
from src.data_loader import (
    DatasetError, read_csv_safe, validate_columns,
    normalize_labels, load_clickbait_data,
)


def test_missing_file_raises(tmp_path):
    with pytest.raises(DatasetError):
        read_csv_safe(tmp_path / "nope.csv")


def test_wrong_extension_raises(tmp_path):
    f = tmp_path / "data.txt"
    f.write_text("a,b\n1,2\n")
    with pytest.raises(DatasetError):
        read_csv_safe(f)


def test_empty_file_raises(tmp_path):
    f = tmp_path / "empty.csv"
    f.write_text("")
    with pytest.raises(DatasetError):
        read_csv_safe(f)


def test_header_only_raises(tmp_path):
    f = tmp_path / "header.csv"
    f.write_text("headline,label\n")
    with pytest.raises(DatasetError):
        read_csv_safe(f)


def test_size_limit(tmp_path):
    f = tmp_path / "big.csv"
    f.write_text("headline,label\nhello,1\n")
    with pytest.raises(DatasetError):
        read_csv_safe(f, max_mb=0.000001)


def test_columns_are_normalised(tmp_path):
    f = tmp_path / "ok.csv"
    f.write_text(" Headline ,LABEL\nhi,1\n")
    df = read_csv_safe(f)
    assert list(df.columns) == ["headline", "label"]


def test_latin1_fallback(tmp_path):
    f = tmp_path / "latin.csv"
    f.write_bytes("headline,label\ncaf\xe9 opens,1\n".encode("latin-1"))
    df = read_csv_safe(f)
    assert "caf" in df.loc[0, "headline"]


def test_validate_columns_missing():
    df = pd.DataFrame({"headline": ["a"]})
    with pytest.raises(DatasetError):
        validate_columns(df, ["headline", "label"])


def test_unknown_labels_become_nan():
    s = pd.Series(["clickbait", "news", "maybe", 1, 0.0])
    out = normalize_labels(s, config.CLICKBAIT_LABEL_MAP)
    assert out.tolist()[:2] == ["Clickbait", "Non-Clickbait"]
    assert pd.isna(out.iloc[2])          # 'maybe' is NOT guessed
    assert out.iloc[3] == "Clickbait"
    assert out.iloc[4] == "Non-Clickbait"


def test_load_clickbait_merges_both_schemas(tmp_path):
    (tmp_path / "train1.csv").write_text("headline,clickbait\nYou won't believe this,1\nCity budget passed,0\n")
    (tmp_path / "train2.csv").write_text("label,title\nnews,Markets close higher\nclickbait,10 Tricks\n")
    df = load_clickbait_data(tmp_path)
    assert list(df.columns) == ["headline", "clickbait", "source", "date"]
    assert len(df) == 4
    assert df["clickbait"].isna().sum() == 0
    assert set(df["source"]) == {"train1.csv", "train2.csv"}


def test_load_clickbait_missing_columns(tmp_path):
    (tmp_path / "train1.csv").write_text("text,clickbait\nhi,1\n")
    (tmp_path / "train2.csv").write_text("label,title\nnews,x\n")
    with pytest.raises(DatasetError):
        load_clickbait_data(tmp_path)