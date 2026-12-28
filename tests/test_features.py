import io

import joblib
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from sklearn.naive_bayes import MultinomialNB

import config
from src.feature_engineering import (
    CLICKBAIT_PHRASES, FEATURE_NAMES, SENSATIONAL_WORDS, build_feature_transformer,
    detect_keywords, extract_features, feature_config, features_matrix,
    sentiment_available,
)

EXAMPLE = "Scientists Discover a Secret Food That Can Make You Live 150 Years!"
needs_vader = pytest.mark.skipif(not sentiment_available(), reason="VADER lexicon missing")


# ---------- shape and safety ----------
def test_single_headline_gives_one_row_with_all_features_in_order():
    df = extract_features(EXAMPLE)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == FEATURE_NAMES and len(df) == 1
    assert len(FEATURE_NAMES) == 12


@pytest.mark.parametrize("bad", [None, "", "   ", np.nan, float("nan")])
def test_empty_or_missing_headline_gives_zeros_not_nan(bad):
    df = extract_features(bad)
    assert len(df) == 1
    assert not df.isna().any().any()
    assert (df.iloc[0] == 0).all()


def test_empty_list_gives_empty_dataframe_with_columns():
    df = extract_features([])
    assert len(df) == 0 and list(df.columns) == FEATURE_NAMES


def test_list_and_series_input_and_index_kept():
    s = pd.Series(["Plain headline", None, EXAMPLE], index=[10, 20, 30])
    df = extract_features(s)
    assert list(df.index) == [10, 20, 30]
    assert df.loc[20].sum() == 0
    assert len(extract_features(list(s))) == 3


def test_very_long_headline_and_non_english_do_not_crash():
    assert extract_features("word " * 3000)["char_length"].iloc[0] <= config.MAX_HEADLINE_CHARS
    hi = extract_features("भारत ने मैच जीता").iloc[0]
    assert hi["word_count"] == 4 and hi["special_character_count"] == 0
    assert hi["uppercase_ratio"] == 0.0
    assert extract_features("这是一个新闻标题")["char_length"].iloc[0] == 8


# ---------- individual features ----------
def test_values_for_example_headline():
    r = extract_features(EXAMPLE).iloc[0]
    letters = [c for c in EXAMPLE if c.isalpha()]
    assert r["word_count"] == 12 and r["char_length"] == len(EXAMPLE)
    assert r["uppercase_ratio"] == pytest.approx(sum(c.isupper() for c in letters) / len(letters))
    assert r["exclamation_count"] == 1 and r["question_count"] == 0
    assert r["digit_count"] == 3 and r["special_character_count"] == 1
    assert r["sensational_word_count"] >= 1          # 'Secret'
    assert r["first_person_word_count"] == 0
    assert -1 <= r["sentiment_score"] <= 1


def test_uppercase_ratio_edge_cases():
    assert extract_features("ALL CAPS HEADLINE")["uppercase_ratio"].iloc[0] == 1.0
    assert extract_features("123 !!!")["uppercase_ratio"].iloc[0] == 0.0
    assert extract_features("lower case")["uppercase_ratio"].iloc[0] == 0.0


def test_exclamation_and_question_counts_including_fullwidth():
    r = extract_features("Really?? Wow!!! \uff01").iloc[0]
    assert r["question_count"] == 2 and r["exclamation_count"] == 4


def test_first_person_words_but_not_US():
    assert extract_features("I think we should tell my friends")["first_person_word_count"].iloc[0] == 3
    assert extract_features("US economy grows")["first_person_word_count"].iloc[0] == 0
    assert extract_features("I'm sure we're ready")["first_person_word_count"].iloc[0] == 2


def test_sensational_words_counted_with_plurals_and_case():
    r = extract_features("SHOCKING secrets exposed in explosive scandal").iloc[0]
    assert r["sensational_word_count"] == 5     # shocking secrets exposed explosive scandal


def test_clickbait_phrases_longest_match_first():
    r = extract_features("You won't believe what happened next").iloc[0]
    assert r["clickbait_keyword_count"] == 2          # 'you won't believe' + 'what happened next'
    assert extract_features("10 reasons why this works")["clickbait_keyword_count"].iloc[0] == 1


def test_neutral_headline_has_no_keyword_hits():
    r = extract_features("City council approves annual budget").iloc[0]
    assert r["sensational_word_count"] == 0 and r["clickbait_keyword_count"] == 0


def test_word_boundaries_prevent_partial_matches():
    assert extract_features("Hackathon organisers thing")["clickbait_keyword_count"].iloc[0] == 0


def test_lexicons_do_not_overlap_and_have_no_duplicates():
    assert not (set(SENSATIONAL_WORDS) & set(CLICKBAIT_PHRASES))
    assert len(set(SENSATIONAL_WORDS)) == len(SENSATIONAL_WORDS)
    assert len(set(CLICKBAIT_PHRASES)) == len(CLICKBAIT_PHRASES)


@needs_vader
def test_sentiment_direction_and_range():
    pos = extract_features("Wonderful amazing great day for everyone")["sentiment_score"].iloc[0]
    neg = extract_features("Terrible awful horrible day for everyone")["sentiment_score"].iloc[0]
    assert pos > 0.3 and neg < -0.3


@needs_vader
def test_sentiment_ignores_caps_and_exclamation_style():
    a = extract_features("GREAT NEWS!!!")["sentiment_score"].iloc[0]
    b = extract_features("great news")["sentiment_score"].iloc[0]
    assert a == b


def test_curly_vs_straight_quotes_give_identical_features():
    a = extract_features("You\u2019ll never guess \u201cthis\u201d")
    b = extract_features("You'll never guess \"this\"")
    pd.testing.assert_frame_equal(a, b)


# ---------- keyword detection ----------
def test_detect_keywords_structure_and_content():
    d = detect_keywords(EXAMPLE)
    assert set(d) == {"sensational", "clickbait", "numbers"}
    assert d["sensational"] == ["Secret"] and d["numbers"] == ["150"]
    d2 = detect_keywords("Shocking! Shocking secrets, 10 tricks and 10 hacks")
    assert d2["sensational"] == ["Shocking", "secrets"]      # no duplicates
    assert d2["numbers"] == ["10"]
    assert detect_keywords(None) == {"sensational": [], "clickbait": [], "numbers": []}


def test_features_matrix_is_float_array_without_nan():
    m = features_matrix(["a b c", None, EXAMPLE])
    assert m.shape == (3, 12) and m.dtype == float and not np.isnan(m).any()
    assert features_matrix(["a b c"], columns=["word_count", "digit_count"]).shape == (1, 2)


# ---------- transformer ----------
def _train_df():
    return pd.DataFrame({"headline": [
        "Scientists discover secret food", "City council approves budget",
        "You won't believe what happened next", "Markets close higher on Friday",
        "10 reasons why this works", "Mayor opens new bridge today",
        "Shocking secret exposed", "Court rules on budget case"] * 3})


def test_transformer_output_is_sparse_with_text_and_numeric_columns():
    t = build_feature_transformer(tfidf_params={"min_df": 1})
    X = t.fit_transform(_train_df())
    assert sp.issparse(X) and X.shape[0] == len(_train_df())
    names = t.get_feature_names_out()
    assert sum(n.startswith("num__") for n in names) == 12
    assert any(n.startswith("text__") for n in names)
    assert X.shape[1] == len(names)


def test_transformer_is_fitted_on_train_only_no_leakage():
    train, test = _train_df(), pd.DataFrame({"headline": ["zzzuniqueword " + "x" * 400, "BREAKING!!!"]})
    t = build_feature_transformer(tfidf_params={"min_df": 1}).fit(train)
    vocab = set(t.named_transformers_["text"].vocabulary_)
    assert not any("zzzuniqueword" in v for v in vocab)             # test words never enter vocab
    scaler = t.named_transformers_["num"]["scale"]
    train_max = features_matrix(train["headline"]).max(axis=0)
    np.testing.assert_allclose(scaler.data_max_, train_max)          # min/max from train only
    X = t.transform(test)
    assert X.min() >= 0 and X.max() <= 1.0 + 1e-9                    # test outliers clipped


def test_transformer_handles_missing_and_empty_headlines():
    t = build_feature_transformer(tfidf_params={"min_df": 1}).fit(_train_df())
    X = t.transform(pd.DataFrame({"headline": [None, "", "   ", np.nan]}))
    assert X.shape[0] == 4 and not np.isnan(X.toarray()).any()


def test_transformer_output_is_non_negative_so_naive_bayes_works():
    df = _train_df()
    X = build_feature_transformer(tfidf_params={"min_df": 1}).fit_transform(df)
    assert X.min() >= 0
    y = np.arange(len(df)) % 2
    MultinomialNB().fit(X, y)


def test_transformer_survives_joblib_roundtrip():
    df = _train_df()
    t = build_feature_transformer(tfidf_params={"min_df": 1}).fit(df)
    buf = io.BytesIO()
    joblib.dump(t, buf)
    buf.seek(0)
    t2 = joblib.load(buf)
    assert (t.transform(df) != t2.transform(df)).nnz == 0


def test_numeric_subset_tfidf_only_and_bad_name():
    df = _train_df()
    t1 = build_feature_transformer(numeric_features=["word_count", "digit_count"],
                                   tfidf_params={"min_df": 1}).fit(df)
    assert sum(n.startswith("num__") for n in t1.get_feature_names_out()) == 2
    t2 = build_feature_transformer(use_numeric=False, tfidf_params={"min_df": 1}).fit(df)
    assert not any(n.startswith("num__") for n in t2.get_feature_names_out())
    with pytest.raises(ValueError):
        build_feature_transformer(numeric_features=["not_a_feature"])


def test_negation_changes_tfidf_representation():
    t = build_feature_transformer(use_numeric=False, tfidf_params={"min_df": 1})
    t.fit(pd.DataFrame({"headline": ["claim is true", "claim is not true"]}))
    a = t.transform(pd.DataFrame({"headline": ["claim is true"]}))
    b = t.transform(pd.DataFrame({"headline": ["claim is not true"]}))
    assert (a != b).nnz > 0


def test_feature_config_is_json_serialisable():
    import json
    cfg = feature_config()
    json.dumps(cfg)
    assert cfg["numeric_features"] == FEATURE_NAMES
    assert cfg["n_sensational_words"] == len(SENSATIONAL_WORDS)
    assert len(cfg["lexicon_hash"]) == 10