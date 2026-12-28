import numpy as np
import pytest

import config
from src.preprocessing import (
    NUM_TOKEN, NEGATIONS, get_stopwords, lemmatize_token, normalize_typography,
    preprocess_for_model, preserve_original, text_statistics, tokenize,
)

EXAMPLE = "Scientists Discover a Secret Food That Can Make You Live 150 Years!"


# ---------- safe handling of bad input ----------
@pytest.mark.parametrize("bad", [None, "", "   ", np.nan, float("nan")])
def test_empty_and_missing_values_are_safe(bad):
    assert preserve_original(bad) == ""
    assert preprocess_for_model(bad) == ""
    s = text_statistics(bad)
    assert s["word_count"] == 0 and s["char_length"] == 0
    assert s["avg_word_length"] == 0.0 and s["has_number"] is False


def test_non_string_input_does_not_crash():
    assert preprocess_for_model(12345) == NUM_TOKEN
    assert isinstance(preprocess_for_model(["a", "b"]), str)


def test_very_long_headline_is_capped():
    out = preserve_original("word " * 2000)
    assert len(out) <= config.MAX_HEADLINE_CHARS
    assert len(text_statistics("word " * 2000)["numbers"]) == 0


# ---------- originals ----------
def test_original_is_preserved_except_whitespace():
    assert preserve_original("  Hello   WORLD!  ") == "Hello WORLD!"
    assert "\u2019" in preserve_original("Trump\u2019s plan")      # NOT normalised


# ---------- typography / leakage ----------
def test_curly_and_straight_quotes_give_identical_model_text():
    a = preprocess_for_model("Trump\u2019s \u201cbig\u201d plan \u2014 explained")
    b = preprocess_for_model("Trump's \"big\" plan - explained")
    assert a == b


def test_statistics_ignore_quote_style():
    a = text_statistics("You\u2019ll never guess \u201cthis\u201d")
    b = text_statistics("You'll never guess \"this\"")
    assert a == b


# ---------- required behaviours ----------
def test_lowercase_and_punctuation_removed():
    out = preprocess_for_model("BREAKING!!! Markets, Rally?!")
    assert out == out.lower()
    assert not any(ch in out for ch in "!?,")


@pytest.mark.parametrize("word", ["not", "no", "never", "neither"])
def test_negations_are_preserved(word):
    assert word in preprocess_for_model(f"Officials say it is {word} true")


def test_negations_never_in_stopword_set():
    assert not (NEGATIONS & get_stopwords())


def test_negated_contractions_survive():
    out = preprocess_for_model("You won't believe it and they don't care")
    assert "won't" in out and "don't" in out


def test_clickbait_expressions_survive():
    out = preprocess_for_model("You Won't Believe What Happened Next")
    for w in ("you", "won't", "what"):
        assert w in out.split()
    out2 = preprocess_for_model("This Is Why Which One Are You")
    for w in ("this", "why", "which", "you"):
        assert w in out2.split()


def test_ordinary_stopwords_removed():
    out = preprocess_for_model("The cat sat on the mat of the house")
    assert not ({"the", "on", "of"} & set(out.split()))


def test_numbers_become_token_including_decimals_and_commas():
    assert preprocess_for_model("10 Things 3.5 percent 10,000 people").split().count(NUM_TOKEN) == 3
    assert "2017s" in preprocess_for_model("the 2017s era")          # not a pure number


def test_lemmatization_examples():
    assert lemmatize_token("dies") == "die"
    assert lemmatize_token("children") == "child"
    assert lemmatize_token("discovered") == "discover"
    assert lemmatize_token("us") == "us"                              # short token untouched
    assert lemmatize_token("भारत") == "भारत"                          # non-ASCII untouched


def test_lemmatize_flag_can_be_disabled():
    assert "discovered" in preprocess_for_model("Scientists discovered it", lemmatize=False)
    assert "discover" in preprocess_for_model("Scientists discovered it").split()


def test_stopword_flag_can_be_disabled():
    assert "the" in preprocess_for_model("the cat", remove_stopwords=False).split()


def test_example_headline():
    out = preprocess_for_model(EXAMPLE).split()
    assert {"scientist", "discover", "secret", "food", "live", "year", NUM_TOKEN} <= set(out)
    assert "you" in out and "a" not in out


# ---------- special input ----------
def test_non_english_text_survives():
    out = preprocess_for_model("भारत ने मैच जीता")
    assert "भारत" in out and "मैच" in out
    assert preprocess_for_model("这是一个新闻标题") != ""


def test_special_characters_only_headline():
    assert preprocess_for_model("!!! ??? ###") == ""
    assert text_statistics("!!! ???")["special_char_count"] == 6


def test_all_stopword_headline_returns_empty_string():
    assert preprocess_for_model("the of and") == ""


def test_tokenize_keeps_contractions_whole():
    assert tokenize("don't stop 3.5 now") == ["don't", "stop", "3.5", "now"]


def test_normalize_typography_collapses_spaces():
    assert normalize_typography("a \u2014  b\u00a0c") == "a - b c"


# ---------- statistics ----------
def test_text_statistics_values():
    s = text_statistics(EXAMPLE)
    assert s["word_count"] == 12
    assert s["char_length"] == len(EXAMPLE)
    assert s["has_number"] and s["numbers"] == ["150"]
    assert s["digit_count"] == 3
    assert s["special_char_count"] == 1                # only the '!'
    assert s["has_special_chars"] is True
    assert s["avg_word_length"] == pytest.approx(
        sum(len(w) for w in tokenize(EXAMPLE)) / 12)


def test_statistics_no_special_no_number():
    s = text_statistics("Plain headline here")
    assert s["has_special_chars"] is False and s["has_number"] is False


def test_hindi_words_are_not_split_and_have_no_special_chars():
    assert tokenize("भारत ने मैच जीता") == ["भारत", "ने", "मैच", "जीता"]
    assert text_statistics("भारत ने मैच जीता")["special_char_count"] == 0


def test_number_followed_by_letters_is_not_a_number():
    assert tokenize("the 2017s era") == ["the", "2017s", "era"]
    assert text_statistics("the 2017s era")["numbers"] == []