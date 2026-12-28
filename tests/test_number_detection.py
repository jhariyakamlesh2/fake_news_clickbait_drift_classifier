"""Digits inside words (iPhone15, B2B, w3) are not 'numbers'."""
import pytest

from src.feature_engineering import detect_keywords
from src.preprocessing import preprocess_for_model, text_statistics, tokenize


@pytest.mark.parametrize("text", ["iPhone15 launch", "B2B sales", "COVID19 cases", "w3 w9", "2017s era", "a1b2"])
def test_digits_inside_words_are_not_numbers(text):
    s = text_statistics(text)
    assert s["numbers"] == [] and s["has_number"] is False
    assert detect_keywords(text)["numbers"] == []
    assert s["digit_count"] > 0                                    # the digits are still counted as digits


@pytest.mark.parametrize("text,numbers", [("10 reasons", ["10"]), ("Costs 3.5 percent", ["3.5"]),
                                           ("10,000 people", ["10,000"]), ("In 2017, 5 died", ["2017", "5"]),
                                           ("(150) years!", ["150"]), ("scores 3-2", ["3", "2"])])
def test_real_numbers_are_still_found(text, numbers):
    assert text_statistics(text)["numbers"] == numbers
    assert detect_keywords(text)["numbers"] == numbers


def test_tokenising_and_model_text_did_not_change():
    assert tokenize("iPhone15 w3 10,000 3.5") == ["iPhone15", "w3", "10,000", "3.5"]
    assert preprocess_for_model("iPhone15 and 10 things").split() == ["iphone15", "numtoken", "thing"]