"""
src/feature_engineering.py
Numeric feature extraction + the TF-IDF / numeric feature transformer.

    extract_features(headline_or_list)  -> DataFrame with the 12 numeric features
    detect_keywords(headline)           -> which sensational/clickbait terms were found
    build_feature_transformer()         -> ColumnTransformer (TF-IDF + scaled numeric)

Everything is stateless except TF-IDF vocabulary and MinMax scaling. Those are
LEARNED inside the transformer, so when it sits inside a scikit-learn Pipeline
they are fitted on the training fold only (no data leakage).
"""
import hashlib
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

import config
from src.logger import get_logger
from src.preprocessing import (
    _NUMBER_RE, normalize_typography, preprocess_for_model, preserve_original,
    text_statistics, tokenize,
)

logger = get_logger(__name__)

FEATURE_VERSION = "1.0"

FEATURE_NAMES = [
    "word_count", "char_length", "uppercase_ratio", "exclamation_count",
    "question_count", "sensational_word_count", "clickbait_keyword_count",
    "sentiment_score", "avg_word_length", "digit_count",
    "special_character_count", "first_person_word_count",
]

# ----------------------------------------------------------------------
# Lexicons
# ----------------------------------------------------------------------
# Hand-written, general-purpose English lists. They are NOT derived from the
# training labels. They are heuristics: a headline containing these words is
# not automatically fake or clickbait, and many fake/clickbait headlines
# contain none of them.
SENSATIONAL_WORDS = (
    "shocking", "shocked", "shocker", "stunning", "unbelievable", "incredible",
    "amazing", "jaw-dropping", "mind-blowing", "insane", "crazy", "horrifying",
    "terrifying", "devastating", "outrageous", "explosive", "bombshell",
    "secret", "revealed", "exposed", "miracle", "deadly", "scandal", "urgent",
    "breaking", "epic", "ultimate", "hidden", "banned", "forbidden", "cover-up",
    "conspiracy", "hoax", "destroyed", "nightmare", "disaster", "panic", "chaos",
    "heartbreaking", "mysterious", "bizarre", "strange", "sensational",
    "dramatic", "tragic", "furious", "outrage", "scary", "creepy", "evil",
)

CLICKBAIT_PHRASES = (
    "you won't believe", "won't believe", "you'll never believe", "you'll never",
    "you need to see", "you need to know", "need to know", "what happened next",
    "what happens next", "what happens when", "will blow your mind",
    "blow your mind", "will make you", "this is why", "here's why", "here's what",
    "here's how", "the reason why", "reasons why", "one weird", "doctors hate",
    "can't handle", "goes viral", "went viral", "gone wrong", "before and after",
    "only true", "the truth about", "things you", "things only", "things that",
    "one simple", "quiz", "hack", "hacks", "trick", "tricks", "reasons",
    "things", "guess", "literally", "obsessed", "adorable", "viral",
)

FIRST_PERSON_WORDS = frozenset({
    "i", "i'm", "i've", "i'll", "i'd", "me", "my", "mine", "myself",
    "we", "we're", "we've", "we'll", "we'd", "our", "ours", "ourselves",
})  # "us" is excluded on purpose: lower-cased "US" (United States) would match


def _compile(entries, plural: bool) -> re.Pattern:
    """One case-insensitive regex; longest entries first so phrases win."""
    alt = "|".join(re.escape(e) for e in sorted(entries, key=len, reverse=True))
    tail = "s?" if plural else ""
    return re.compile(rf"\b(?:{alt}){tail}\b", re.IGNORECASE)


_SENSATIONAL_RE = _compile(SENSATIONAL_WORDS, plural=True)
_CLICKBAIT_RE = _compile(CLICKBAIT_PHRASES, plural=False)


# ----------------------------------------------------------------------
# Sentiment (VADER)
# ----------------------------------------------------------------------
@lru_cache(maxsize=1)
def _get_vader():
    """Return a VADER analyzer, or None if its lexicon cannot be loaded."""
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            return SentimentIntensityAnalyzer()
        except LookupError:
            import nltk
            nltk.download("vader_lexicon", quiet=True)
            return SentimentIntensityAnalyzer()
    except Exception as exc:
        logger.warning(
            "VADER lexicon unavailable (%s). sentiment_score will be 0.0! "
            "Run: python -m nltk.downloader vader_lexicon", exc)
        return None


def sentiment_available() -> bool:
    return _get_vader() is not None


def _sentiment(text: str) -> float:
    """VADER compound score in [-1, 1] from the WORDS only.

    Text is lower-cased and '!'/'?' removed first, otherwise VADER would add
    extra intensity for ALL-CAPS and '!' and duplicate other style features.
    """
    analyzer = _get_vader()
    if analyzer is None or not text:
        return 0.0
    cleaned = text.lower().replace("!", " ").replace("?", " ")
    return float(analyzer.polarity_scores(cleaned)["compound"])


# ----------------------------------------------------------------------
# Feature extraction
# ----------------------------------------------------------------------
def _features_for_one(headline) -> dict:
    text = normalize_typography(preserve_original(headline))
    stats = text_statistics(text)           # idempotent on normalised text
    letters = [ch for ch in text if ch.isalpha()]
    upper = sum(ch.isupper() for ch in letters)
    tokens = tokenize(text.lower())
    return {
        "word_count": stats["word_count"],
        "char_length": stats["char_length"],
        "uppercase_ratio": (upper / len(letters)) if letters else 0.0,
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "sensational_word_count": len(_SENSATIONAL_RE.findall(text)),
        "clickbait_keyword_count": len(_CLICKBAIT_RE.findall(text)),
        "sentiment_score": _sentiment(text),
        "avg_word_length": stats["avg_word_length"],
        "digit_count": stats["digit_count"],
        "special_character_count": stats["special_char_count"],
        "first_person_word_count": sum(t in FIRST_PERSON_WORDS for t in tokens),
    }


def extract_features(headlines) -> pd.DataFrame:
    """Extract the 12 numeric features.

    Accepts one headline (str / None / NaN), a list, an array or a pandas
    Series (its index is kept). Returns a DataFrame with one row per headline
    and the columns of FEATURE_NAMES. Empty or missing headlines give zeros.
    """
    index = None
    if isinstance(headlines, pd.Series):
        index, items = headlines.index, headlines.tolist()
    elif isinstance(headlines, (list, tuple, np.ndarray, pd.Index)):
        items = list(headlines)
    else:
        items = [headlines]

    if not items:
        return pd.DataFrame(columns=FEATURE_NAMES, dtype=float)
    rows = [_features_for_one(h) for h in items]
    return pd.DataFrame(rows, columns=FEATURE_NAMES, index=index).astype(float)


def features_matrix(headlines, columns=None) -> np.ndarray:
    """Same as extract_features but returns a float NumPy array (for pipelines)."""
    df = extract_features(headlines)
    if columns is not None:
        df = df[list(columns)]
    return df.to_numpy(dtype=float)


def detect_keywords(headline) -> dict:
    """Terms found in the headline (original casing, in order, no duplicates).

    These are LANGUAGE SIGNALS only. They are not proof that a story is fake.
    """
    text = normalize_typography(preserve_original(headline))

    def unique(matches):
        seen, out = set(), []
        for m in matches:
            if m.lower() not in seen:
                seen.add(m.lower())
                out.append(m)
        return out

    return {
        "sensational": unique(m.group(0) for m in _SENSATIONAL_RE.finditer(text)),
        "clickbait": unique(m.group(0) for m in _CLICKBAIT_RE.finditer(text)),
        "numbers": unique(_NUMBER_RE.findall(text)),
    }


# ----------------------------------------------------------------------
# Transformer: TF-IDF (text) + MinMax-scaled numeric features
# ----------------------------------------------------------------------
class SafeTfidfVectorizer(TfidfVectorizer):
    """TfidfVectorizer that accepts missing / non-string documents.

    scikit-learn raises an error for NaN documents. A blank cell in an uploaded
    CSV must not crash the whole batch, so None / NaN become an empty string.
    """

    def decode(self, doc):
        if doc is None or (isinstance(doc, float) and doc != doc):
            doc = ""
        elif not isinstance(doc, (str, bytes)):
            doc = str(doc)
        return super().decode(doc)


def _numeric_names_out(transformer, input_features):
    return np.array(transformer.kw_args["columns"], dtype=object)


def build_feature_transformer(numeric_features=None, tfidf_params=None,
                              use_numeric: bool = True) -> ColumnTransformer:
    """Build an UNFITTED ColumnTransformer for a DataFrame with a 'headline' column.

    text block : preprocess_for_model -> TF-IDF
    numeric    : the chosen numeric features -> MinMaxScaler(clip=True)
                 (non-negative output, so MultinomialNB also works)
    numeric_features : subset of FEATURE_NAMES (default: all 12)
    use_numeric      : False builds a TF-IDF-only model (for ablation studies)

    Always returns a SPARSE matrix. Fit it only on training data.
    """
    names = list(FEATURE_NAMES if numeric_features is None else numeric_features)
    unknown = [n for n in names if n not in FEATURE_NAMES]
    if unknown:
        raise ValueError(f"Unknown numeric feature(s): {unknown}. Valid: {FEATURE_NAMES}")

    params = dict(config.TFIDF_PARAMS)
    params.update(tfidf_params or {})
    tfidf = SafeTfidfVectorizer(
        preprocessor=preprocess_for_model,   # our own cleaning (typography, negations...)
        lowercase=False, token_pattern=r"\S+", **params,
    )

    blocks = [("text", tfidf, "headline")]
    if use_numeric and names:
        numeric = Pipeline([
            ("extract", FunctionTransformer(
                features_matrix, kw_args={"columns": names},
                validate=False, feature_names_out=_numeric_names_out)),
            ("scale", MinMaxScaler(clip=True)),
        ])
        blocks.append(("num", numeric, "headline"))

    return ColumnTransformer(blocks, remainder="drop", sparse_threshold=1.0)


def feature_config(numeric_features=None) -> dict:
    """JSON-serialisable description of the feature setup (saved with each model)."""
    params = {k: (list(v) if isinstance(v, tuple) else v)
              for k, v in config.TFIDF_PARAMS.items()}
    lexicon_blob = "|".join(SENSATIONAL_WORDS) + "#" + "|".join(CLICKBAIT_PHRASES)
    return {
        "feature_version": FEATURE_VERSION,
        "numeric_features": list(FEATURE_NAMES if numeric_features is None else numeric_features),
        "tfidf_params": params,
        "n_sensational_words": len(SENSATIONAL_WORDS),
        "n_clickbait_phrases": len(CLICKBAIT_PHRASES),
        "lexicon_hash": hashlib.sha1(lexicon_blob.encode("utf-8")).hexdigest()[:10],
        "sentiment_available": sentiment_available(),
    }