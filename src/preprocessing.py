"""
src/preprocessing.py
Reusable NLP preprocessing for headlines.

Three separate entry points (one per purpose):
  1. preserve_original(headline)     -> text for DISPLAY (only whitespace cleaned)
  2. preprocess_for_model(headline)  -> normalised text fed to TF-IDF
  3. text_statistics(headline)       -> raw counts used by feature extraction

The same functions are used for training AND prediction, so both always match.
"""
import re
import unicodedata
from functools import lru_cache

import config
from src.logger import get_logger

logger = get_logger(__name__)

NUM_TOKEN = "numtoken"   # every standalone number becomes this token in model text

# Negations change meaning ("not true" vs "true"), so they are NEVER removed.
NEGATIONS = frozenset({
    "not", "no", "never", "neither", "nor", "none", "nothing",
    "nobody", "nowhere", "cannot", "without",
})

# Words that look like stopwords but carry clickbait style
# ("You won't believe what happened next", "This is why ...", "Which one are you?").
CLICKBAIT_KEEP = frozenset({
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "this", "these", "that", "those",
    "what", "why", "how", "which", "who", "whom", "when", "where",
    "will", "would", "can", "could", "should",
    "just", "only", "very", "too", "most", "more", "all", "every", "each",
    "any", "some", "other", "here", "there", "so",
})

# --- typography normalisation -------------------------------------------------
# Curly quotes / fancy dashes differ between publishers (EDA showed 53% of Fake
# vs 0.2% of Real headlines use curly quotes). That is a typing habit, not
# language, so it is removed before any model sees the text.
_TYPO_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u2032": "'", "\u02bc": "'", "\u00b4": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
})
_INVISIBLE_RE = re.compile("[\u200b\ufeff]")
_SPACES_RE = re.compile(r"\s+")

# A "word character" is a letter/digit OR a combining mark. Combining marks are
# needed for Hindi/Indic and other scripts (vowel signs are not matched by \w).
_MARKS = "".join(
    chr(c) for c in range(0x10000) if unicodedata.category(chr(c)).startswith("M")
)
_WORD = "(?:[^\\W_]|[" + re.escape(_MARKS) + "])"

# number first (e.g. 10,000 or 3.5, but not 2017s), otherwise a word with
# optional apostrophe parts (don't, trump's)
_NUMBER_PAT = "(?<!" + _WORD + r")\d+(?:[.,]\d+)*(?!" + _WORD + ")"
_TOKEN_RE = re.compile(_NUMBER_PAT + "|" + _WORD + "+(?:'" + _WORD + "+)*")
_NUMBER_RE = re.compile(_NUMBER_PAT)
_NUMBER_ONLY_RE = re.compile(r"\d+(?:[.,]\d+)*")


# ----------------------------------------------------------------------
# NLTK resources (loaded once, with safe fallbacks)
# ----------------------------------------------------------------------
def ensure_nltk_data() -> None:
    """Download NLTK corpora if missing. Safe to call many times."""
    import nltk
    for name, path in (("stopwords", "corpora/stopwords"),
                       ("wordnet", "corpora/wordnet"),
                       ("omw-1.4", "corpora/omw-1.4")):
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception as exc:  # no internet etc.
                logger.warning("Could not download NLTK '%s': %s", name, exc)


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset:
    """English stopwords MINUS negations, clickbait words and n't-contractions."""
    try:
        from nltk.corpus import stopwords
        try:
            base = set(stopwords.words("english"))
        except LookupError:
            ensure_nltk_data()
            base = set(stopwords.words("english"))
    except Exception as exc:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        logger.warning("NLTK stopwords unavailable (%s); using scikit-learn list.", exc)
        base = set(ENGLISH_STOP_WORDS)

    base = {w.replace("\u2019", "'") for w in base}
    base -= NEGATIONS
    base -= CLICKBAIT_KEEP
    base = {w for w in base if "n't" not in w}      # don't, won't, isn't ...
    return frozenset(base)


@lru_cache(maxsize=1)
def _get_lemmatizer():
    """Return a WordNet lemmatizer, or None if WordNet is unavailable."""
    try:
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
        except LookupError:
            ensure_nltk_data()
            lem.lemmatize("tests")
        return lem
    except Exception as exc:
        logger.warning("Lemmatizer unavailable (%s); lemmatization skipped.", exc)
        return None


def lemmatize_token(token: str) -> str:
    """Lemmatize one lower-case token (verb form first, then noun form).

    Verb-first avoids noun-only errors such as dies->dy, was->wa.
    Short tokens (<=3 chars), non-ASCII and non-alphabetic tokens are left alone.
    """
    if len(token) <= 3 or not (token.isascii() and token.isalpha()):
        return token
    lem = _get_lemmatizer()
    if lem is None:
        return token
    return lem.lemmatize(lem.lemmatize(token, "v"), "n")


# ----------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------
def _to_text(value) -> str:
    """Turn None / NaN / numbers / any object into a safe string."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:      # NaN
        return ""
    return value if isinstance(value, str) else str(value)


def normalize_typography(text: str) -> str:
    """Unicode-normalise and replace curly quotes, fancy dashes, invisible chars."""
    text = unicodedata.normalize("NFKC", _to_text(text))
    text = _INVISIBLE_RE.sub("", text).translate(_TYPO_MAP)
    return _SPACES_RE.sub(" ", text).strip()


def tokenize(text: str) -> list:
    """Split text into word / number tokens (unicode aware, no NLTK download needed)."""
    return _TOKEN_RE.findall(text)


# ----------------------------------------------------------------------
# 1. Original headline preservation
# ----------------------------------------------------------------------
def preserve_original(headline) -> str:
    """Headline exactly as written (only extra whitespace removed, length capped).

    Use this for display, reports and the database, never for the model.
    """
    text = _SPACES_RE.sub(" ", _to_text(headline)).strip()
    return text[: config.MAX_HEADLINE_CHARS]


# ----------------------------------------------------------------------
# 2. Model text preprocessing
# ----------------------------------------------------------------------
def preprocess_for_model(headline, remove_stopwords: bool = True,
                         lemmatize: bool = True) -> str:
    """Normalised text for TF-IDF.

    lower-case -> typography normalised -> tokens -> numbers become 'numtoken'
    -> stopwords removed (negations + clickbait words kept) -> lemmatized.
    Returns '' for empty / missing input.
    """
    text = preserve_original(headline)
    if not text:
        return ""
    tokens = tokenize(normalize_typography(text).lower())

    stop = get_stopwords() if remove_stopwords else frozenset()
    out = []
    for tok in tokens:
        if _NUMBER_ONLY_RE.fullmatch(tok):
            out.append(NUM_TOKEN)
        elif tok in stop:
            continue
        else:
            out.append(lemmatize_token(tok) if lemmatize else tok)
    return " ".join(out)


# ----------------------------------------------------------------------
# 3. Feature-extraction statistics
# ----------------------------------------------------------------------
def text_statistics(headline) -> dict:
    """Raw counts for feature engineering.

    Computed on the typography-normalised text, so curly vs straight quotes
    do not change any count (no publisher-style leakage through counts).
    """
    text = normalize_typography(preserve_original(headline))
    words = tokenize(text)
    numbers = _NUMBER_RE.findall(text)
    # special character = punctuation (P*) or symbol (S*); letters, digits,
    # spaces and combining marks (Hindi matras) are NOT special
    special = sum(1 for ch in text if unicodedata.category(ch)[0] in "PS")
    return {
        "word_count": len(words),
        "char_length": len(text),
        "avg_word_length": (sum(len(w) for w in words) / len(words)) if words else 0.0,
        "special_char_count": special,
        "has_special_chars": special > 0,
        "digit_count": sum(ch.isdigit() for ch in text),
        "numbers": numbers,
        "has_number": len(numbers) > 0,
    }