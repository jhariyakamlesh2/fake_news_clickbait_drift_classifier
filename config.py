"""
config.py
Central configuration for the Fake News & Clickbait Drift Classifier.
All paths and thresholds live here. Override via environment variables if needed.
"""
import os
from pathlib import Path

# ----------------------------------------------------------------------
# Base paths
# ----------------------------------------------------------------------
# BASE_DIR = folder jahan config.py rakhi hai (project root)
BASE_DIR = Path(os.getenv("FNC_BASE_DIR", Path(__file__).resolve().parent))

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REFERENCE_DIR = DATA_DIR / "reference"
INCOMING_DIR = DATA_DIR / "incoming"

MODELS_DIR = BASE_DIR / "models"
FAKE_MODEL_DIR = MODELS_DIR / "fake_news_model"
CLICKBAIT_MODEL_DIR = MODELS_DIR / "clickbait_model"

REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
DB_DIR = BASE_DIR / "db"
DB_PATH = DB_DIR / "app.db"
LOG_FILE = LOGS_DIR / "app.log"

# ----------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------
RANDOM_SEED = 42
MIN_HEADLINE_CHARS = 3   # headlines shorter than this are dropped
# ----------------------------------------------------------------------
# Dataset schema
# ----------------------------------------------------------------------
REQUIRED_COLUMNS = ["headline"]
OPTIONAL_COLUMNS = ["label", "clickbait", "source", "date", "text"]

# Accepted label spellings -> canonical values (no labels are invented here,
# we only normalise spellings of labels that already exist in the data).
FAKE_LABEL_MAP = {"fake": "Fake", "real": "Real", "true": "Real", "0": "Fake", "1": "Real"}
CLICKBAIT_LABEL_MAP = {
    "clickbait": "Clickbait", "non-clickbait": "Non-Clickbait",
    "news": "Non-Clickbait", "1": "Clickbait", "0": "Non-Clickbait",
}
# NOTE: 0/1 mapping depends on the dataset. Verify it in Phase 2 before training.

# ----------------------------------------------------------------------
# Upload safety
# -----------------------------------------------
# -----------------------
MAX_UPLOAD_MB = 50
ALLOWED_UPLOAD_EXTENSIONS = {".csv"}
MAX_HEADLINE_CHARS = 1000   # longer headlines are truncated before processing
DROP_HEADLINE_CHARS = 300   # longer headlines are malformed rows -> removed, not truncated
BOILERPLATE_REGEX = r"all rights reserved|\u00a9"   # scraped web-page footer text
# Local trusted files (raw datasets) can be bigger than UI uploads
MAX_LOCAL_FILE_MB = 500

# Raw dataset file names (inside data/raw/)
CLICKBAIT_FILES = ("train1.csv", "train2.csv")
FAKE_FILE = "Fake.csv"
REAL_FILE = "True.csv"

# ----------------------------------------------------------------------
# Modelling
# ----------------------------------------------------------------------
TEST_SIZE = 0.2
CV_FOLDS = 5
UNCERTAIN_THRESHOLD = 0.60   # max class probability below this -> "Uncertain"

# ----------------------------------------------------------------------
# Drift thresholds (heuristics, see README limitations)
# ----------------------------------------------------------------------
PSI_THRESHOLD_MODERATE = 0.10
PSI_THRESHOLD_HIGH = 0.25
KS_P_VALUE_THRESHOLD = 0.05
DRIFT_SHARE_THRESHOLD = 0.50   # share of drifted features to flag dataset drift

# ----------------------------------------------------------------------
# Disclaimer shown everywhere in the UI/reports
# ----------------------------------------------------------------------
DISCLAIMER = (
    "This is an automated language-based prediction, "
    "not a factual verification of the news."
)


def ensure_directories() -> None:
    """Create all required folders if they do not exist."""
    for d in (RAW_DIR, PROCESSED_DIR, REFERENCE_DIR, INCOMING_DIR,
              FAKE_MODEL_DIR, CLICKBAIT_MODEL_DIR, REPORTS_DIR, LOGS_DIR, DB_DIR):
        d.mkdir(parents=True, exist_ok=True)

# TF-IDF settings (applied to preprocessed headline text)
TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 50000,
    "sublinear_tf": True,
}

# ---- Phase 4 additions ----
SELECTION_METRIC = "f1_macro"   # model is chosen by CROSS-VALIDATION on train data, never on test

# Features that mostly describe typing STYLE (capitals, punctuation). EDA showed
# they can identify the publisher in ISOT, so the ablation study can drop them.
STYLE_PRONE_FEATURES = [
    "uppercase_ratio", "special_character_count", "exclamation_count", "question_count",
]

TASKS = {
    "fake": {
        "title": "Fake News Risk",
        "label_col": "label",
        "positive_label": "Fake",
        "negative_label": "Real",
        "train_file": "fake_news_train.csv",
        "test_file": "fake_news_test.csv",
        "cleaning_report": "fake_news_clean_cleaning_report.json",
        "model_dir": FAKE_MODEL_DIR,
    },
    "clickbait": {
        "title": "Clickbait",
        "label_col": "clickbait",
        "positive_label": "Clickbait",
        "negative_label": "Non-Clickbait",
        "train_file": "clickbait_train.csv",
        "test_file": "clickbait_test.csv",
        "cleaning_report": "clickbait_clean_cleaning_report.json",
        "model_dir": CLICKBAIT_MODEL_DIR,
    },
}
# Default feature set for the classifiers. 'no_style' removes capital-letter and
# punctuation features, which acted as shortcuts (see src/experiments.py results).
DEFAULT_FEATURE_SET = "tfidf_numeric_no_style"

# ---- Phase 5: new drift settings (heuristics, see src/drift_detection.py) ----
KS_MIN_STATISTIC = 0.10        # KS counts as drift only if D >= this AND p < alpha
TEXT_AUC_WARNING = 0.60        # domain-classifier AUC: warning
TEXT_AUC_DRIFT = 0.75          # domain-classifier AUC: drift
OOV_INCREASE_WARNING = 0.05    # rise in out-of-vocabulary word share: warning
MIN_DRIFT_SAMPLES = 30         # fewer rows than this -> "Insufficient data"
DRIFT_MAX_ROWS = 20000         # big datasets are sampled to this many rows