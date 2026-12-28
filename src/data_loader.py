"""
src/data_loader.py
Safe CSV loading, column validation and dataset-specific loaders.

Raw files stay untouched in data/raw/. This module only reads them and returns
DataFrames in a standard schema. No label is invented: labels come either from
the file's own label column or (ISOT) from which file a row came from.
"""
from pathlib import Path

import pandas as pd

import config
from src.logger import get_logger

logger = get_logger(__name__)


class DatasetError(Exception):
    """Raised when a dataset file is missing, invalid or malformed."""


# ----------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------
def read_csv_safe(path, max_mb: float = config.MAX_LOCAL_FILE_MB) -> pd.DataFrame:
    """Read a CSV with basic safety checks and return a DataFrame.

    Checks: file exists, .csv extension, size limit, not empty, valid CSV.
    Tries utf-8 first, then latin-1 as a fallback encoding.
    Column names are stripped and lower-cased.
    """
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"File not found: {path}")
    if path.suffix.lower() not in config.ALLOWED_UPLOAD_EXTENSIONS:
        raise DatasetError(f"Unsupported file type '{path.suffix}'. Only .csv allowed.")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise DatasetError(f"File is empty: {path.name}")
    if size_bytes / (1024 * 1024) > max_mb:
        raise DatasetError(f"{path.name} is larger than the {max_mb} MB limit.")

    df = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding)
            if encoding != "utf-8-sig":
                logger.warning("%s read with fallback encoding %s", path.name, encoding)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetError(f"File has no data: {path.name}") from exc
        except pd.errors.ParserError as exc:
            raise DatasetError(f"Invalid CSV format in {path.name}: {exc}") from exc

    if df is None:
        raise DatasetError(f"Could not decode {path.name}.")
    if df.empty:
        raise DatasetError(f"{path.name} has headers but no rows.")

    df.columns = [str(c).strip().lower() for c in df.columns]
    logger.info("Loaded %s: %d rows, columns=%s", path.name, len(df), list(df.columns))
    return df


def validate_columns(df: pd.DataFrame, required, name: str = "dataset") -> None:
    """Raise DatasetError if any required column is missing."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DatasetError(
            f"{name} is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def normalize_labels(series: pd.Series, mapping: dict) -> pd.Series:
    """Map raw label spellings to canonical labels using `mapping`.

    Values not found in the mapping become NaN (they are NOT guessed), so the
    cleaning step can report them as invalid labels.
    """
    cleaned = (
        series.astype(str).str.strip().str.lower().str.replace(r"\.0$", "", regex=True)
    )
    return cleaned.map(mapping)


# ----------------------------------------------------------------------
# Clickbait datasets (train1.csv + train2.csv)
# ----------------------------------------------------------------------
def load_clickbait_data(raw_dir=config.RAW_DIR) -> pd.DataFrame:
    """Load and combine the two clickbait files into one standard DataFrame.

    train1.csv: columns headline, clickbait (0/1)
    train2.csv: columns title, label (news/clickbait)
    Output columns: headline, clickbait, source, date
    (no date exists in these datasets, so date is NaT)
    """
    raw_dir = Path(raw_dir)
    frames = []

    # --- train1: headline, clickbait(0/1) ---
    name1 = config.CLICKBAIT_FILES[0]
    df1 = read_csv_safe(raw_dir / name1)
    validate_columns(df1, ["headline", "clickbait"], name1)
    df1 = df1[["headline", "clickbait"]].copy()
    df1["source"] = name1
    frames.append(df1)

    # --- train2: title, label(news/clickbait) -> rename to standard names ---
    name2 = config.CLICKBAIT_FILES[1]
    df2 = read_csv_safe(raw_dir / name2)
    validate_columns(df2, ["title", "label"], name2)
    df2 = df2.rename(columns={"title": "headline", "label": "clickbait"})
    df2 = df2[["headline", "clickbait"]].copy()
    df2["source"] = name2
    frames.append(df2)

    df = pd.concat(frames, ignore_index=True)
    df["clickbait"] = normalize_labels(df["clickbait"], config.CLICKBAIT_LABEL_MAP)
    df["date"] = pd.NaT
    return df[["headline", "clickbait", "source", "date"]]


# ----------------------------------------------------------------------
# Fake / Real news (ISOT: Fake.csv + True.csv)
# ----------------------------------------------------------------------
def load_fake_news_data(raw_dir=config.RAW_DIR) -> pd.DataFrame:
    """Load ISOT Fake.csv and True.csv into one standard DataFrame.

    The label comes from the FILE a row belongs to (Fake.csv -> Fake,
    True.csv -> Real). Output columns:
    headline, label, source, date, text, subject

    WARNING: `subject` is kept for EDA only. Its values differ between the two
    files, so using it as a model feature would leak the label.
    """
    raw_dir = Path(raw_dir)
    needed = ["title", "text", "subject", "date"]
    parts = []

    for file_name, label in ((config.FAKE_FILE, "Fake"), (config.REAL_FILE, "Real")):
        part = read_csv_safe(raw_dir / file_name)
        validate_columns(part, needed, file_name)
        part = part[needed].copy()
        part["label"] = label
        parts.append(part)

    df = pd.concat(parts, ignore_index=True)
    df = df.rename(columns={"title": "headline"})
    df["source"] = "ISOT"
    # Some ISOT date cells are junk; invalid ones become NaT (counted later).
    df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    return df[["headline", "label", "source", "date", "text", "subject"]]