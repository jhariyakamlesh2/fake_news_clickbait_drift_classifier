"""
src/data_cleaning.py
Cleaning, data-quality reporting and saving of processed datasets.

Run everything:  python -m src.data_cleaning
"""
import json
from pathlib import Path

import pandas as pd

import config
from src.data_loader import (
    DatasetError, load_clickbait_data, load_fake_news_data, validate_columns,
)
from src.logger import get_logger

logger = get_logger(__name__)

FAKE_LABELS = ("Fake", "Real")
CLICKBAIT_LABELS = ("Clickbait", "Non-Clickbait")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def make_dedup_key(series: pd.Series) -> pd.Series:
    """Normalised text used ONLY to detect duplicates.

    lower-case, punctuation removed, repeated spaces collapsed.
    'Breaking: Markets Rally!' and 'breaking  markets rally' get the same key.
    """
    s = series.fillna("").astype(str).str.lower()
    s = s.str.replace(r"[^\w\s]", "", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def compute_dataset_version(df: pd.DataFrame) -> str:
    """Short deterministic fingerprint of the data (same data -> same version)."""
    import hashlib
    raw = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha1(raw).hexdigest()[:10]


# ----------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------
def clean_dataset(df: pd.DataFrame, label_col: str, valid_labels,
                  max_chars: int = config.DROP_HEADLINE_CHARS):
    """Clean a standard-schema DataFrame. Returns (clean_df, report).

    Steps (in order, each counted separately so numbers add up):
      1. empty / missing / too-short headlines
      2. scraped web-page boilerplate (e.g. '(c) 2017 ... All rights reserved')
      3. too-long headlines (> max_chars): almost certainly malformed rows, so
         they are REMOVED (truncating junk would only keep junk)
      4. invalid or unknown labels (never guessed)
      5. headlines that appear with CONFLICTING labels (all copies removed)
      6. duplicate headlines (first one kept)
    """
    validate_columns(df, ["headline", label_col], "dataset to clean")
    valid_labels = tuple(valid_labels)

    work = df.copy()
    report = {
        "rows_in": int(len(work)),
        "class_distribution_before": {
            str(k): int(v) for k, v in work[label_col].value_counts(dropna=False).items()
        },
        "removed": {},
    }

    # 1. empty / missing headlines
    work["headline"] = work["headline"].fillna("").astype(str).str.strip()
    mask = work["headline"].str.len() < config.MIN_HEADLINE_CHARS
    report["removed"]["empty_headline"] = int(mask.sum())
    work = work.loc[~mask]

    # 2. scraped boilerplate
    mask = work["headline"].str.contains(config.BOILERPLATE_REGEX, case=False, regex=True)
    report["removed"]["boilerplate"] = int(mask.sum())
    work = work.loc[~mask]

    # 3. too long to be a real headline
    mask = work["headline"].str.len() > max_chars
    report["removed"]["too_long"] = int(mask.sum())
    work = work.loc[~mask]

    # 4. invalid labels (NaN counts as invalid because isin() is False for NaN)
    mask = ~work[label_col].isin(valid_labels)
    report["removed"]["invalid_label"] = int(mask.sum())
    work = work.loc[~mask]

    # 5. conflicting labels for the same (normalised) headline
    work = work.assign(_key=make_dedup_key(work["headline"]))
    n_labels = work.groupby("_key")[label_col].transform("nunique")
    mask = n_labels > 1
    report["removed"]["conflicting_labels"] = int(mask.sum())
    work = work.loc[~mask]

    # 6. duplicates (keep first occurrence)
    mask = work.duplicated("_key", keep="first")
    report["removed"]["duplicate"] = int(mask.sum())
    work = work.loc[~mask].drop(columns="_key")

    if work.empty:
        raise DatasetError("No valid rows left after cleaning. Check labels and headlines.")

    # date info (only if the dataset really has dates)
    if "date" in work.columns and work["date"].notna().any():
        report["invalid_dates"] = int(work["date"].isna().sum())

    work = work.reset_index(drop=True)
    report["rows_out"] = int(len(work))
    report["class_distribution_after"] = {
        str(k): int(v) for k, v in work[label_col].value_counts().items()
    }
    logger.info("Cleaned: %d -> %d rows, removed=%s",
                report["rows_in"], report["rows_out"], report["removed"])
    return work, report


# ----------------------------------------------------------------------
# Quality report (for the Dataset Management page)
# ----------------------------------------------------------------------
def quality_report(df: pd.DataFrame, label_col: str) -> dict:
    """Return a dictionary with dataset statistics and quality indicators."""
    validate_columns(df, ["headline", label_col], "quality report input")
    lengths = df["headline"].fillna("").astype(str).str.len()
    counts = df[label_col].value_counts(dropna=False)

    report = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "duplicate_headlines": int(make_dedup_key(df["headline"]).duplicated().sum()),
        "class_distribution": {str(k): int(v) for k, v in counts.items()},
        "imbalance_ratio": (
            round(float(counts.max() / counts.min()), 2)
            if len(counts) > 1 and counts.min() > 0 else None
        ),
        "headline_length": {
            "min": int(lengths.min()) if len(lengths) else 0,
            "mean": round(float(lengths.mean()), 1) if len(lengths) else 0.0,
            "median": float(lengths.median()) if len(lengths) else 0.0,
            "max": int(lengths.max()) if len(lengths) else 0,
        },
    }
    if "date" in df.columns:
        dates = pd.to_datetime(df["date"], errors="coerce")
        if dates.notna().any():
            report["date_min"] = dates.min().date().isoformat()
            report["date_max"] = dates.max().date().isoformat()
            report["missing_dates"] = int(dates.isna().sum())
    return report


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------
def save_processed(df: pd.DataFrame, name: str, out_dir=config.PROCESSED_DIR):
    """Save a cleaned DataFrame as CSV. Returns (path, dataset_version)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8")
    version = compute_dataset_version(df)
    logger.info("Saved %s (%d rows, version %s)", path.name, len(df), version)
    return path, version


# ----------------------------------------------------------------------
# End-to-end runner
# ----------------------------------------------------------------------
def _run_one(name, df, label_col, valid_labels, out_dir):
    clean, report = clean_dataset(df, label_col, valid_labels)
    path, version = save_processed(clean, name, out_dir)
    report["dataset_version"] = version
    report["output_file"] = str(path)
    report["quality_after_cleaning"] = quality_report(clean, label_col)
    (Path(out_dir) / f"{name}_cleaning_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    return report


def prepare_all(raw_dir=config.RAW_DIR, out_dir=config.PROCESSED_DIR) -> dict:
    """Load raw files, clean both datasets, save CSV + JSON reports."""
    config.ensure_directories()

    clickbait = load_clickbait_data(raw_dir)
    reports = {"clickbait": _run_one(
        "clickbait_clean", clickbait, "clickbait", CLICKBAIT_LABELS, out_dir)}

    fake = load_fake_news_data(raw_dir)
    # 'subject' leaks the label (no value is shared between Fake and Real) and
    # 'text' is not used by the headline model, so neither goes to processed data.
    fake = fake.drop(columns=["subject", "text"])
    reports["fake_news"] = _run_one(
        "fake_news_clean", fake, "label", FAKE_LABELS, out_dir)
    return reports


if __name__ == "__main__":
    print(json.dumps(prepare_all(), indent=2, default=str))