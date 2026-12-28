"""
src/data_split.py
Train/test splitting (stratified and chronological) plus leakage checks.

Run all splits:  python -m src.data_split
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import config
from src.data_cleaning import make_dedup_key
from src.data_loader import DatasetError, read_csv_safe, validate_columns
from src.logger import get_logger

logger = get_logger(__name__)


def _check_test_size(test_size: float) -> None:
    if not 0 < test_size < 1:
        raise DatasetError(f"test_size must be between 0 and 1, got {test_size}")


def stratified_split(df, label_col, test_size=config.TEST_SIZE, seed=config.RANDOM_SEED):
    """Random split that keeps the class proportions equal in train and test."""
    validate_columns(df, ["headline", label_col], "dataset to split")
    _check_test_size(test_size)
    counts = df[label_col].value_counts()
    if len(counts) < 2:
        raise DatasetError("Need at least two classes to split.")
    if counts.min() < 2:
        raise DatasetError("Each class needs at least 2 rows for a stratified split.")
    try:
        train, test = train_test_split(
            df, test_size=test_size, stratify=df[label_col],
            random_state=seed, shuffle=True,
        )
    except ValueError as exc:
        raise DatasetError(f"Stratified split failed: {exc}") from exc
    return train.reset_index(drop=True), test.reset_index(drop=True)


def chronological_split(df, date_col="date", test_size=config.TEST_SIZE):
    """Oldest rows -> train, newest rows -> test. Returns (train, test, info).

    Rows with missing/invalid dates are excluded (counted in info).
    The cut is made at a DATE boundary: every row of the cutoff date goes to
    test, so the same day never appears on both sides.
    """
    validate_columns(df, ["headline", date_col], "dataset to split")
    _check_test_size(test_size)

    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    dated = df.loc[dates.notna()].copy()
    dated[date_col] = dates[dates.notna()]
    dropped = int(len(df) - len(dated))
    if len(dated) < 2:
        raise DatasetError("Not enough rows with valid dates for a chronological split.")

    dated = dated.sort_values(date_col, kind="mergesort").reset_index(drop=True)
    cut_idx = min(max(int(round(len(dated) * (1 - test_size))), 1), len(dated) - 1)
    cutoff = dated.loc[cut_idx, date_col]

    train = dated[dated[date_col] < cutoff].reset_index(drop=True)
    test = dated[dated[date_col] >= cutoff].reset_index(drop=True)
    if train.empty or test.empty:
        raise DatasetError("Dates are too concentrated for a chronological split.")

    info = {
        "cutoff_date": cutoff.date().isoformat(),
        "train_date_range": [train[date_col].min().date().isoformat(),
                             train[date_col].max().date().isoformat()],
        "test_date_range": [test[date_col].min().date().isoformat(),
                            test[date_col].max().date().isoformat()],
        "rows_dropped_missing_date": dropped,
    }
    return train, test, info


def check_overlap(train, test) -> int:
    """Number of test headlines that also exist in train (ignoring case/punctuation)."""
    return len(set(make_dedup_key(train["headline"])) & set(make_dedup_key(test["headline"])))


def split_summary(train, test, label_col, max_gap=0.15) -> dict:
    """Sizes, class shares and warnings (missing class / big balance shift)."""
    classes = sorted(set(train[label_col].dropna()) | set(test[label_col].dropna()))

    def shares(d):
        vc = d[label_col].value_counts(normalize=True)
        return {c: round(float(vc.get(c, 0.0)), 4) for c in classes}

    tr, te = shares(train), shares(test)
    warnings = []
    for c in classes:
        if tr[c] == 0:
            warnings.append(f"Class '{c}' is absent from the train set.")
        if te[c] == 0:
            warnings.append(f"Class '{c}' is absent from the test set.")
        if abs(tr[c] - te[c]) > max_gap:
            warnings.append(
                f"Class '{c}' share differs a lot: train {tr[c]:.0%} vs test {te[c]:.0%}."
            )
    return {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_share": tr, "test_share": te,
        "overlap_train_test": check_overlap(train, test),
        "warnings": warnings,
    }


def _save_pair(train, test, prefix, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / f"{prefix}_train.csv", index=False, encoding="utf-8")
    test.to_csv(out_dir / f"{prefix}_test.csv", index=False, encoding="utf-8")


def prepare_splits(processed_dir=config.PROCESSED_DIR) -> dict:
    """Create and save all splits from the cleaned files in data/processed/."""
    processed_dir = Path(processed_dir)
    report = {}

    cb = read_csv_safe(processed_dir / "clickbait_clean.csv")
    tr, te = stratified_split(cb, "clickbait")
    _save_pair(tr, te, "clickbait", processed_dir)
    report["clickbait_stratified"] = split_summary(tr, te, "clickbait")

    fk = read_csv_safe(processed_dir / "fake_news_clean.csv")
    tr, te = stratified_split(fk, "label")
    _save_pair(tr, te, "fake_news", processed_dir)
    report["fake_stratified"] = split_summary(tr, te, "label")

    tr, te, info = chronological_split(fk, "date")
    _save_pair(tr, te, "fake_news_chrono", processed_dir)
    summ = split_summary(tr, te, "label")
    summ.update(info)
    report["fake_chronological"] = summ

    (processed_dir / "split_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(prepare_splits(), indent=2))