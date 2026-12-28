"""
src/eda.py
Exploratory data analysis helpers + a runner that prints findings and saves plots.

Run:  python -m src.eda
Plots are saved in reports/eda/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no GUI window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

import config
from src.data_loader import DatasetError, read_csv_safe, validate_columns
from src.logger import get_logger

logger = get_logger(__name__)

# Simple style signals. If these differ a lot between classes, a model could
# learn the DATASET's writing style instead of real fake-news language.
STYLE_PATTERNS = {
    "ends_with_question": lambda s: s.str.rstrip().str.endswith("?"),
    "ends_with_exclamation": lambda s: s.str.rstrip().str.endswith("!"),
    "has_all_caps_word": lambda s: s.str.contains(r"\b[A-Z]{3,}\b", regex=True),
    "has_straight_double_quote": lambda s: s.str.contains('"', regex=False),
    "has_curly_quote": lambda s: s.str.contains(r"[\u2018\u2019\u201c\u201d]", regex=True),
    "has_digit": lambda s: s.str.contains(r"\d", regex=True),
    "starts_with_digit": lambda s: s.str.contains(r"^\d", regex=True),
    "has_colon": lambda s: s.str.contains(":", regex=False),
}


def long_headlines(df, min_chars=300):
    """Rows whose headline is suspiciously long (possible malformed CSV rows)."""
    validate_columns(df, ["headline"], "EDA input")
    return df[df["headline"].astype(str).str.len() >= min_chars]


def headline_style_by_label(df, label_col):
    """% of headlines showing each style pattern, per class, plus the gap."""
    validate_columns(df, ["headline", label_col], "EDA input")
    s = df["headline"].fillna("").astype(str)
    out = {}
    for name, fn in STYLE_PATTERNS.items():
        flag = fn(s)
        out[name] = (flag.groupby(df[label_col]).mean() * 100).round(1)
    table = pd.DataFrame(out).T
    table["gap_points"] = (table.max(axis=1) - table.min(axis=1)).round(1)
    return table.sort_values("gap_points", ascending=False)


def top_distinguishing_tokens(df, label_col, n=15, min_df=20):
    """Words that appear much more often in one class than the other.

    Uses document frequency (share of headlines containing the word).
    Returns {class: DataFrame[token, rate_in_class, rate_in_other, log_ratio]}.
    """
    validate_columns(df, ["headline", label_col], "EDA input")
    classes = sorted(df[label_col].dropna().unique())
    if len(classes) != 2:
        raise DatasetError("top_distinguishing_tokens needs exactly 2 classes.")

    vec = CountVectorizer(binary=True, lowercase=True, min_df=min_df,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    try:
        X = vec.fit_transform(df["headline"].fillna("").astype(str))
    except ValueError as exc:       # e.g. empty vocabulary
        raise DatasetError(f"No tokens found (try a lower min_df): {exc}") from exc

    vocab = np.array(vec.get_feature_names_out())
    masks = {c: (df[label_col] == c).to_numpy() for c in classes}
    rate = {c: np.asarray(X[masks[c]].sum(axis=0)).ravel() / masks[c].sum() for c in classes}

    result = {}
    for c, other in ((classes[0], classes[1]), (classes[1], classes[0])):
        log_ratio = np.log((rate[c] + 1e-4) / (rate[other] + 1e-4))
        top = np.argsort(-log_ratio)[:n]
        result[c] = pd.DataFrame({
            "token": vocab[top],
            "rate_in_class_%": (rate[c][top] * 100).round(2),
            "rate_in_other_%": (rate[other][top] * 100).round(2),
            "log_ratio": log_ratio[top].round(2),
        })
    return result


def monthly_label_counts(df, label_col, date_col="date"):
    """Rows per month per class (needs a valid date column)."""
    validate_columns(df, [label_col, date_col], "EDA input")
    d = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    ok = d.notna()
    if not ok.any():
        raise DatasetError("No valid dates available for monthly counts.")
    return pd.crosstab(d[ok].dt.to_period("M").astype(str), df.loc[ok, label_col])


# ----------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------
def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_class_distribution(df, label_col, title, path):
    counts = df[label_col].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(counts.index.astype(str), counts.values, color=["#4C72B0", "#DD8452"][:len(counts)])
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom")
    ax.set_title(title)
    ax.set_ylabel("Headlines")
    return _save(fig, path)


def plot_length_distribution(df, label_col, title, path, clip=300):
    fig, ax = plt.subplots(figsize=(7, 4))
    lengths = df["headline"].astype(str).str.len().clip(upper=clip)
    for c in sorted(df[label_col].dropna().unique()):
        ax.hist(lengths[df[label_col] == c], bins=40, alpha=0.55, label=str(c))
    ax.set_title(title + f" (clipped at {clip})")
    ax.set_xlabel("Headline length (characters)")
    ax.legend()
    return _save(fig, path)


def plot_monthly_counts(table, title, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    table.plot(kind="bar", stacked=True, ax=ax, width=0.9)
    ax.set_title(title)
    ax.set_xlabel("Month")
    ax.set_ylabel("Headlines")
    step = max(1, len(table) // 12)
    ax.set_xticks(range(0, len(table), step))
    ax.set_xticklabels(table.index[::step], rotation=45, ha="right")
    return _save(fig, path)


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
def run_eda(processed_dir=config.PROCESSED_DIR, out_dir=None):
    out_dir = Path(out_dir or config.REPORTS_DIR / "eda")
    processed_dir = Path(processed_dir)
    cb = read_csv_safe(processed_dir / "clickbait_clean.csv")
    fk = read_csv_safe(processed_dir / "fake_news_clean.csv")

    print("\n=== 1. SUSPICIOUSLY LONG CLICKBAIT HEADLINES (>= 300 chars) ===")
    lh = long_headlines(cb)
    print("count:", len(lh), "| by source:", lh["source"].value_counts().to_dict())
    for _, r in lh.head(3).iterrows():
        print(" -", repr(str(r["headline"])[:150]), "...", f"[{r['clickbait']}]")

    for name, df, col in (("CLICKBAIT", cb, "clickbait"), ("FAKE NEWS (ISOT)", fk, "label")):
        print(f"\n=== 2. STYLE SIGNALS BY CLASS: {name} (% of headlines) ===")
        print(headline_style_by_label(df, col).to_string())

        print(f"\n=== 3. MOST CLASS-SPECIFIC WORDS: {name} ===")
        for cls, tab in top_distinguishing_tokens(df, col).items():
            print(f"-- {cls} --")
            print(tab.head(10).to_string(index=False))

    print("\n=== 4. ISOT: HEADLINES PER MONTH PER CLASS ===")
    monthly = monthly_label_counts(fk, "label")
    print(monthly.to_string())

    plot_class_distribution(cb, "clickbait", "Clickbait classes", out_dir / "clickbait_classes.png")
    plot_class_distribution(fk, "label", "Fake/Real classes", out_dir / "fake_classes.png")
    plot_length_distribution(cb, "clickbait", "Clickbait headline length", out_dir / "clickbait_length.png")
    plot_length_distribution(fk, "label", "Fake/Real headline length", out_dir / "fake_length.png")
    plot_monthly_counts(monthly, "ISOT headlines per month", out_dir / "fake_monthly.png")
    print("\nPlots saved in:", out_dir)


if __name__ == "__main__":
    run_eda()