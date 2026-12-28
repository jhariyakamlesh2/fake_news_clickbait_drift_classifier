"""
src/experiments.py
Diagnostics that separate REAL language skill from DATASET STYLE.

    python -m src.experiments --task fake
    python -m src.experiments --task clickbait --what ablation,terms,examples --cv-folds 3

Everything here is for understanding and reporting. Nothing here changes the
saved models. Results are saved as CSV files in reports/experiments/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.data_loader import DatasetError, read_csv_safe, validate_columns
from src.logger import get_logger
from src.model_evaluation import cross_validate_model, evaluate_model, positive_scores
from src.model_training import (
    FEATURE_SETS, _subsample, build_pipeline, encode_labels, get_task,
    load_model_artifacts, load_task_data,
)

logger = get_logger(__name__)

CHRONO_PREFIX = "fake_news_chrono"

# Same CONTENT, different STYLE. The first four change style only; the last one
# adds a clickbait phrase and works as a positive control for the clickbait task.
STYLE_VARIANTS = {
    "original": lambda s: s,
    "uppercase": lambda s: s.upper(),
    "prefix_watch": lambda s: "WATCH: " + s,
    "suffix_video": lambda s: s + " VIDEO",
    "prefix_you_wont_believe": lambda s: "You Won't Believe " + s,
}

# Illustrative headlines for a smoke test. They have NO ground-truth labels and
# are never used to compute scores.
ILLUSTRATIVE_HEADLINES = [
    "Scientists Discover a Secret Food That Can Make You Live 150 Years!",
    "Parliament passes new tax bill after long debate",
    "PARLIAMENT PASSES NEW TAX BILL AFTER LONG DEBATE",
    "WATCH: Parliament passes new tax bill after long debate",
    "10 Reasons Why You Will Love This City",
    "You Won't Believe What Happened Next",
    "City council approves annual budget",
    "",
]


# ----------------------------------------------------------------------
# 1. Ablation
# ----------------------------------------------------------------------
def run_ablation(task, models=("logistic_regression", "svm"), feature_sets=None,
                 cv_folds=3, sample=None, data_dir=config.PROCESSED_DIR,
                 tfidf_params=None, classifier_params=None) -> pd.DataFrame:
    """Score each (model, feature set) with CV on train and once on test.

    delta_cv_f1_macro_vs_all = CV score minus the CV score of the same model
    with ALL numeric features. A big drop when style features are removed
    means the score depended on them.
    """
    spec = get_task(task)
    pos, neg, label_col = spec["positive_label"], spec["negative_label"], spec["label_col"]
    feature_sets = list(feature_sets or FEATURE_SETS)
    classifier_params = classifier_params or {}

    train_df, test_df = load_task_data(task, data_dir)
    train_df = _subsample(train_df, label_col, sample, config.RANDOM_SEED)
    X_train, X_test = train_df[["headline"]], test_df[["headline"]]
    y_train = encode_labels(train_df[label_col], pos, neg)
    y_test = encode_labels(test_df[label_col], pos, neg)

    rows = []
    for fs in feature_sets:
        for name in models:
            logger.info("[%s] ablation: %s / %s", task, name, fs)
            pipe = build_pipeline(name, fs, tfidf_params, classifier_params.get(name))
            cv = cross_validate_model(pipe, X_train, y_train, folds=cv_folds)
            pipe = build_pipeline(name, fs, tfidf_params, classifier_params.get(name))
            pipe.fit(X_train, y_train)
            m = evaluate_model(pipe, X_test, y_test, neg, pos)["metrics"]
            rows.append({
                "model": name, "feature_set": fs,
                "cv_f1_macro_mean": cv["f1_macro"]["mean"], "cv_f1_macro_std": cv["f1_macro"]["std"],
                "test_accuracy": m["accuracy"], "test_f1": m["f1"],
                "test_f1_macro": m["f1_macro"], "test_roc_auc": m["roc_auc"],
            })
    df = pd.DataFrame(rows)
    base = df[df["feature_set"] == "tfidf_numeric_all"].set_index("model")["cv_f1_macro_mean"]
    df["delta_cv_f1_macro_vs_all"] = [
        r.cv_f1_macro_mean - base[r.model] if r.model in base.index else np.nan
        for r in df.itertuples()]
    return df


# ----------------------------------------------------------------------
# 2. Chronological stress test (fake news only)
# ----------------------------------------------------------------------
def chronological_stress_test(models=("logistic_regression", "svm"),
                              feature_sets=("tfidf_numeric_all", "tfidf_numeric_no_style"),
                              data_dir=config.PROCESSED_DIR, tfidf_params=None,
                              classifier_params=None) -> pd.DataFrame:
    """Train on OLD ISOT headlines, test on NEWER ones.

    The newer part has a very different class mix, so plain accuracy is
    misleading. Always compare with `majority_baseline_accuracy` and look at
    recall_positive / recall_negative.
    """
    spec = get_task("fake")
    pos, neg = spec["positive_label"], spec["negative_label"]
    data_dir = Path(data_dir)
    frames = []
    for suffix in ("train", "test"):
        path = data_dir / f"{CHRONO_PREFIX}_{suffix}.csv"
        if not path.is_file():
            raise DatasetError(f"{path.name} not found. Run: python -m src.data_split")
        df = read_csv_safe(path)
        validate_columns(df, ["headline", "label"], path.name)
        frames.append(df)
    train_df, test_df = frames
    y_train = encode_labels(train_df["label"], pos, neg)
    y_test = encode_labels(test_df["label"], pos, neg)
    share_pos = float(y_test.mean())
    classifier_params = classifier_params or {}

    rows = []
    for fs in feature_sets:
        for name in models:
            logger.info("[fake] chronological test: %s / %s", name, fs)
            pipe = build_pipeline(name, fs, tfidf_params, classifier_params.get(name))
            pipe.fit(train_df[["headline"]], y_train)
            ev = evaluate_model(pipe, test_df[["headline"]], y_test, neg, pos)
            (tn, fp), (fn, tp) = ev["confusion_matrix"]["matrix"]
            m = ev["metrics"]
            rows.append({
                "model": name, "feature_set": fs,
                "train_rows": len(train_df), "test_rows": len(test_df),
                "test_share_positive": share_pos,
                "majority_baseline_accuracy": max(share_pos, 1 - share_pos),
                "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                "recall_positive": tp / (tp + fn) if tp + fn else np.nan,
                "recall_negative": tn / (tn + fp) if tn + fp else np.nan,
                "precision_positive": m["precision"], "f1_macro": m["f1_macro"],
                "roc_auc": m["roc_auc"],
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 3. Style sensitivity
# ----------------------------------------------------------------------
def style_sensitivity(pipeline, headlines, variants=None) -> pd.DataFrame:
    """How much do predictions move when only the STYLE of a headline changes?"""
    variants = variants or STYLE_VARIANTS
    headlines = [str(h) for h in headlines]
    if not headlines:
        raise ValueError("No headlines given.")
    rows = []
    for name, fn in variants.items():
        scores = positive_scores(pipeline, pd.DataFrame({"headline": [fn(h) for h in headlines]}))
        rows.append({"variant": name, "mean_p_positive": float(scores.mean()),
                     "share_predicted_positive": float((scores >= 0.5).mean())})
    df = pd.DataFrame(rows)
    first = df.iloc[0]
    df["delta_mean_p"] = df["mean_p_positive"] - first["mean_p_positive"]
    df["delta_share"] = df["share_predicted_positive"] - first["share_predicted_positive"]
    return df


def compare_style_sensitivity(task, feature_sets=None, model="logistic_regression",
                              n=1000, sample=None, data_dir=config.PROCESSED_DIR,
                              tfidf_params=None) -> pd.DataFrame:
    """Run style_sensitivity for each feature set on genuine NEGATIVE-class headlines
    (Real / Non-Clickbait) taken from the test split. Their labels are real; only
    the style is altered.
    """
    spec = get_task(task)
    pos, neg, label_col = spec["positive_label"], spec["negative_label"], spec["label_col"]
    train_df, test_df = load_task_data(task, data_dir)
    train_df = _subsample(train_df, label_col, sample, config.RANDOM_SEED)
    y_train = encode_labels(train_df[label_col], pos, neg)
    negatives = test_df[test_df[label_col] == neg]["headline"].astype(str)
    if negatives.empty:
        raise DatasetError(f"No '{neg}' headlines in the test split.")
    negatives = negatives.sample(n=min(n, len(negatives)), random_state=config.RANDOM_SEED)

    parts = []
    for fs in (feature_sets or FEATURE_SETS):
        pipe = build_pipeline(model, fs, tfidf_params).fit(train_df[["headline"]], y_train)
        res = style_sensitivity(pipe, negatives.tolist())
        res.insert(0, "feature_set", fs)
        parts.append(res)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------
# 4. What did the model learn?
# ----------------------------------------------------------------------
def top_terms(pipeline, n=15) -> dict:
    """Largest coefficients of a LINEAR model (e.g. logistic regression).

    Returns {"positive": DataFrame, "negative": DataFrame, "numeric": DataFrame}.
    Words with large positive weight push towards the positive class.
    Associations in the training data are not proof of cause.
    """
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        raise ValueError("top_terms needs a linear model with coef_ (use logistic_regression).")
    names = np.array(pipeline.named_steps["features"].get_feature_names_out())
    coef = clf.coef_[0]
    is_num = np.array([nm.startswith("num__") for nm in names])
    clean = np.array([nm.split("__", 1)[1] for nm in names])

    text_idx = np.where(~is_num)[0]
    order = text_idx[np.argsort(coef[text_idx])]
    mk = lambda idx: pd.DataFrame({"term": clean[idx], "coefficient": coef[idx].round(3)})
    numeric = pd.DataFrame({"feature": clean[is_num], "coefficient": coef[is_num].round(3)})
    return {"positive": mk(order[::-1][:n]), "negative": mk(order[:n]),
            "numeric": numeric.reindex(numeric["coefficient"].abs().sort_values(ascending=False).index)}


def fit_for_terms(task, feature_set="tfidf_numeric_all", sample=None,
                  data_dir=config.PROCESSED_DIR, tfidf_params=None):
    """Fit a logistic regression on the train split (used for top_terms)."""
    spec = get_task(task)
    pos, neg, label_col = spec["positive_label"], spec["negative_label"], spec["label_col"]
    train_df, _ = load_task_data(task, data_dir)
    train_df = _subsample(train_df, label_col, sample, config.RANDOM_SEED)
    y = encode_labels(train_df[label_col], pos, neg)
    return build_pipeline("logistic_regression", feature_set, tfidf_params).fit(train_df[["headline"]], y)


# ----------------------------------------------------------------------
# 5. Smoke test with the SAVED model
# ----------------------------------------------------------------------
def smoke_predict(task, headlines=None, model_dir=None) -> pd.DataFrame:
    """Predictions of the saved model. Illustration only (no ground truth)."""
    spec = get_task(task)
    pipe, meta = load_model_artifacts(model_dir or spec["model_dir"])
    pos, neg = meta["label_mapping"]["positive_label"], meta["label_mapping"]["negative_label"]
    headlines = list(ILLUSTRATIVE_HEADLINES if headlines is None else headlines)
    p = positive_scores(pipe, pd.DataFrame({"headline": headlines}))
    threshold = meta.get("uncertain_threshold", config.UNCERTAIN_THRESHOLD)
    confident = np.maximum(p, 1 - p) >= threshold
    label = np.where(~confident, "Uncertain", np.where(p >= 0.5, pos, neg))
    shown = ["" if h is None or (isinstance(h, float) and h != h) else str(h)[:70]
             for h in headlines]            # None / NaN are shown as empty text
    return pd.DataFrame({"headline": shown,
                         f"p_{pos}": p.round(3), "prediction": label})


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def _show(title, df):
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    print(df.round(4).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description="Ablation, stress test and style diagnostics.")
    p.add_argument("--task", choices=list(config.TASKS), default="fake")
    p.add_argument("--what", default="ablation,chrono,sensitivity,terms,examples")
    p.add_argument("--cv-folds", type=int, default=3)
    p.add_argument("--sample", type=int, default=0, help="use only N train rows (quick test)")
    a = p.parse_args(argv)
    what = {w.strip() for w in a.what.split(",")}
    sample = a.sample or None
    out_dir = Path(config.REPORTS_DIR) / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(df, name):
        df.to_csv(out_dir / f"{a.task}_{name}.csv", index=False)

    if "ablation" in what:
        df = run_ablation(a.task, cv_folds=a.cv_folds, sample=sample)
        _show("ABLATION: does the score depend on style features?", df)
        save(df, "ablation")
    if "chrono" in what and a.task == "fake":
        df = chronological_stress_test()
        _show("CHRONOLOGICAL STRESS TEST: train on old, test on newer headlines", df)
        save(df, "chronological")
    if "sensitivity" in what:
        df = compare_style_sensitivity(a.task, sample=sample)
        _show("STYLE SENSITIVITY: genuine NEGATIVE-class headlines, only the style changed", df)
        save(df, "style_sensitivity")
    if "terms" in what:
        for fs in ("tfidf_only", "tfidf_numeric_all"):
            terms = top_terms(fit_for_terms(a.task, fs, sample=sample))
            _show(f"TOP TERMS pushing towards POSITIVE class (feature set: {fs})", terms["positive"])
            _show(f"TOP TERMS pushing towards NEGATIVE class (feature set: {fs})", terms["negative"])
            if fs == "tfidf_numeric_all":
                _show("NUMERIC FEATURE WEIGHTS (scaled 0-1)", terms["numeric"])
                save(terms["numeric"], "numeric_weights")
            save(terms["positive"], f"top_terms_positive_{fs}")
            save(terms["negative"], f"top_terms_negative_{fs}")
    if "examples" in what:
        _show("SMOKE TEST with the saved model (illustration only, no ground truth)",
              smoke_predict(a.task))
    print(f"\nCSV files saved in: {out_dir}")


if __name__ == "__main__":
    main()