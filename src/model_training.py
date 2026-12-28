"""
src/model_training.py
Train, compare and save the Fake-News and Clickbait models.

    python -m src.model_training --task both
    python -m src.model_training --task fake --cv-folds 3 --sample 10000   # quick check

Protocol (no test-set peeking):
  1. every algorithm is scored with stratified CROSS-VALIDATION on the TRAIN split
  2. the best algorithm is chosen by that CV score (config.SELECTION_METRIC)
  3. each algorithm is fitted on the full train split and scored ONCE on the
     held-out TEST split. These numbers are only reported, never used to choose.
"""
import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from src.data_cleaning import compute_dataset_version
from src.data_loader import DatasetError, read_csv_safe, validate_columns
from src.feature_engineering import FEATURE_NAMES, build_feature_transformer, feature_config
from src.logger import get_logger
from src.model_evaluation import cross_validate_model, evaluate_model, uppercase_sensitivity

logger = get_logger(__name__)

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "naive_bayes": "Multinomial Naive Bayes",
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine (linear, calibrated)",
}

FEATURE_SETS = {
    "tfidf_only": {"use_numeric": False},
    "tfidf_numeric_all": {},
    "tfidf_numeric_no_style": {
        "numeric_features": [f for f in FEATURE_NAMES if f not in config.STYLE_PRONE_FEATURES],
    },
}

LIMITATIONS = {
    "fake": [
        "Headline-only model: it cannot verify whether a story is factually true.",
        "ISOT real news is mostly Reuters and fake news comes from other sites, so the "
        "model can learn publisher style (capitals, 'VIDEO' tags) instead of misinformation.",
        "Scores on the ISOT test split are optimistic for headlines from other sources.",
        "Words like 'video' and 'watch' are strong Fake signals in ISOT but are formatting "
        "tags of particular sites, not signs of misinformation.",
        "Probabilities are very confident on ISOT-like text; they are NOT calibrated for "
        "headlines from other publishers.",
    ],
    "clickbait": [
        "Labels come from two public datasets with different collection methods.",
        "Non-clickbait headlines come from news sites, clickbait from viral sites, so "
        "publisher style is partly mixed into the label.",
        "Headline-only language model: it estimates clickbait style, not truth.",
    ],
}


class ModelNotFoundError(Exception):
    """Raised when saved model files are missing or unreadable."""


# ----------------------------------------------------------------------
# Tasks, labels, data
# ----------------------------------------------------------------------
def get_task(task: str) -> dict:
    if task not in config.TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(config.TASKS)}.")
    return config.TASKS[task]


def encode_labels(labels, positive_label, negative_label) -> np.ndarray:
    """Text labels -> 1 (positive) / 0 (negative). Anything else is an error."""
    s = pd.Series(labels).reset_index(drop=True)
    bad = ~s.isin([positive_label, negative_label])
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} label(s) are not '{positive_label}' or '{negative_label}'.")
    return (s == positive_label).astype(int).to_numpy()


def load_task_data(task: str, data_dir=config.PROCESSED_DIR):
    """Read the saved train/test split of a task. Returns (train_df, test_df)."""
    spec, data_dir = get_task(task), Path(data_dir)
    frames = []
    for key in ("train_file", "test_file"):
        path = data_dir / spec[key]
        if not path.is_file():
            raise DatasetError(
                f"{path.name} not found in {data_dir}. Run: python -m src.data_cleaning "
                "and then python -m src.data_split")
        df = read_csv_safe(path)
        validate_columns(df, ["headline", spec["label_col"]], path.name)
        frames.append(df)
    return frames[0], frames[1]


def _subsample(df, label_col, n, seed):
    """Stratified random subset of n rows (for quick experiments)."""
    if n is None or n <= 0 or n >= len(df):
        return df
    _, sub = train_test_split(df, test_size=n, stratify=df[label_col], random_state=seed)
    return sub.reset_index(drop=True)


# ----------------------------------------------------------------------
# Models and pipelines
# ----------------------------------------------------------------------
def build_classifier(name: str, seed: int = config.RANDOM_SEED, params: dict = None):
    """Create an unfitted classifier. `params` overrides defaults (used in tests)."""
    params = params or {}
    if name == "logistic_regression":
        base = dict(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
        return LogisticRegression(**{**base, **params})
    if name == "naive_bayes":
        return MultinomialNB(**{**dict(alpha=1.0), **params})
    if name == "random_forest":
        base = dict(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                    class_weight="balanced_subsample", random_state=seed)
        return RandomForestClassifier(**{**base, **params})
    if name == "svm":
        # LinearSVC has no probabilities; calibration adds them (needed for the
        # probability display and the 'Uncertain' threshold).
        base = dict(class_weight="balanced", random_state=seed)
        return CalibratedClassifierCV(LinearSVC(**{**base, **params}), cv=3, method="sigmoid")
    raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_LABELS)}.")


def build_pipeline(model_name, feature_set=config.DEFAULT_FEATURE_SET,
                   tfidf_params=None, classifier_params=None) -> Pipeline:
    """features (TF-IDF + numeric) -> classifier, as ONE object.

    Because everything is inside one Pipeline, prediction automatically uses
    the same preprocessing and feature extraction as training.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{feature_set}'. Choose from {list(FEATURE_SETS)}.")
    transformer = build_feature_transformer(tfidf_params=tfidf_params, **FEATURE_SETS[feature_set])
    return Pipeline([("features", transformer),
                     ("clf", build_classifier(model_name, params=classifier_params))])


# ----------------------------------------------------------------------
# Training / comparison
# ----------------------------------------------------------------------
def _dataset_version(spec, data_dir, train_df):
    """Version recorded by data_cleaning, or a fingerprint of the train data."""
    report = Path(data_dir) / spec["cleaning_report"]
    try:
        return json.loads(report.read_text(encoding="utf-8"))["dataset_version"]
    except (OSError, KeyError, ValueError):
        return compute_dataset_version(train_df[["headline", spec["label_col"]]])


def _library_versions() -> dict:
    import sklearn
    import scipy
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__}


def build_comparison_table(results, best_name) -> pd.DataFrame:
    rows = []
    for r in results:
        m, cv = r["test"]["metrics"], r["cv"]
        rows.append({
            "model": r["name"], "model_label": MODEL_LABELS[r["name"]],
            "cv_f1_macro_mean": cv["f1_macro"]["mean"], "cv_f1_macro_std": cv["f1_macro"]["std"],
            "cv_roc_auc_mean": cv["roc_auc"]["mean"],
            "test_accuracy": m["accuracy"], "test_precision": m["precision"],
            "test_recall": m["recall"], "test_f1": m["f1"], "test_f1_macro": m["f1_macro"],
            "test_roc_auc": m["roc_auc"], "uncertain_rate": r["test"]["uncertain"]["uncertain_rate"],
            "fit_seconds": round(r["fit_seconds"], 2), "selected": r["name"] == best_name,
        })
    return pd.DataFrame(rows)


def train_task(task, feature_set=config.DEFAULT_FEATURE_SET, models=None,
               cv_folds=config.CV_FOLDS, sample=None, save=True,
               data_dir=config.PROCESSED_DIR, model_dir=None,
               tfidf_params=None, classifier_params=None, n_jobs=1,
               selection_metric=config.SELECTION_METRIC) -> dict:
    """Compare all algorithms for one task and (optionally) save the best pipeline."""
    spec = get_task(task)
    models = list(models or MODEL_LABELS)
    for name in models:
        if name not in MODEL_LABELS:
            raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_LABELS)}.")
    pos, neg, label_col = spec["positive_label"], spec["negative_label"], spec["label_col"]

    train_df, test_df = load_task_data(task, data_dir)
    n_train_full = len(train_df)
    train_df = _subsample(train_df, label_col, sample, config.RANDOM_SEED)
    X_train, X_test = train_df[["headline"]], test_df[["headline"]]
    y_train = encode_labels(train_df[label_col], pos, neg)
    y_test = encode_labels(test_df[label_col], pos, neg)
    classifier_params = classifier_params or {}

    results = []
    for name in models:
        logger.info("[%s] %s: cross-validation (%d folds) ...", task, name, cv_folds)
        pipe = build_pipeline(name, feature_set, tfidf_params, classifier_params.get(name))
        cv = cross_validate_model(pipe, X_train, y_train, folds=cv_folds, n_jobs=n_jobs)
        logger.info("[%s] %s: fitting on full train split ...", task, name)
        pipe = build_pipeline(name, feature_set, tfidf_params, classifier_params.get(name))
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - t0
        test_eval = evaluate_model(pipe, X_test, y_test, neg, pos)
        results.append({"name": name, "cv": cv, "test": test_eval,
                        "pipeline": pipe, "fit_seconds": fit_seconds})

    # choose by CROSS-VALIDATION only (the test split is not used here)
    best = max(results, key=lambda r: r["cv"][selection_metric]["mean"])
    comparison = build_comparison_table(results, best["name"])

    # capital-letter shortcut check on genuine NEGATIVE-class test headlines
    negatives = X_test.loc[y_test == 0].head(1000)
    probe = uppercase_sensitivity(best["pipeline"], negatives) if len(negatives) else None
    style_check = {
        "uppercase_probe": probe,
        "flagged": bool(probe and probe["share_flipped"] > 0.05),
        "note": "Share of negative-class test headlines whose predicted class flips when "
                "written in CAPITALS. Should be ~0 for a model that reads language.",
    }

    numeric = FEATURE_SETS[feature_set].get(
        "numeric_features", [] if FEATURE_SETS[feature_set].get("use_numeric") is False else None)
    now = datetime.now(timezone.utc)
    metadata = {
        "task": task, "task_title": spec["title"],
        "model_name": best["name"], "model_type": MODEL_LABELS[best["name"]],
        "model_version": f"{task}-{now:%Y%m%d-%H%M%S}",
        "training_date": now.isoformat(timespec="seconds"),
        "dataset": {
            "train_file": spec["train_file"], "test_file": spec["test_file"],
            "dataset_version": _dataset_version(spec, data_dir, train_df),
            "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
            "train_rows_full": int(n_train_full),
            "train_subsampled": len(train_df) < n_train_full,
            "train_class_distribution": {str(k): int(v) for k, v in train_df[label_col].value_counts().items()},
        },
        "label_mapping": {"positive_label": pos, "negative_label": neg,
                          "encoding": {"0": neg, "1": pos}},
        "feature_set": feature_set,
        "feature_config": feature_config(numeric),
        "selection": {"metric": selection_metric, "based_on": "cross-validation on train split",
                      "cv_folds": cv_folds},
        "cv_metrics": best["cv"],
        "test_metrics": best["test"]["metrics"],
        "confusion_matrix": best["test"]["confusion_matrix"],
        "uncertain_summary": best["test"]["uncertain"],
        "style_check": style_check,
        "uncertain_threshold": config.UNCERTAIN_THRESHOLD,
        "random_seed": config.RANDOM_SEED,
        "library_versions": _library_versions(),
        "all_models": comparison.to_dict(orient="records"),
        "limitations": LIMITATIONS[task],
    }

    paths = {}
    if save:
        paths = save_artifacts(model_dir or spec["model_dir"], best["pipeline"],
                               metadata, comparison)
    return {"task": task, "best": best["name"], "comparison": comparison,
            "results": results, "metadata": metadata, "paths": paths}


# ----------------------------------------------------------------------
# Saving / loading
# ----------------------------------------------------------------------
def _atomic_write(path: Path, writer):
    """Write to a temp file, then replace, so a crash never leaves a half file."""
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def save_artifacts(model_dir, pipeline, metadata, comparison) -> dict:
    """Save pipeline.joblib, metadata.json and model_comparison.csv."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {"pipeline": model_dir / "pipeline.joblib",
             "metadata": model_dir / "metadata.json",
             "comparison": model_dir / "model_comparison.csv"}
    _atomic_write(paths["pipeline"], lambda p: joblib.dump(pipeline, p, compress=3))
    _atomic_write(paths["metadata"], lambda p: p.write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"))
    _atomic_write(paths["comparison"], lambda p: comparison.to_csv(p, index=False))
    logger.info("Saved model '%s' to %s", metadata["model_name"], model_dir)
    return paths


def load_model_artifacts(model_dir):
    """Load (pipeline, metadata). Only load files you trained yourself:
    joblib/pickle files can run code when opened."""
    model_dir = Path(model_dir)
    pipe_path, meta_path = model_dir / "pipeline.joblib", model_dir / "metadata.json"
    if not pipe_path.is_file() or not meta_path.is_file():
        raise ModelNotFoundError(
            f"Model files not found in {model_dir}. Train first: python -m src.model_training")
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        pipeline = joblib.load(pipe_path)
    except Exception as exc:
        raise ModelNotFoundError(f"Could not read model in {model_dir}: {exc}") from exc
    return pipeline, metadata


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------
def print_summary(result: dict) -> None:
    """Print two narrow tables (validation + test) and the key warnings."""
    md, comp = result["metadata"], result["comparison"]
    print("\n" + "=" * 90)
    print(f"TASK: {md['task_title']}   feature set: {md['feature_set']}   "
          f"train rows: {md['dataset']['train_rows']}   test rows: {md['dataset']['test_rows']}")

    print("\nA) VALIDATION (cross-validation on the train split) - used to CHOOSE the model")
    print(comp[["model", "cv_f1_macro_mean", "cv_f1_macro_std", "cv_roc_auc_mean",
                "fit_seconds", "selected"]].round(4).to_string(index=False))

    print("\nB) TEST (held-out split, looked at only once) - for reporting, not for choosing")
    print(comp[["model", "test_accuracy", "test_precision", "test_recall", "test_f1",
                "test_f1_macro", "test_roc_auc", "uncertain_rate"]].round(4).to_string(index=False))

    print(f"\nBest model (chosen by CV {md['selection']['metric']}): {md['model_type']}")
    cm = md["confusion_matrix"]
    print("Confusion matrix (rows=actual, cols=predicted)", cm["labels"], "->", cm["matrix"])
    u = md["uncertain_summary"]
    acc = u["accuracy_confident"]
    print(f"Uncertain threshold {u['threshold']}: {u['uncertain_rate']:.1%} of test headlines "
          f"would be 'Uncertain'; accuracy on the rest: "
          f"{'n/a' if acc is None else format(acc, '.3f')}")
    sc = md["style_check"]
    if sc["uppercase_probe"]:
        flip = sc["uppercase_probe"]["share_flipped"]
        pos = md["label_mapping"]["positive_label"]
        status = "WARNING: capital-letter shortcut!" if sc["flagged"] else "OK"
        print(f"Uppercase check: writing {sc['uppercase_probe']['n_headlines']} negative-class "
              f"headlines in CAPITALS flips {flip:.1%} to '{pos}'  ->  {status}")
    for note in md["limitations"]:
        print(" - NOTE:", note)
    if result["paths"]:
        print("Saved to:", Path(next(iter(result["paths"].values()))).parent)


def main(argv=None):
    p = argparse.ArgumentParser(description="Train fake-news and clickbait models.")
    p.add_argument("--task", choices=["fake", "clickbait", "both"], default="both")
    p.add_argument("--feature-set", choices=list(FEATURE_SETS), default=config.DEFAULT_FEATURE_SET)
    p.add_argument("--models", default=",".join(MODEL_LABELS),
                   help="comma separated, e.g. logistic_regression,naive_bayes")
    p.add_argument("--cv-folds", type=int, default=config.CV_FOLDS)
    p.add_argument("--sample", type=int, default=0, help="use only N train rows (quick test)")
    p.add_argument("--no-save", action="store_true", help="do not overwrite saved models")
    a = p.parse_args(argv)

    tasks = list(config.TASKS) if a.task == "both" else [a.task]
    for task in tasks:
        res = train_task(task, a.feature_set, a.models.split(","), a.cv_folds,
                         a.sample or None, save=not a.no_save)
        print_summary(res)


if __name__ == "__main__":
    main()