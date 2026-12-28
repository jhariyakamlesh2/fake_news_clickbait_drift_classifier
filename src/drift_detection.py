"""
src/drift_detection.py
Drift monitoring.

PART 1 (this file now): DATA DRIFT
    psi(), ks_result()             single-feature tests
    numeric_drift_report()         per-feature table + dataset summary
    text_drift_report()            words / vocabulary / domain-classifier drift
    run_evidently_drift()          Evidently AI report (optional layer)
    run_data_drift()               everything together

Data drift = the INPUT changed. It does NOT mean the model got worse; that
needs verified labels (concept drift, a later part of this module).
"""
import warnings
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

import config
from src.feature_engineering import extract_features
from src.logger import get_logger
from src.preprocessing import preprocess_for_model, preserve_original

logger = get_logger(__name__)


class DriftError(Exception):
    """Raised when drift cannot be computed (no data, too little data, bad input)."""


MONITORED_FEATURES = [
    "word_count", "char_length", "uppercase_ratio",
    "sentiment_score", "exclamation_count", "question_count",
]

STATUS_NONE, STATUS_WARNING = "No drift", "Warning"
STATUS_DRIFT, STATUS_LOW = "Drift detected", "Insufficient data"
_SEVERITY = {STATUS_NONE: 0, STATUS_WARNING: 1, STATUS_DRIFT: 2}

LIMITATIONS = [
    "PSI and KS thresholds are common rules of thumb, not statistical guarantees. "
    "Tune them on your own data.",
    "PSI depends on the binning and on sample size; tiny samples give noisy values.",
    "The KS test flags even tiny differences when samples are large, so an effect-size "
    "minimum (D) is required as well.",
    "Text drift (domain classifier) reacts to ANY change in wording, including new "
    "topics. A topic change is real data drift but not necessarily a problem.",
    "Data drift does not prove that the model became worse. Performance change can "
    "only be shown with verified labels (concept drift).",
    "The result depends on which period you choose as the reference.",
]


@dataclass(frozen=True)
class DriftThresholds:
    """All drift thresholds in one place (defaults come from config.py)."""
    psi_moderate: float = config.PSI_THRESHOLD_MODERATE
    psi_high: float = config.PSI_THRESHOLD_HIGH
    ks_alpha: float = config.KS_P_VALUE_THRESHOLD
    ks_min_statistic: float = config.KS_MIN_STATISTIC
    drift_share: float = config.DRIFT_SHARE_THRESHOLD
    min_samples: int = config.MIN_DRIFT_SAMPLES
    text_auc_warning: float = config.TEXT_AUC_WARNING
    text_auc_drift: float = config.TEXT_AUC_DRIFT
    oov_increase_warning: float = config.OOV_INCREASE_WARNING


# ----------------------------------------------------------------------
# Single-feature statistics
# ----------------------------------------------------------------------
def _clean_numeric(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise DriftError(f"No valid numeric values in the {name} data.")
    return arr


def _inner_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    """Interior bin edges taken from the REFERENCE data only.

    - constant reference: 3 bins (below / equal / above)
    - few distinct values (counts such as 0,1,2): one bin per value
    - otherwise: quantile bins
    """
    uniq = np.unique(reference)
    if len(uniq) == 1:
        return np.array([uniq[0] - 0.5, uniq[0] + 0.5])
    if len(uniq) <= bins:
        return (uniq[:-1] + uniq[1:]) / 2.0
    return np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))


def psi(reference, current, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of `current` against `reference`.

    PSI = sum((cur% - ref%) * ln(cur% / ref%)) over bins built from the reference.
    Rule of thumb: <0.10 stable, 0.10-0.25 moderate, >0.25 large shift.
    """
    if bins < 2:
        raise DriftError("PSI needs at least 2 bins.")
    ref, cur = _clean_numeric(reference, "reference"), _clean_numeric(current, "current")
    inner = _inner_edges(ref, bins)
    n_bins = len(inner) + 1
    p = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_bins) / ref.size
    q = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_bins) / cur.size
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def psi_level(value: float, thresholds: DriftThresholds = None) -> str:
    t = thresholds or DriftThresholds()
    if value >= t.psi_high:
        return "high"
    return "moderate" if value >= t.psi_moderate else "stable"


def ks_result(reference, current):
    """Two-sample Kolmogorov-Smirnov test. Returns (statistic D, p-value)."""
    ref, cur = _clean_numeric(reference, "reference"), _clean_numeric(current, "current")
    res = stats.ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


# ----------------------------------------------------------------------
# Numeric feature drift
# ----------------------------------------------------------------------
def numeric_drift_report(reference: pd.DataFrame, current: pd.DataFrame,
                         features=None, thresholds: DriftThresholds = None) -> pd.DataFrame:
    """One row per feature: statistics, PSI, KS and a status.

    status = 'drift'   if PSI >= psi_high
             'warning' if PSI >= psi_moderate, or KS significant AND D >= ks_min_statistic
             'stable'  otherwise
    """
    t = thresholds or DriftThresholds()
    features = list(features or MONITORED_FEATURES)
    missing = [f for f in features if f not in reference.columns or f not in current.columns]
    if missing:
        raise DriftError(f"Feature column(s) missing from the data: {missing}")

    rows = []
    for f in features:
        ref, cur = _clean_numeric(reference[f], "reference"), _clean_numeric(current[f], "current")
        value = psi(ref, cur)
        d, p = ks_result(ref, cur)
        ks_drift = (p < t.ks_alpha) and (d >= t.ks_min_statistic)
        status = ("drift" if value >= t.psi_high
                  else "warning" if (value >= t.psi_moderate or ks_drift) else "stable")
        rows.append({
            "feature": f,
            "ref_mean": ref.mean(), "cur_mean": cur.mean(),
            "ref_std": ref.std(), "cur_std": cur.std(),
            "psi": value, "psi_level": psi_level(value, t),
            "ks_statistic": d, "ks_p_value": p, "ks_drift": bool(ks_drift),
            "status": status, "drifted": status == "drift",
            "n_reference": int(ref.size), "n_current": int(cur.size),
            "low_sample": bool(min(ref.size, cur.size) < t.min_samples),
        })
    return pd.DataFrame(rows)


def summarize_numeric_drift(report: pd.DataFrame, thresholds: DriftThresholds = None) -> dict:
    """Dataset-level status from the per-feature table."""
    t = thresholds or DriftThresholds()
    if report.empty:
        raise DriftError("Empty drift report.")
    n_ref, n_cur = int(report["n_reference"].min()), int(report["n_current"].min())
    share = float(report["drifted"].mean())
    drifted = report.loc[report["drifted"], "feature"].tolist()
    warned = report.loc[report["status"] == "warning", "feature"].tolist()
    if min(n_ref, n_cur) < t.min_samples:
        status = STATUS_LOW
    elif share >= t.drift_share:
        status = STATUS_DRIFT
    elif drifted or warned:
        status = STATUS_WARNING
    else:
        status = STATUS_NONE
    return {"status": status, "drift_score": share,
            "mean_psi": float(report["psi"].mean()),
            "n_features": int(len(report)),
            "drifted_features": drifted, "warning_features": warned,
            "n_reference": n_ref, "n_current": n_cur}


# ----------------------------------------------------------------------
# Text (TF-IDF / vocabulary) drift
# ----------------------------------------------------------------------
def _binary_psi(p, q, eps=1e-4):
    """PSI for a yes/no variable (term present in headline). Arrays of shares."""
    p, q = np.clip(p, eps, 1 - eps), np.clip(q, eps, 1 - eps)
    return (q - p) * np.log(q / p) + ((1 - q) - (1 - p)) * np.log((1 - q) / (1 - p))


def _model_texts(headlines) -> list:
    return [t for t in (preprocess_for_model(h) for h in headlines) if t]


def _domain_classifier(ref_texts, cur_texts, max_samples, seed, folds=3, n_terms=15):
    """Can a classifier tell reference text from current text?

    ROC-AUC ~0.5: indistinguishable (no text drift). Close to 1.0: very different.
    The classifier's strongest words show WHAT changed.
    """
    n = min(len(ref_texts), len(cur_texts), max_samples)
    rng = np.random.default_rng(seed)
    r = rng.choice(len(ref_texts), n, replace=False)
    c = rng.choice(len(cur_texts), n, replace=False)
    texts = [ref_texts[i] for i in r] + [cur_texts[i] for i in c]
    y = np.r_[np.zeros(n), np.ones(n)]
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"\S+", lowercase=False, min_df=2,
                                  max_features=20000, sublinear_tf=True)),
        ("lr", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
    try:
        cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
        proba = cross_val_predict(pipe, texts, y, cv=cv, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, proba))
        pipe.fit(texts, y)
    except ValueError as exc:
        raise DriftError(f"Text drift could not be computed: {exc}") from exc
    names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["lr"].coef_[0]
    order = np.argsort(coef)
    return auc, names[order[::-1][:n_terms]].tolist(), names[order[:n_terms]].tolist()


def text_drift_report(reference_headlines, current_headlines, thresholds: DriftThresholds = None,
                      top_k_terms: int = 200, max_samples: int = 5000,
                      seed: int = config.RANDOM_SEED) -> dict:
    """Word-level drift between two sets of headlines (after the model's own preprocessing).

    Three signals:
      domain_auc        a classifier tries to tell reference from current (0.5 = no drift)
      oov_*             share of current words never seen in (half of) the reference
      drifted_terms     most frequent reference words whose frequency changed (binary PSI)
    """
    t = thresholds or DriftThresholds()
    ref_texts, cur_texts = _model_texts(reference_headlines), _model_texts(current_headlines)
    if min(len(ref_texts), len(cur_texts)) < t.min_samples:
        raise DriftError(
            f"Text drift needs at least {t.min_samples} usable headlines in each dataset "
            f"(reference: {len(ref_texts)}, current: {len(cur_texts)}).")

    # out-of-vocabulary: vocabulary from half of the reference; the other half is the baseline
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ref_texts))
    half = len(ref_texts) // 2
    counts = Counter(tok for i in perm[:half] for tok in ref_texts[i].split())
    vocab = {w for w, c in counts.items() if c >= 2}

    def oov_rate(texts):
        toks = [tok for tx in texts for tok in tx.split()]
        return float(np.mean([tok not in vocab for tok in toks])) if toks else 0.0

    oov_ref = oov_rate([ref_texts[i] for i in perm[half:]])
    oov_cur = oov_rate(cur_texts)

    # frequency drift of the most common reference words
    df_ref = Counter(tok for tx in ref_texts for tok in set(tx.split()))
    df_cur = Counter(tok for tx in cur_texts for tok in set(tx.split()))
    terms = [w for w, _ in df_ref.most_common(top_k_terms)]
    p = np.array([df_ref[w] / len(ref_texts) for w in terms])
    q = np.array([df_cur.get(w, 0) / len(cur_texts) for w in terms])
    term_psi = _binary_psi(p, q)
    table = pd.DataFrame({"term": terms, "ref_share": p, "cur_share": q,
                          "abs_change": np.abs(q - p), "psi": term_psi})
    table = table.sort_values("psi", ascending=False).reset_index(drop=True)

    auc, more_current, more_reference = _domain_classifier(ref_texts, cur_texts, max_samples, seed)
    oov_increase = oov_cur - oov_ref
    if auc >= t.text_auc_drift:
        status = STATUS_DRIFT
    elif auc >= t.text_auc_warning or oov_increase >= t.oov_increase_warning:
        status = STATUS_WARNING
    else:
        status = STATUS_NONE
    return {
        "status": status, "domain_auc": auc,
        "oov_rate_reference": oov_ref, "oov_rate_current": oov_cur, "oov_increase": float(oov_increase),
        "n_terms_checked": int(len(terms)),
        "term_drift_share": float((term_psi >= t.psi_moderate).mean()) if len(terms) else 0.0,
        "drifted_terms": table.head(15),
        "terms_more_in_current": more_current, "terms_more_in_reference": more_reference,
        "n_reference": len(ref_texts), "n_current": len(cur_texts),
    }


# ----------------------------------------------------------------------
# Evidently AI (optional layer)
# ----------------------------------------------------------------------
def _sample(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    return df if len(df) <= max_rows else df.sample(n=max_rows, random_state=seed)


def _evidently_new(ref, cur, columns, html_path):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    definition = DataDefinition(numerical_columns=list(columns))
    snapshot = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(cur, data_definition=definition),
        Dataset.from_pandas(ref, data_definition=definition))
    result = {"api": "evidently>=0.7", "columns": []}
    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("DriftedColumnsCount"):
            result["drifted_columns_count"] = int(m["value"]["count"])
            result["drifted_columns_share"] = float(m["value"]["share"])
        elif cfg.get("type", "").endswith("ValueDrift"):
            method, thr, val = cfg.get("method", ""), float(cfg.get("threshold", 0.05)), float(m["value"])
            drifted = val < thr if "p_value" in method else val >= thr   # p-value vs distance
            result["columns"].append({"column": cfg.get("column"), "method": method,
                                      "value": val, "threshold": thr, "drifted": bool(drifted)})
    if html_path:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_path))
    return result


def _evidently_legacy(ref, cur, columns, html_path):
    from evidently.legacy.metric_preset import DataDriftPreset
    from evidently.legacy.report import Report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=cur)
    # the per-column details live in the 'DataDriftTable' metric, not always at index 0
    results = [m["result"] for m in report.as_dict()["metrics"]]
    res = next(r for r in results if "drift_by_columns" in r)
    out = {"api": "evidently.legacy",
           "drifted_columns_count": int(res["number_of_drifted_columns"]),
           "drifted_columns_share": float(res["share_of_drifted_columns"]), "columns": []}
    for col, info in res["drift_by_columns"].items():
        out["columns"].append({"column": col, "method": info.get("stattest_name"),
                               "value": float(info.get("drift_score")),
                               "threshold": float(info.get("stattest_threshold")),
                               "drifted": bool(info.get("drift_detected"))})
    if html_path:
        Path(html_path).parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(html_path))
    return out


def run_evidently_drift(reference: pd.DataFrame, current: pd.DataFrame, columns,
                        html_path=None, max_rows: int = config.DRIFT_MAX_ROWS,
                        seed: int = config.RANDOM_SEED) -> dict:
    """Evidently data-drift report on numeric columns. Tries the 0.7 API, then the legacy one.

    Raises DriftError if Evidently cannot run. run_data_drift() catches that,
    so the rest of the drift analysis still works without Evidently.
    """
    columns = list(columns)
    ref, cur = _sample(reference[columns], max_rows, seed), _sample(current[columns], max_rows, seed)
    errors = []
    for runner in (_evidently_new, _evidently_legacy):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = runner(ref, cur, columns, html_path)
            result["html_path"] = str(html_path) if html_path else None
            result["available"] = True
            return result
        except Exception as exc:                       # API differs between versions
            errors.append(f"{getattr(runner, '__name__', runner)}: {exc}")
    raise DriftError("Evidently could not run. " + " | ".join(errors))


# ----------------------------------------------------------------------
# Everything together
# ----------------------------------------------------------------------
def _headline_series(data, name: str) -> pd.Series:
    """Accept a list / Series / DataFrame('headline'); drop empty rows; error if nothing is left."""
    if data is None:
        raise DriftError(f"No {name} dataset was given.")
    if isinstance(data, pd.DataFrame):
        if "headline" not in data.columns:
            raise DriftError(f"The {name} dataset has no 'headline' column.")
        data = data["headline"]
    series = pd.Series(list(data), dtype=object)
    cleaned = series.map(preserve_original)
    cleaned = cleaned[cleaned != ""].reset_index(drop=True)
    if cleaned.empty:
        raise DriftError(f"The {name} dataset has no usable headlines (empty or missing).")
    return cleaned


def describe_features(features: pd.DataFrame) -> pd.DataFrame:
    """count / mean / std / min / quartiles / max for each monitored feature."""
    return features.describe().T.round(4)


def run_data_drift(reference_headlines, current_headlines, thresholds: DriftThresholds = None,
                   features=None, use_text: bool = True, use_evidently: bool = True,
                   evidently_html_path=None, max_rows: int = config.DRIFT_MAX_ROWS,
                   seed: int = config.RANDOM_SEED) -> dict:
    """Full data-drift analysis of `current` against `reference`.

    Returns a dict with: status, drift_score, numeric (table), numeric_summary,
    reference_stats, current_stats, text, evidently, thresholds, limitations.
    """
    t = thresholds or DriftThresholds()
    features = list(features or MONITORED_FEATURES)
    ref = _headline_series(reference_headlines, "reference")
    cur = _headline_series(current_headlines, "current")
    if len(ref) > max_rows:
        ref = ref.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    if len(cur) > max_rows:
        cur = cur.sample(n=max_rows, random_state=seed).reset_index(drop=True)

    ref_feat, cur_feat = extract_features(ref), extract_features(cur)
    table = numeric_drift_report(ref_feat, cur_feat, features, t)
    summary = summarize_numeric_drift(table, t)
    statuses = [summary["status"]]

    text = None
    if use_text:
        try:
            text = text_drift_report(ref, cur, t, seed=seed)
            statuses.append(text["status"])
        except DriftError as exc:
            text = {"status": STATUS_LOW, "error": str(exc)}

    evidently = None
    if use_evidently:
        try:
            evidently = run_evidently_drift(ref_feat, cur_feat, features, evidently_html_path, max_rows, seed)
        except DriftError as exc:
            evidently = {"available": False, "error": str(exc)}

    if summary["status"] == STATUS_LOW:                 # too few rows: say so, do not guess
        overall = STATUS_LOW
    else:                                               # worst of numeric and text status
        overall = max((s for s in statuses if s in _SEVERITY), key=_SEVERITY.get)
    return {
        "status": overall, "drift_score": summary["drift_score"],
        "numeric": table, "numeric_summary": summary,
        "reference_stats": describe_features(ref_feat[features]),
        "current_stats": describe_features(cur_feat[features]),
        "text": text, "evidently": evidently,
        "n_reference": int(len(ref)), "n_current": int(len(cur)),
        "thresholds": asdict(t), "limitations": LIMITATIONS,
    }


# ======================================================================
# PART 2: PREDICTION DRIFT, CONCEPT DRIFT, ISOT DEMO
# ======================================================================
import argparse
import json

from src.data_cleaning import make_dedup_key
from src.data_loader import read_csv_safe
from sklearn.model_selection import cross_validate
from src.model_training import build_pipeline, encode_labels
from src.prediction import STATUS_INVALID, STATUS_UNCERTAIN, Predictor

STATUS_NOT_ASSESSABLE = "Not assessable"
STATUS_DEGRADED, STATUS_STABLE = "Performance degradation", "No degradation"
SHARE_CHANGE_WARNING = 0.05      # a status share must move by >= 5 points to matter


# ----------------------------------------------------------------------
# Prediction drift (no labels needed)
# ----------------------------------------------------------------------
def _valid_statuses(statuses, name: str):
    """Drop missing / 'Invalid' rows. Returns (list of status text, number of invalid rows)."""
    if statuses is None:
        raise DriftError(f"No {name} predictions were given.")
    s = pd.Series(list(statuses), dtype=object)
    s = s[s.notna()]
    n_invalid = int((s == STATUS_INVALID).sum())
    s = s[s != STATUS_INVALID].astype(str)
    if s.empty:
        raise DriftError(f"The {name} predictions contain no valid statuses.")
    return s.tolist(), n_invalid


def _category_psi(p, q, eps: float = 1e-4) -> float:
    p, q = np.clip(np.asarray(p, float), eps, None), np.clip(np.asarray(q, float), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def compare_prediction_distributions(reference_statuses, current_statuses, categories=None,
                                     thresholds: DriftThresholds = None,
                                     min_share_change: float = SHARE_CHANGE_WARNING) -> dict:
    """Did the MIX of predictions change? (e.g. Fake / Real / Uncertain shares)

    Uses PSI on the category shares plus a chi-square test. A change is only a
    'Warning' by chi-square when it is significant AND at least `min_share_change`
    (5 percentage points) in some category, because large samples make tiny
    changes 'significant'. 'Invalid' rows are not predictions and are excluded.
    """
    t = thresholds or DriftThresholds()
    ref, n_inv_ref = _valid_statuses(reference_statuses, "reference")
    cur, n_inv_cur = _valid_statuses(current_statuses, "current")
    cats = list(categories) if categories else []
    cats += sorted((set(ref) | set(cur)) - set(cats))

    c_ref = np.array([ref.count(c) for c in cats], dtype=float)
    c_cur = np.array([cur.count(c) for c in cats], dtype=float)
    p, q = c_ref / c_ref.sum(), c_cur / c_cur.sum()
    value = _category_psi(p, q)

    table = np.vstack([c_ref, c_cur])[:, (c_ref + c_cur) > 0]
    p_value = float(stats.chi2_contingency(table)[1]) if table.shape[1] >= 2 else 1.0
    max_change = float(np.max(np.abs(q - p)))

    if min(len(ref), len(cur)) < t.min_samples:
        status = STATUS_LOW
    elif value >= t.psi_high:
        status = STATUS_DRIFT
    elif value >= t.psi_moderate or (p_value < t.ks_alpha and max_change >= min_share_change):
        status = STATUS_WARNING
    else:
        status = STATUS_NONE
    return {
        "status": status, "psi": value, "chi2_p_value": p_value, "max_abs_share_change": max_change,
        "categories": cats,
        "shares_reference": {c: round(float(v), 4) for c, v in zip(cats, p)},
        "shares_current": {c: round(float(v), 4) for c, v in zip(cats, q)},
        "counts_reference": {c: int(v) for c, v in zip(cats, c_ref)},
        "counts_current": {c: int(v) for c, v in zip(cats, c_cur)},
        "n_reference": len(ref), "n_current": len(cur),
        "n_invalid_reference": n_inv_ref, "n_invalid_current": n_inv_cur,
    }


def prediction_drift_by_period(df: pd.DataFrame, date_col: str, status_col: str, reference_range,
                               freq: str = "M", categories=None, thresholds: DriftThresholds = None,
                               min_share_change: float = SHARE_CHANGE_WARNING) -> pd.DataFrame:
    """Compare every period (month by default) with a fixed reference date range.

    reference_range = (start, end), both inclusive. Returns one row per period
    with the share of each status, PSI, chi-square p-value and a status.
    """
    for col in (date_col, status_col):
        if col not in df.columns:
            raise DriftError(f"Column '{col}' is missing.")
    data = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce", format="mixed"),
                         "status": df[status_col]})
    n_bad_dates = int(data["date"].isna().sum())
    data = data.dropna(subset=["date"])
    data = data[data["status"].notna() & (data["status"] != STATUS_INVALID)]
    if data.empty:
        raise DriftError("No rows with a valid date and a valid prediction.")

    start, end = (pd.Timestamp(x) for x in reference_range)
    ref = data[(data["date"] >= start) & (data["date"] < end + pd.Timedelta(days=1))]
    if ref.empty:
        raise DriftError("No predictions fall inside the reference period.")
    cats = list(categories) if categories else sorted(data["status"].unique())

    data = data.assign(period=data["date"].dt.to_period(freq))
    rows = []
    for period, grp in data.groupby("period", sort=True):
        res = compare_prediction_distributions(ref["status"], grp["status"], cats, thresholds, min_share_change)
        row = {"period": str(period), "n": int(len(grp))}
        row.update({f"share_{c}": res["shares_current"][c] for c in cats})
        row.update({"psi": res["psi"], "chi2_p_value": res["chi2_p_value"],
                    "max_abs_share_change": res["max_abs_share_change"], "status": res["status"]})
        rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["n_invalid_dates"] = n_bad_dates
    return out


# ----------------------------------------------------------------------
# Concept drift / performance monitoring (verified labels REQUIRED)
# ----------------------------------------------------------------------
def labelled_predictions(predictor: Predictor, headlines, true_labels, dates=None):
    """Run the model and pair its hard decisions (probability >= 0.5) with verified labels.

    true_labels must use the task's own label names (e.g. Fake / Real). Missing or
    unknown labels become NaN: they stay in the table but are not used for scoring.
    Returns (DataFrame[date, headline, probability, status, y_true, y_pred], info).
    The DataFrame keeps the POSITION of each input row as its index (invalid rows are
    removed), so extra columns can be attached with .reindex().
    """
    items = list(headlines)
    labels = pd.Series(list(true_labels), dtype=object)
    if len(items) != len(labels) or (dates is not None and len(list(dates)) != len(items)):
        raise DriftError("headlines, labels and dates must have the same length.")
    pos, neg = predictor.positive_label, predictor.negative_label
    pred = predictor.predict(items)
    y_true = labels.map({pos: 1.0, neg: 0.0})
    n_unlabelled = int(labels.isna().sum())
    n_bad = int((labels.notna() & y_true.isna()).sum())
    out = pd.DataFrame({
        "date": pd.to_datetime(pd.Series(list(dates)) if dates is not None else pd.Series([pd.NaT] * len(items)),
                               errors="coerce", format="mixed"),
        "headline": pred["headline"], "probability": pred["probability"], "status": pred["status"],
        "y_true": y_true.to_numpy(),
        "y_pred": np.where(pred["probability"].notna(), (pred["probability"] >= 0.5).astype(float), np.nan),
    })
    valid = out["probability"].notna()
    info = {"n_input": len(items), "n_invalid_headlines": int((~valid).sum()),
            "n_unlabelled": n_unlabelled, "n_unknown_labels": n_bad}
    return out[valid], info


def performance_over_time(df: pd.DataFrame, date_col: str = "date", true_col: str = "y_true",
                          pred_col: str = "y_pred", freq: str = "M",
                          min_samples: int = config.MIN_DRIFT_SAMPLES) -> pd.DataFrame:
    """Accuracy, precision, recall and F1 (positive class) for every period."""
    for col in (date_col, true_col, pred_col):
        if col not in df.columns:
            raise DriftError(f"Column '{col}' is missing.")
    d = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce", format="mixed"),
                      "t": pd.to_numeric(df[true_col], errors="coerce"),
                      "p": pd.to_numeric(df[pred_col], errors="coerce")}).dropna()
    if d.empty:
        raise DriftError("No labelled rows with a valid date.")
    d["period"] = d["date"].dt.to_period(freq)
    rows = []
    for period, g in d.groupby("period", sort=True):
        t, p = g["t"].to_numpy().astype(int), g["p"].to_numpy().astype(int)
        tp, fp = int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 1)).sum())
        fn, tn = int(((t == 1) & (p == 0)).sum()), int(((t == 0) & (p == 0)).sum())
        denom = 2 * tp + fp + fn
        recall = tp / (tp + fn) if tp + fn else np.nan            # sensitivity (positive class)
        specificity = tn / (tn + fp) if tn + fp else np.nan       # recall of the negative class
        rows.append({
            "period": str(period), "n": int(len(g)), "n_positive": int(t.sum()),
            "prevalence": float(t.mean()),                         # share of the positive class
            "accuracy": (tp + tn) / len(g),
            "precision": tp / (tp + fp) if tp + fp else np.nan,
            "recall": recall,
            "recall_negative": specificity,
            # unlike precision / F1, balanced accuracy does not depend on how common
            # the positive class is
            "balanced_accuracy": (recall + specificity) / 2 if np.isfinite(recall) and np.isfinite(specificity) else np.nan,
            "f1": 2 * tp / denom if denom else np.nan,
            "low_sample": bool(len(g) < min_samples),
        })
    return pd.DataFrame(rows)


def detect_degradation(perf: pd.DataFrame, baseline: float = None, metric: str = "f1",
                       drop_threshold: float = 0.05):
    """Flag periods whose metric is at least `drop_threshold` below the baseline.

    baseline: e.g. the cross-validated F1 from training. If None, the first period
    with enough rows is used. Periods with too few rows are never flagged.
    Returns (table with baseline / drop / degraded columns, info dict).
    """
    if metric not in perf.columns:
        raise DriftError(f"Unknown metric '{metric}'.")
    source = "given"
    if baseline is None:
        usable = perf[~perf["low_sample"] & perf[metric].notna()]
        if usable.empty:
            raise DriftError("No period has enough labelled rows to define a baseline.")
        baseline, source = float(usable[metric].iloc[0]), "first period with enough rows"
    out = perf.copy()
    out["baseline"] = float(baseline)
    out["drop"] = out["baseline"] - out[metric]
    out["degraded"] = (~out["low_sample"]) & out[metric].notna() & (out["drop"] >= drop_threshold)
    return out, {"baseline": float(baseline), "baseline_source": source, "metric": metric,
                 "drop_threshold": drop_threshold}


def adwin_changes(errors, delta: float = 0.002) -> list:
    """Positions where ADWIN signals a change in the error rate (optional, needs 'river').

    errors: sequence of 0/1 (1 = wrong prediction) in time order.
    """
    try:
        from river import drift as river_drift
    except Exception as exc:
        raise DriftError("ADWIN needs the optional package 'river'. "
                         "Install it with: pip install -r requirements-optional.txt") from exc
    detector, changes = river_drift.ADWIN(delta=delta), []
    for i, e in enumerate(errors):
        detector.update(float(e))
        if detector.drift_detected:
            changes.append(i)
    return changes


def assess_concept_drift(df, date_col: str = "date", true_col: str = "y_true", pred_col: str = "y_pred",
                         freq: str = "M", baseline_f1: float = None, metric: str = "f1",
                         drop_threshold: float = 0.05, thresholds: DriftThresholds = None,
                         use_adwin: bool = False, adwin_delta: float = 0.002,
                         baseline_balanced_accuracy: float = None,
                         baseline_prevalence: float = None) -> dict:
    """Is the model doing worse over time? Only possible with VERIFIED labels.

    Without labels the answer is 'Not assessable' (never 'no drift' and never 'drift'):
    unlabelled data can show that inputs or predictions changed, but not that the
    relationship between headline and label did.
    """
    t = thresholds or DriftThresholds()
    note = ("Labels show THAT performance changed, not WHY. A drop can come from data drift "
            "or from a real concept change; investigate before retraining.")
    base = {"note": note, "table": None, "degraded_periods": [], "adwin": None,
            "by_metric": {}, "table_balanced_accuracy": None, "prevalence_warning": None}

    no_labels_msg = ("No verified labels were provided. Concept drift cannot be assessed from "
                     "unlabelled data.")
    if df is None or any(c not in df.columns for c in (date_col, true_col, pred_col)):
        return {**base, "assessable": False, "status": STATUS_NOT_ASSESSABLE, "n_labelled": 0,
                "reason": no_labels_msg}
    labelled = df[pd.to_numeric(df[true_col], errors="coerce").notna()]
    if len(labelled) == 0:
        return {**base, "assessable": False, "status": STATUS_NOT_ASSESSABLE, "n_labelled": 0,
                "reason": no_labels_msg}
    if len(labelled) < t.min_samples:
        return {**base, "assessable": False, "status": STATUS_NOT_ASSESSABLE, "n_labelled": int(len(labelled)),
                "reason": f"Only {len(labelled)} labelled rows (need at least {t.min_samples}). "
                          "Concept drift cannot be assessed."}

    perf = performance_over_time(labelled, date_col, true_col, pred_col, freq, t.min_samples)
    result = {**base, "assessable": True, "n_labelled": int(len(labelled)), "reason": ""}
    if perf["low_sample"].all():
        return {**result, "status": STATUS_LOW, "table": perf,
                "reason": f"Every period has fewer than {t.min_samples} labelled rows."}

    table, info = detect_degradation(perf, baseline_f1, metric, drop_threshold)
    result.update(table=table, baseline=info,
                  degraded_periods=table.loc[table["degraded"], "period"].tolist())
    result["status"] = STATUS_DEGRADED if result["degraded_periods"] else STATUS_STABLE
    result["by_metric"] = {metric: {"status": result["status"],
                                    "degraded_periods": list(result["degraded_periods"])}}

    # Second opinion that does not depend on how common the positive class is
    if baseline_balanced_accuracy is not None and metric != "balanced_accuracy":
        table_ba, _ = detect_degradation(perf, baseline_balanced_accuracy, "balanced_accuracy",
                                         drop_threshold)
        degraded_ba = table_ba.loc[table_ba["degraded"], "period"].tolist()
        result["table_balanced_accuracy"] = table_ba
        result["by_metric"]["balanced_accuracy"] = {
            "status": STATUS_DEGRADED if degraded_ba else STATUS_STABLE, "degraded_periods": degraded_ba}

    # Warn when the class mix changed a lot: precision and F1 then move without any model change
    if baseline_prevalence is not None:
        current_prevalence = float(perf["n_positive"].sum() / perf["n"].sum())
        if abs(current_prevalence - baseline_prevalence) >= 0.10:
            result["prevalence_warning"] = (
                f"The share of the positive class changed from {baseline_prevalence:.0%} (baseline) "
                f"to {current_prevalence:.0%}. Precision and F1 depend on how common the positive "
                "class is, so they can fall even when the model separates the classes equally well. "
                "Check balanced accuracy and the recall of each class as well.")

    if use_adwin:
        try:
            ordered = labelled.assign(_d=pd.to_datetime(labelled[date_col], errors="coerce", format="mixed")) \
                .dropna(subset=["_d"]).sort_values("_d", kind="mergesort")
            errors = (pd.to_numeric(ordered[true_col]) != pd.to_numeric(ordered[pred_col])).astype(int)
            idx = adwin_changes(errors.to_numpy(), adwin_delta)
            dates = ordered["_d"].to_numpy()
            result["adwin"] = {"available": True, "delta": adwin_delta, "n_changes": len(idx),
                               "change_points": [{"index": int(i), "date": str(pd.Timestamp(dates[i]).date())}
                                                 for i in idx]}
        except DriftError as exc:
            result["adwin"] = {"available": False, "error": str(exc)}
    return result


# ----------------------------------------------------------------------
# Demo on the real ISOT data (no data is invented)
# ----------------------------------------------------------------------
def _parse_range(text: str):
    try:
        a, b = text.split(":")
        return pd.Timestamp(a), pd.Timestamp(b)
    except Exception as exc:
        raise DriftError(f"Date range must look like 2016-01-01:2017-06-30, got '{text}'.") from exc


def _in_range(df: pd.DataFrame, rng) -> pd.DataFrame:
    return df[(df["date"] >= rng[0]) & (df["date"] < rng[1] + pd.Timedelta(days=1))]


def run_isot_demo(data_dir=config.PROCESSED_DIR, out_dir=None, reference=("2016-01-01", "2017-06-30"),
                  current=None, use_evidently: bool = True, cv_folds: int = 3,
                  model: str = "logistic_regression", tfidf_params=None) -> dict:
    """Data, prediction and concept drift between two periods of the real ISOT data.

    A model is trained ONLY on headlines before the chronological cutoff
    (fake_news_chrono_train.csv). By default the current window is everything
    after the cutoff, which that model has never seen, so the performance
    numbers are honest.

    The class mix and topics of ISOT change over time because of how the dataset
    was collected (almost no Real news before 2016, and ~3,000 Real headlines per
    month from Sept 2017). That is a property of the dataset, not a change in
    the real news world.
    """
    data_dir = Path(data_dir)
    out_dir = Path(out_dir or config.REPORTS_DIR / "drift")
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = read_csv_safe(data_dir / "fake_news_clean.csv")
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce", format="mixed")
    clean = clean.dropna(subset=["date"])
    tr = read_csv_safe(data_dir / "fake_news_chrono_train.csv")
    te = read_csv_safe(data_dir / "fake_news_chrono_test.csv")
    te["date"] = pd.to_datetime(te["date"], errors="coerce", format="mixed")
    cutoff = te["date"].min()

    ref_rng = tuple(pd.Timestamp(x) for x in reference)
    cur_rng = tuple(pd.Timestamp(x) for x in current) if current else (cutoff, te["date"].max())
    ref_df, cur_df = _in_range(clean, ref_rng), _in_range(clean, cur_rng)
    if ref_df.empty or cur_df.empty:
        raise DriftError("The reference or current date range contains no rows.")

    # demo model: trained only on the period BEFORE the cutoff
    pos, neg = "Fake", "Real"
    y_train = encode_labels(tr["label"], pos, neg)
    pipe = build_pipeline(model, config.DEFAULT_FEATURE_SET, tfidf_params)
    folds = StratifiedKFold(cv_folds, shuffle=True, random_state=config.RANDOM_SEED)
    cv_raw = cross_validate(pipe, tr[["headline"]], y_train, cv=folds,
                            scoring=["f1", "balanced_accuracy"], error_score="raise")
    baseline_f1 = float(cv_raw["test_f1"].mean())
    baseline_ba = float(cv_raw["test_balanced_accuracy"].mean())
    baseline_prevalence = float(np.mean(y_train))
    pipe = build_pipeline(model, config.DEFAULT_FEATURE_SET, tfidf_params).fit(tr[["headline"]], y_train)
    predictor = Predictor("fake", pipe, {"model_name": model}, pos, neg, config.UNCERTAIN_THRESHOLD)

    train_keys = set(make_dedup_key(tr["headline"]))
    overlap = float(make_dedup_key(cur_df["headline"]).isin(train_keys).mean())

    data_drift = run_data_drift(ref_df["headline"], cur_df["headline"], use_evidently=use_evidently,
                                evidently_html_path=out_dir / "evidently_isot.html" if use_evidently else None)

    both = pd.concat([ref_df.assign(window="reference"), cur_df.assign(window="current")], ignore_index=True)
    preds, _ = labelled_predictions(predictor, both["headline"], both["label"], both["date"])
    preds["window"] = both["window"].reindex(preds.index).to_numpy()
    cats = [pos, neg, STATUS_UNCERTAIN]
    pred_drift = compare_prediction_distributions(
        preds.loc[preds["window"] == "reference", "status"],
        preds.loc[preds["window"] == "current", "status"], cats)
    by_period = prediction_drift_by_period(preds, "date", "status", ref_rng, categories=cats)

    cur_preds = preds[preds["window"] == "current"]
    concept = assess_concept_drift(cur_preds, baseline_f1=baseline_f1, use_adwin=True,
                                   baseline_balanced_accuracy=baseline_ba,
                                   baseline_prevalence=baseline_prevalence)

    result = {
        "reference_range": [str(ref_rng[0].date()), str(ref_rng[1].date())],
        "current_range": [str(cur_rng[0].date()), str(cur_rng[1].date())],
        "cutoff_date": str(cutoff.date()), "n_reference": int(len(ref_df)), "n_current": int(len(cur_df)),
        "current_headlines_seen_in_training": overlap, "baseline_cv_f1": float(baseline_f1),
        "baseline_cv_balanced_accuracy": baseline_ba, "baseline_prevalence": baseline_prevalence,
        "data_drift": data_drift, "prediction_drift": pred_drift,
        "prediction_drift_by_period": by_period, "concept_drift": concept,
    }
    data_drift["numeric"].to_csv(out_dir / "isot_data_drift_numeric.csv", index=False)
    by_period.to_csv(out_dir / "isot_prediction_drift_by_period.csv", index=False)
    if concept.get("table") is not None:
        concept["table"].to_csv(out_dir / "isot_concept_performance.csv", index=False)
    summary = {k: v for k, v in result.items()
               if k not in ("data_drift", "prediction_drift_by_period", "concept_drift", "prediction_drift")}
    summary.update({
        "data_drift_status": data_drift["status"], "data_drift_score": data_drift["drift_score"],
        "text_drift_auc": (data_drift["text"] or {}).get("domain_auc"),
        "prediction_drift": {k: pred_drift[k] for k in ("status", "psi", "shares_reference", "shares_current")},
        "concept_status": concept["status"], "concept_degraded_periods": concept["degraded_periods"],
        "concept_status_by_metric": {k: v["status"] for k, v in concept["by_metric"].items()},
        "concept_prevalence_warning": concept["prevalence_warning"],
    })
    (out_dir / "isot_drift_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    result["output_dir"] = str(out_dir)
    return result


def print_demo(result: dict) -> None:
    dd_, pd_, cd = result["data_drift"], result["prediction_drift"], result["concept_drift"]
    print("\n" + "=" * 90)
    print(f"ISOT DRIFT DEMO   reference {result['reference_range']}  ({result['n_reference']} headlines)")
    print(f"                  current   {result['current_range']}  ({result['n_current']} headlines)")
    print(f"Demo model trained only on headlines BEFORE {result['cutoff_date']}; "
          f"{result['current_headlines_seen_in_training']:.1%} of current headlines were seen in training.")
    print("=" * 90)
    print(f"\n1) DATA DRIFT: {dd_['status']}   (drift score {dd_['drift_score']:.2f} = share of features with high PSI)")
    print(dd_["numeric"][["feature", "ref_mean", "cur_mean", "psi", "ks_statistic", "status"]].round(3).to_string(index=False))
    txt = dd_["text"] or {}
    if "domain_auc" in txt:
        print(f"Text drift: {txt['status']}  domain-classifier AUC {txt['domain_auc']:.3f}  "
              f"OOV {txt['oov_rate_reference']:.1%} -> {txt['oov_rate_current']:.1%}")
        print("  words more typical of CURRENT  :", ", ".join(txt["terms_more_in_current"][:10]))
        print("  words more typical of REFERENCE:", ", ".join(txt["terms_more_in_reference"][:10]))
    ev = dd_["evidently"] or {}
    if ev.get("available"):
        print(f"Evidently ({ev['api']}): {ev['drifted_columns_count']} drifted columns "
              f"(share {ev['drifted_columns_share']:.2f}); report: {ev['html_path']}")
    elif ev:
        print("Evidently not available:", ev.get("error", "")[:150])

    print(f"\n2) PREDICTION DRIFT: {pd_['status']}   PSI {pd_['psi']:.3f}   chi2 p {pd_['chi2_p_value']:.3g}")
    print("   reference shares:", pd_["shares_reference"])
    print("   current   shares:", pd_["shares_current"])
    print(result["prediction_drift_by_period"].round(3).to_string(index=False))

    print(f"\n3) CONCEPT DRIFT / PERFORMANCE: {cd['status']}")
    if not cd["assessable"]:
        print("   ", cd["reason"])
    else:
        print(f"   baseline (cross-validated on the training period): F1 {result['baseline_cv_f1']:.4f}, "
              f"balanced accuracy {result['baseline_cv_balanced_accuracy']:.4f}, "
              f"positive-class share {result['baseline_prevalence']:.1%}")
        print(cd["table"][["period", "n", "prevalence", "accuracy", "precision", "recall", "recall_negative",
                           "balanced_accuracy", "f1", "drop", "degraded"]].round(4).to_string(index=False))
        for name, info in cd["by_metric"].items():
            print(f"   verdict by {name:<18}: {info['status']}  {info['degraded_periods']}")
        if cd["prevalence_warning"]:
            print("   !", cd["prevalence_warning"])
        print("   ADWIN:", cd["adwin"])
    print("\nNOTES")
    print(" - ISOT's class mix and topics change over time because of HOW the dataset was collected,")
    print("   not because of a real change in the news world. Do not read it as real-world drift.")
    print(" -", cd["note"])
    print(" - Data drift alone does not prove the model got worse; only the labelled table above can.")
    print("Files saved in:", result["output_dir"])


def main(argv=None):
    p = argparse.ArgumentParser(description="Drift demo on the real ISOT data.")
    p.add_argument("--reference", default="2016-01-01:2017-06-30", help="START:END")
    p.add_argument("--current", default=None, help="START:END (default: everything after the cutoff)")
    p.add_argument("--no-evidently", action="store_true")
    p.add_argument("--cv-folds", type=int, default=3)
    a = p.parse_args(argv)
    res = run_isot_demo(reference=tuple(str(_parse_range(a.reference)[i].date()) for i in (0, 1)),
                        current=tuple(str(_parse_range(a.current)[i].date()) for i in (0, 1)) if a.current else None,
                        use_evidently=not a.no_evidently, cv_folds=a.cv_folds)
    print_demo(res)


if __name__ == "__main__":
    main()