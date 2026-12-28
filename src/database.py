"""
src/database.py
SQLite storage: prediction history, datasets, drift reports, model registry.

Rules used everywhere in this file
  * SQL values are ALWAYS passed as parameters (never pasted into the SQL text),
    so a headline like  '); DROP TABLE predictions;--  is just stored text.
  * Every write runs inside a transaction: all of it succeeds or none of it.
  * Every problem with the database is raised as DatabaseError, so the app can
    show a friendly message instead of crashing.
  * Each call opens its own short connection (safe with Streamlit's threads).
"""
import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from src.logger import get_logger

logger = get_logger(__name__)

SCHEMA_VERSION = 1
SOURCES = ("single", "batch")


class DatabaseError(Exception):
    """Any database problem (cannot open, corrupt file, locked, failed write ...)."""


_STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        headline TEXT NOT NULL,
        fake_prediction TEXT,
        fake_probability REAL CHECK (fake_probability IS NULL OR fake_probability BETWEEN 0 AND 1),
        clickbait_prediction TEXT,
        clickbait_probability REAL CHECK (clickbait_probability IS NULL OR clickbait_probability BETWEEN 0 AND 1),
        prediction_date TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'single'
    )""",
    """CREATE TABLE IF NOT EXISTS datasets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        dataset_name TEXT NOT NULL,
        upload_date TEXT NOT NULL,
        total_records INTEGER NOT NULL CHECK (total_records >= 0),
        dataset_version TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS drift_reports (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        reference_dataset TEXT NOT NULL,
        current_dataset TEXT NOT NULL,
        drift_status TEXT NOT NULL,
        drift_score REAL,
        report_date TEXT NOT NULL,
        details TEXT
    )""",
    # f1_score stores the MACRO F1 (the metric used to choose the model)
    """CREATE TABLE IF NOT EXISTS model_registry (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        model_type TEXT,
        accuracy REAL,
        f1_score REAL,
        training_date TEXT,
        model_version TEXT NOT NULL UNIQUE
    )""",
    "CREATE INDEX IF NOT EXISTS idx_predictions_date ON predictions (prediction_date)",
    "CREATE INDEX IF NOT EXISTS idx_predictions_fake ON predictions (fake_prediction)",
]
_INITIALIZED = set()


# ----------------------------------------------------------------------
# Connections and transactions
# ----------------------------------------------------------------------
def _connect(db_path) -> sqlite3.Connection:
    path = Path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")          # readers do not block the writer
        return conn
    except (sqlite3.Error, OSError) as exc:
        try:
            conn.close()
        except Exception:
            pass
        raise DatabaseError(f"Cannot use the database file '{path}': {exc}") from exc


@contextmanager
def transaction(db_path=config.DB_PATH):
    """Open a connection; commit if the block succeeds, roll back if it fails."""
    conn = _connect(db_path)
    try:
        conn.execute("BEGIN IMMEDIATE")                    # take the write lock up front
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path=config.DB_PATH) -> None:
    """Create the tables if they do not exist. Safe to call many times."""
    with transaction(db_path) as conn:
        for stmt in _STATEMENTS:
            conn.execute(stmt)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    _INITIALIZED.add(str(Path(db_path).resolve()))


def _ready(db_path) -> None:
    key = str(Path(db_path).resolve())
    if key not in _INITIALIZED or not Path(db_path).exists():
        init_db(db_path)


def _read(db_path, sql: str, params=()) -> pd.DataFrame:
    _ready(db_path)
    conn = _connect(db_path)
    try:
        return pd.read_sql_query(sql, conn, params=list(params))
    except (sqlite3.Error, pd.errors.DatabaseError) as exc:
        raise DatabaseError(f"Database read failed: {exc}") from exc
    finally:
        conn.close()


def check_database(db_path=config.DB_PATH):
    """(ok, message) for a health display. Never raises."""
    try:
        init_db(db_path)
        n = int(_read(db_path, "SELECT COUNT(*) AS n FROM predictions")["n"].iloc[0])
        return True, f"Database OK ({n} saved predictions)."
    except DatabaseError as exc:
        return False, str(exc)


# ----------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _stamp(value) -> str:
    """Any date/datetime/text -> 'YYYY-MM-DD HH:MM:SS' (ValueError if it is not a date)."""
    if value is None:
        return _now()
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Not a valid date: {value!r}")
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def _day_start(value) -> str:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"Not a valid date: {value!r}")
    return ts.normalize().strftime("%Y-%m-%d %H:%M:%S")


def _clean_headline(headline) -> str:
    if not isinstance(headline, str) or not headline.strip():
        raise ValueError("The headline must be a non-empty text.")
    return " ".join(headline.split())[: config.MAX_HEADLINE_CHARS]


def _probability(value, name: str):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value}.")
    return value


def _text_or_none(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


# ----------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------
def save_prediction(headline, fake_prediction=None, fake_probability=None,
                    clickbait_prediction=None, clickbait_probability=None,
                    prediction_date=None, source="single", db_path=config.DB_PATH) -> int:
    """Save one analysed headline. Returns the new row id."""
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    row = (_clean_headline(headline), _text_or_none(fake_prediction),
           _probability(fake_probability, "fake_probability"),
           _text_or_none(clickbait_prediction),
           _probability(clickbait_probability, "clickbait_probability"),
           _stamp(prediction_date), source)
    _ready(db_path)
    with transaction(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO predictions (headline, fake_prediction, fake_probability, "
            "clickbait_prediction, clickbait_probability, prediction_date, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", row)
        return int(cur.lastrowid)


def save_predictions_batch(df: pd.DataFrame, source="batch", db_path=config.DB_PATH) -> int:
    """Save many rows in ONE transaction (all or nothing). Returns how many were saved.

    df columns: headline (required); fake_prediction, fake_probability,
    clickbait_prediction, clickbait_probability, prediction_date (optional).
    """
    if "headline" not in df.columns:
        raise ValueError("The table needs a 'headline' column.")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    rows = []
    for rec in df.to_dict("records"):
        rows.append((_clean_headline(rec.get("headline")),
                     _text_or_none(rec.get("fake_prediction")),
                     _probability(rec.get("fake_probability"), "fake_probability"),
                     _text_or_none(rec.get("clickbait_prediction")),
                     _probability(rec.get("clickbait_probability"), "clickbait_probability"),
                     _stamp(rec.get("prediction_date")), source))
    if not rows:
        return 0
    _ready(db_path)
    with transaction(db_path) as conn:
        conn.executemany(
            "INSERT INTO predictions (headline, fake_prediction, fake_probability, "
            "clickbait_prediction, clickbait_probability, prediction_date, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def _like_pattern(text: str) -> str:
    """Escape % _ and \\ so that user text is searched literally."""
    esc = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


def _as_list(value):
    if value is None:
        return None
    return [value] if isinstance(value, str) else list(value)


def _history_where(search, fake_status, clickbait_status, date_from, date_to):
    where, params = [], []
    if search and str(search).strip():
        where.append("headline LIKE ? ESCAPE '\\'")
        params.append(_like_pattern(str(search).strip()))
    for column, values in (("fake_prediction", _as_list(fake_status)),
                           ("clickbait_prediction", _as_list(clickbait_status))):
        if values:
            where.append(f"{column} IN ({','.join('?' * len(values))})")
            params.extend(str(v) for v in values)
    if date_from is not None:
        where.append("prediction_date >= ?")
        params.append(_day_start(date_from))
    if date_to is not None:                                   # the whole end day is included
        where.append("prediction_date < ?")
        params.append(_day_start(pd.Timestamp(date_to) + timedelta(days=1)))
    return (" WHERE " + " AND ".join(where)) if where else "", params




def get_history(
    search=None,
    fake_status=None,
    clickbait_status=None,
    date_from=None,
    date_to=None,
    limit=None,
    offset=0,
    task=None,
    db_path=config.DB_PATH,
):
    """Return prediction history in wide format (one row per saved prediction)."""

    # Validate pagination
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer or None")

    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")

    if task not in (None, "fake", "clickbait"):
        raise ValueError("task must be 'fake', 'clickbait', or None")

    where, params = _history_where(
        search, fake_status, clickbait_status, date_from, date_to
    )

    # Optional task filter: only include rows containing that task's result.
    if task == "fake":
        where += " AND fake_prediction IS NOT NULL"
    elif task == "clickbait":
        where += " AND clickbait_prediction IS NOT NULL"

    columns = [
        "id",
        "headline",
        "fake_prediction",
        "fake_probability",
        "clickbait_prediction",
        "clickbait_probability",
        "prediction_date",
        "source",
    ]

    sql = (
        "SELECT id, headline, fake_prediction, fake_probability, "
        "clickbait_prediction, clickbait_probability, prediction_date, source "
        "FROM predictions"
        + where
        + " ORDER BY prediction_date DESC, id DESC"
    )

    pagination_params = list(params)

    if limit is not None:
        sql += " LIMIT ?"
        pagination_params.append(limit)

        if offset:
            sql += " OFFSET ?"
            pagination_params.append(offset)
    elif offset:
        sql += " LIMIT -1 OFFSET ?"
        pagination_params.append(offset)

    history = _read(db_path, sql, pagination_params)

    # Ensure consistent columns even when the database is empty.
    return history.reindex(columns=columns).reset_index(drop=True)




def count_history(search=None, fake_status=None, clickbait_status=None, date_from=None,
                  date_to=None, db_path=config.DB_PATH) -> int:
    where, params = _history_where(search, fake_status, clickbait_status, date_from, date_to)
    return int(_read(db_path, "SELECT COUNT(*) AS n FROM predictions" + where, params)["n"].iloc[0])


def delete_history(confirm: bool = False, ids=None, db_path=config.DB_PATH) -> int:
    """Delete saved predictions (all, or only the given ids). Returns rows deleted.

    Nothing is deleted unless confirm is exactly True.
    """
    if confirm is not True:
        raise DatabaseError("Deleting history needs explicit confirmation (confirm=True).")
    _ready(db_path)
    with transaction(db_path) as conn:
        if ids is None:
            return conn.execute("DELETE FROM predictions").rowcount
        id_list = [int(i) for i in ids]
        total = 0
        for i in range(0, len(id_list), 500):
            chunk = id_list[i:i + 500]
            total += conn.execute(
                f"DELETE FROM predictions WHERE id IN ({','.join('?' * len(chunk))})", chunk).rowcount
        return total


def prediction_summary(db_path=config.DB_PATH) -> dict:
    """Counts for the dashboard cards (computed from saved data, nothing is made up)."""
    total = int(_read(db_path, "SELECT COUNT(*) AS n FROM predictions")["n"].iloc[0])

    def counts(col):
        df = _read(db_path, f"SELECT {col} AS status, COUNT(*) AS n FROM predictions "
                            f"WHERE {col} IS NOT NULL GROUP BY {col}")
        return {r.status: int(r.n) for r in df.itertuples()}

    span = _read(db_path, "SELECT MIN(prediction_date) AS first, MAX(prediction_date) AS last FROM predictions")
    return {"total": total, "fake": counts("fake_prediction"), "clickbait": counts("clickbait_prediction"),
            "first_date": span["first"].iloc[0], "last_date": span["last"].iloc[0]}


def prediction_trend(period: str = "month", db_path=config.DB_PATH) -> pd.DataFrame:
    """Long table: period, model ('fake' / 'clickbait'), status, n. period: 'month' or 'day'."""
    if period not in ("month", "day"):
        raise ValueError("period must be 'month' or 'day'.")
    width = 7 if period == "month" else 10
    parts = []
    for model, col in (("fake", "fake_prediction"), ("clickbait", "clickbait_prediction")):
        df = _read(db_path, f"SELECT substr(prediction_date, 1, {width}) AS period, {col} AS status, "
                            f"COUNT(*) AS n FROM predictions WHERE {col} IS NOT NULL "
                            f"GROUP BY period, status ORDER BY period")
        df.insert(1, "model", model)
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------
# Datasets, drift reports, model registry
# ----------------------------------------------------------------------
def register_dataset(dataset_name, total_records, dataset_version=None, upload_date=None,
                     db_path=config.DB_PATH) -> int:
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("dataset_name must be a non-empty text.")
    if int(total_records) < 0:
        raise ValueError("total_records cannot be negative.")
    _ready(db_path)
    with transaction(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO datasets (dataset_name, upload_date, total_records, dataset_version) "
            "VALUES (?, ?, ?, ?)",
            (dataset_name.strip(), _stamp(upload_date), int(total_records), _text_or_none(dataset_version)))
        return int(cur.lastrowid)


def list_datasets(db_path=config.DB_PATH) -> pd.DataFrame:
    return _read(db_path, "SELECT id, dataset_name, upload_date, total_records, dataset_version "
                          "FROM datasets ORDER BY upload_date DESC, id DESC")


def save_drift_report(reference_dataset, current_dataset, drift_status, drift_score=None,
                      details=None, report_date=None, db_path=config.DB_PATH) -> int:
    """Save a drift result. `details` (a dict) is stored as JSON text."""
    for name, value in (("reference_dataset", reference_dataset), ("current_dataset", current_dataset),
                        ("drift_status", drift_status)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty text.")
    score = None if drift_score is None or (isinstance(drift_score, float) and np.isnan(drift_score)) \
        else float(drift_score)
    blob = None if details is None else json.dumps(details, default=str)
    _ready(db_path)
    with transaction(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO drift_reports (reference_dataset, current_dataset, drift_status, drift_score, "
            "report_date, details) VALUES (?, ?, ?, ?, ?, ?)",
            (reference_dataset.strip(), current_dataset.strip(), drift_status.strip(), score,
             _stamp(report_date), blob))
        return int(cur.lastrowid)


def list_drift_reports(limit=None, db_path=config.DB_PATH) -> pd.DataFrame:
    return _read(db_path, "SELECT id, reference_dataset, current_dataset, drift_status, drift_score, "
                          "report_date, details FROM drift_reports ORDER BY report_date DESC, id DESC LIMIT ?",
                 [-1 if limit is None else int(limit)])


def register_model(model_name, model_type, accuracy, f1_score, training_date, model_version,
                   db_path=config.DB_PATH) -> bool:
    """Add a model to the registry. Returns False if this model_version is already there."""
    if not isinstance(model_version, str) or not model_version.strip():
        raise ValueError("model_version must be a non-empty text.")
    _ready(db_path)
    with transaction(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO model_registry (model_name, model_type, accuracy, f1_score, "
            "training_date, model_version) VALUES (?, ?, ?, ?, ?, ?)",
            (str(model_name), _text_or_none(model_type), _probability(accuracy, "accuracy"),
             _probability(f1_score, "f1_score"), _text_or_none(training_date), model_version.strip()))
        return cur.rowcount == 1


def list_models(db_path=config.DB_PATH) -> pd.DataFrame:
    return _read(db_path, "SELECT id, model_name, model_type, accuracy, f1_score, training_date, "
                          "model_version FROM model_registry ORDER BY training_date DESC, id DESC")


def sync_model_registry(db_path=config.DB_PATH, tasks=None) -> int:
    """Register every saved model found in the model folders (reads metadata.json).

    Metadata comes from real training runs. Returns how many NEW models were added.
    """
    added = 0
    for task, spec in (tasks or config.TASKS).items():
        meta_file = Path(spec["model_dir"]) / "metadata.json"
        if not meta_file.is_file():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            ok = register_model(spec.get("title", task), meta.get("model_type"),
                                meta["test_metrics"]["accuracy"], meta["test_metrics"]["f1_macro"],
                                meta.get("training_date"), meta["model_version"], db_path)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("Skipped unreadable model metadata %s: %s", meta_file, exc)
            continue
        added += int(ok)
    return added

# ----------------------------------------------------------------------
# Compatibility layer for the Streamlit dashboard
# ----------------------------------------------------------------------

def save_predictions(task, results, source="single", db_path=config.DB_PATH):
    """Save predictions produced by one model (fake or clickbait)."""

    if task not in ("fake", "clickbait"):
        raise ValueError("task must be 'fake' or 'clickbait'.")

    if isinstance(results, pd.Series):
        results = results.to_frame().T

    if not isinstance(results, pd.DataFrame):
        results = pd.DataFrame(results)

    if "headline" not in results.columns:
        raise ValueError("Prediction results must contain a headline column.")

    saved = 0

    for row in results.to_dict("records"):
        status = row.get("status")
        probability = row.get("probability")

        kwargs = {
            "headline": row["headline"],
            "source": source,
        }

        if task == "fake":
            kwargs["fake_prediction"] = status
            kwargs["fake_probability"] = probability
        else:
            kwargs["clickbait_prediction"] = status
            kwargs["clickbait_probability"] = probability

        save_prediction(db_path=db_path, **kwargs)
        saved += 1

    return saved


def get_prediction_summary(db_path=config.DB_PATH):
    """Return dashboard-compatible task/status/count DataFrame."""

    sql = """
        SELECT 'fake' AS task,
               fake_prediction AS status,
               COUNT(*) AS count
        FROM predictions
        WHERE fake_prediction IS NOT NULL
        GROUP BY fake_prediction

        UNION ALL

        SELECT 'clickbait' AS task,
               clickbait_prediction AS status,
               COUNT(*) AS count
        FROM predictions
        WHERE clickbait_prediction IS NOT NULL
        GROUP BY clickbait_prediction
    """

    return _read(db_path, sql)


def get_prediction_trend(db_path=config.DB_PATH):
    """Return daily prediction counts for dashboard charts."""

    sql = """
        SELECT DATE(prediction_date) AS date,
               'fake' AS task,
               COUNT(*) AS count
        FROM predictions
        WHERE fake_prediction IS NOT NULL
        GROUP BY DATE(prediction_date)

        UNION ALL

        SELECT DATE(prediction_date) AS date,
               'clickbait' AS task,
               COUNT(*) AS count
        FROM predictions
        WHERE clickbait_prediction IS NOT NULL
        GROUP BY DATE(prediction_date)

        ORDER BY date
    """

    return _read(db_path, sql)


# Keep the original function names available too.
