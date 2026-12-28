import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src import database as db
from src.database import DatabaseError


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "app.db"
    db.init_db(p)
    return p


def _tables(path):
    conn = sqlite3.connect(path)
    try:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _columns(path, table):
    conn = sqlite3.connect(path)
    try:
        return [r[1] for r in conn.execute(f"PRAGMA table_info({table})")]
    finally:
        conn.close()


def _fill(path):
    rows = [("Parliament passes tax bill", "Real", 0.02, "Non-Clickbait", 0.03, "2017-01-10 09:00:00"),
            ("You won't believe this trick", "Fake", 0.91, "Clickbait", 0.97, "2017-01-20 10:00:00"),
            ("Council approves budget", "Real", 0.04, "Non-Clickbait", 0.05, "2017-02-05 11:00:00"),
            ("SHOCKING secret exposed", "Uncertain", 0.55, "Clickbait", 0.88, "2017-02-28 23:59:59"),
            ("50% off sale_today", "Real", 0.30, "Uncertain", 0.52, "2017-03-01 00:00:00")]
    for h, f, fp, c, cp, d in rows:
        db.save_prediction(h, f, fp, c, cp, prediction_date=d, db_path=path)


# ---------------- schema ----------------
def test_init_creates_the_four_tables_with_the_specified_columns(path):
    assert {"predictions", "datasets", "drift_reports", "model_registry"} <= _tables(path)
    assert _columns(path, "predictions")[:7] == ["id", "headline", "fake_prediction", "fake_probability",
                                                 "clickbait_prediction", "clickbait_probability", "prediction_date"]
    assert _columns(path, "datasets") == ["id", "dataset_name", "upload_date", "total_records", "dataset_version"]
    assert _columns(path, "drift_reports")[:6] == ["id", "reference_dataset", "current_dataset", "drift_status",
                                                   "drift_score", "report_date"]
    assert _columns(path, "model_registry") == ["id", "model_name", "model_type", "accuracy", "f1_score",
                                                "training_date", "model_version"]


def test_init_is_idempotent_and_keeps_data(path):
    _fill(path)
    db.init_db(path)
    db.init_db(path)
    assert db.count_history(db_path=path) == 5


def test_database_is_created_in_a_missing_folder(tmp_path):
    p = tmp_path / "a" / "b" / "c.db"
    db.save_prediction("hello world", "Real", 0.1, db_path=p)
    assert p.is_file() and db.count_history(db_path=p) == 1


# ---------------- saving ----------------
def test_save_and_read_back(path):
    rid = db.save_prediction("  Markets   rally  today ", "Real", 0.12, "Non-Clickbait", 0.2, db_path=path)
    row = db.get_history(db_path=path).iloc[0]
    assert rid == row["id"] and row["headline"] == "Markets rally today"       # spaces tidied
    assert row["fake_probability"] == pytest.approx(0.12) and row["source"] == "single"
    assert len(row["prediction_date"]) == 19                                  # YYYY-MM-DD HH:MM:SS


def test_only_one_model_result_is_fine_and_probability_can_be_missing(path):
    db.save_prediction("only fake model", fake_prediction="Fake", fake_probability=0.9, db_path=path)
    db.save_prediction("nan probability", "Real", float("nan"), db_path=path)
    df = db.get_history(db_path=path)
    assert df["clickbait_prediction"].isna().all() and df["fake_probability"].isna().sum() == 1


@pytest.mark.parametrize("bad", [None, "", "   ", 12345, ["a"]])
def test_invalid_headlines_are_refused(bad, path):
    with pytest.raises(ValueError):
        db.save_prediction(bad, "Real", 0.1, db_path=path)
    assert db.count_history(db_path=path) == 0


@pytest.mark.parametrize("p", [-0.1, 1.5, 7])
def test_probability_outside_0_1_is_refused(p, path):
    with pytest.raises(ValueError):
        db.save_prediction("hello there", "Real", p, db_path=path)
    with pytest.raises(ValueError):
        db.save_prediction("hello there", "Real", 0.5, "Clickbait", p, db_path=path)


def test_bad_date_and_source_are_refused(path):
    with pytest.raises(ValueError):
        db.save_prediction("hello there", prediction_date="not a date", db_path=path)
    with pytest.raises(ValueError):
        db.save_prediction("hello there", source="web", db_path=path)


def test_special_characters_sql_injection_and_unicode_are_stored_literally(path):
    nasty = ["'); DROP TABLE predictions;--", 'He said "no" & left', "100% sure_ [x] \\ back",
             "भारत ने मैच जीता", "这是一个新闻标题", "emoji \U0001F600 test", "x" * 5000]
    for h in nasty:
        db.save_prediction(h, "Real", 0.1, db_path=path)
    df = db.get_history(db_path=path)
    assert len(df) == len(nasty) and "predictions" in _tables(path)
    saved = set(df["headline"])
    assert "'); DROP TABLE predictions;--" in saved and "भारत ने मैच जीता" in saved
    assert max(len(h) for h in saved) <= 1000                                    # very long text is capped


def test_batch_save_and_atomic_failure(path):
    good = pd.DataFrame({"headline": ["a b c", "d e f", "g h i"], "fake_prediction": ["Fake", "Real", None],
                         "fake_probability": [0.9, 0.1, np.nan], "prediction_date": ["2017-05-01"] * 3})
    assert db.save_predictions_batch(good, db_path=path) == 3
    assert (db.get_history(db_path=path)["source"] == "batch").all()

    bad = pd.DataFrame({"headline": ["fine one", "also fine", ""], "fake_probability": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError):
        db.save_predictions_batch(bad, db_path=path)
    assert db.count_history(db_path=path) == 3                                    # nothing from the bad batch
    with pytest.raises(ValueError):
        db.save_predictions_batch(pd.DataFrame({"title": ["x"]}), db_path=path)
    assert db.save_predictions_batch(pd.DataFrame({"headline": []}), db_path=path) == 0


def test_transaction_rolls_back_everything_on_error(path):
    with pytest.raises(RuntimeError):
        with db.transaction(path) as conn:
            conn.execute("INSERT INTO predictions (headline, prediction_date) VALUES ('x', '2017-01-01 00:00:00')")
            raise RuntimeError("boom")
    assert db.count_history(db_path=path) == 0
    with pytest.raises(DatabaseError):
        with db.transaction(path) as conn:
            conn.execute("INSERT INTO predictions (headline, prediction_date) VALUES ('x', '2017-01-01 00:00:00')")
            conn.execute("INSERT INTO predictions (headline, prediction_date, fake_probability) "
                         "VALUES ('y', '2017-01-01 00:00:00', 5)")                  # violates CHECK
    assert db.count_history(db_path=path) == 0


# ---------------- search / filter ----------------
def test_search_is_case_insensitive_and_literal(path):
    _fill(path)
    assert db.count_history(search="parliament", db_path=path) == 1
    assert db.count_history(search="  SHOCKING ", db_path=path) == 1
    assert db.count_history(search="50%", db_path=path) == 1                       # % is not a wildcard
    assert db.count_history(search="sale_today", db_path=path) == 1
    assert db.count_history(search="_", db_path=path) == 1                         # only the literal underscore
    assert db.count_history(search="%", db_path=path) == 1
    assert db.count_history(search="'; DROP TABLE x;--", db_path=path) == 0
    assert db.count_history(search="", db_path=path) == db.count_history(search=None, db_path=path) == 5


def test_filters_by_prediction_type_and_combinations(path):
    _fill(path)
    assert set(db.get_history(fake_status="Real", db_path=path)["headline"]) == {
        "Parliament passes tax bill", "Council approves budget", "50% off sale_today"}
    assert db.count_history(fake_status=["Fake", "Uncertain"], db_path=path) == 2
    assert db.count_history(clickbait_status="Clickbait", db_path=path) == 2
    assert db.count_history(fake_status="Real", clickbait_status="Non-Clickbait", db_path=path) == 2
    assert db.count_history(fake_status="Real", search="budget", db_path=path) == 1
    assert db.count_history(fake_status="Nope", db_path=path) == 0
    assert db.count_history(fake_status=[], db_path=path) == 5                     # empty filter = no filter


def test_date_filters_include_the_whole_end_day(path):
    _fill(path)
    assert db.count_history(date_from="2017-02-01", date_to="2017-02-28", db_path=path) == 2   # 23:59:59 included
    assert db.count_history(date_from=date(2017, 3, 1), db_path=path) == 1
    assert db.count_history(date_to="2017-01-10", db_path=path) == 1
    assert db.count_history(date_from="2017-04-01", db_path=path) == 0
    with pytest.raises(ValueError):
        db.count_history(date_from="yesterday-ish", db_path=path)


def test_order_limit_offset_and_validation(path):
    _fill(path)
    df = db.get_history(db_path=path)
    assert df["prediction_date"].is_monotonic_decreasing                           # newest first
    page = db.get_history(limit=2, offset=1, db_path=path)
    assert page["id"].tolist() == df["id"].tolist()[1:3]
    for bad in ({"limit": -1}, {"limit": "5"}, {"offset": -3}):
        with pytest.raises(ValueError):
            db.get_history(db_path=path, **bad)


# ---------------- delete ----------------
def test_delete_needs_explicit_confirmation(path):
    _fill(path)
    for not_confirmed in (False, None, "yes", 1):
        with pytest.raises(DatabaseError, match="confirmation"):
            db.delete_history(confirm=not_confirmed, db_path=path)
    with pytest.raises(DatabaseError):
        db.delete_history(db_path=path)
    assert db.count_history(db_path=path) == 5


def test_delete_all_or_selected_rows(path):
    _fill(path)
    ids = db.get_history(db_path=path)["id"].tolist()
    assert db.delete_history(confirm=True, ids=ids[:2], db_path=path) == 2
    assert db.count_history(db_path=path) == 3
    assert db.delete_history(confirm=True, ids=[999999], db_path=path) == 0
    assert db.delete_history(confirm=True, db_path=path) == 3
    assert db.count_history(db_path=path) == 0
    assert db.delete_history(confirm=True, db_path=path) == 0                      # empty table is fine
    with pytest.raises(ValueError):
        db.delete_history(confirm=True, ids=["abc"], db_path=path)


# ---------------- summary / trend ----------------
def test_summary_and_trend_come_from_saved_rows(path):
    assert db.prediction_summary(path) == {"total": 0, "fake": {}, "clickbait": {},
                                           "first_date": None, "last_date": None}
    _fill(path)
    s = db.prediction_summary(path)
    assert s["total"] == 5 and s["fake"] == {"Real": 3, "Fake": 1, "Uncertain": 1}
    assert s["clickbait"] == {"Non-Clickbait": 2, "Clickbait": 2, "Uncertain": 1}
    assert s["first_date"].startswith("2017-01-10") and s["last_date"].startswith("2017-03-01")
    t = db.prediction_trend("month", path)
    assert set(t.columns) == {"period", "model", "status", "n"} and set(t["period"]) == {"2017-01", "2017-02", "2017-03"}
    assert t[(t.model == "fake") & (t.period == "2017-02")]["n"].sum() == 2
    assert db.prediction_trend("day", path)["period"].str.len().eq(10).all()
    with pytest.raises(ValueError):
        db.prediction_trend("year", path)


# ---------------- datasets / drift / registry ----------------
def test_datasets_and_drift_reports(path):
    db.register_dataset("isot_reference", 21796, "2e5d768fcb", db_path=path)
    db.register_dataset(" new upload ", 0, db_path=path)
    ds = db.list_datasets(path)
    assert ds["dataset_name"].tolist() == ["new upload", "isot_reference"] or set(ds["dataset_name"]) == {
        "new upload", "isot_reference"}
    with pytest.raises(ValueError):
        db.register_dataset("", 5, db_path=path)
    with pytest.raises(ValueError):
        db.register_dataset("x", -1, db_path=path)

    rid = db.save_drift_report("ref", "cur", "Drift detected", 0.5, {"n": 3, "when": date(2017, 1, 1)}, db_path=path)
    db.save_drift_report("ref", "cur2", "No drift", None, db_path=path)
    rep = db.list_drift_reports(db_path=path)
    assert len(rep) == 2 and rep.loc[rep.id == rid, "drift_score"].iloc[0] == 0.5
    assert json.loads(rep.loc[rep.id == rid, "details"].iloc[0])["n"] == 3
    assert len(db.list_drift_reports(limit=1, db_path=path)) == 1
    with pytest.raises(ValueError):
        db.save_drift_report("", "cur", "x", db_path=path)


def test_model_registry_is_unique_per_version_and_syncs_from_metadata(path, tmp_path):
    assert db.register_model("Fake News Risk", "SVM", 0.96, 0.96, "2026-12-21", "fake-1", path) is True
    assert db.register_model("Fake News Risk", "SVM", 0.96, 0.96, "2026-12-21", "fake-1", path) is False
    with pytest.raises(ValueError):
        db.register_model("x", "y", 1.5, 0.9, "d", "v", path)

    mdir = tmp_path / "m"
    mdir.mkdir()
    (mdir / "metadata.json").write_text(json.dumps({
        "model_type": "Naive Bayes", "model_version": "clickbait-9", "training_date": "2026-12-22",
        "test_metrics": {"accuracy": 0.894, "f1_macro": 0.886}}))
    tasks = {"clickbait": {"title": "Clickbait", "model_dir": mdir},
             "fake": {"title": "Fake News Risk", "model_dir": tmp_path / "missing"}}
    assert db.sync_model_registry(path, tasks) == 1
    assert db.sync_model_registry(path, tasks) == 0                                # idempotent
    (mdir / "metadata.json").write_text("{not json")
    assert db.sync_model_registry(path, tasks) == 0                                # bad file skipped, no crash
    assert set(db.list_models(path)["model_version"]) == {"fake-1", "clickbait-9"}


# ---------------- failures ----------------
def test_a_folder_instead_of_a_file_is_a_clear_error(tmp_path):
    with pytest.raises(DatabaseError, match="Cannot use the database"):
        db.save_prediction("hello there", db_path=tmp_path)


def test_a_corrupt_database_file_is_a_clear_error_not_a_crash(tmp_path):
    bad = tmp_path / "broken.db"
    bad.write_bytes(b"this is definitely not a sqlite database" * 50)
    with pytest.raises(DatabaseError):
        db.init_db(bad)
    with pytest.raises(DatabaseError):
        db.get_history(db_path=bad)
    ok, message = db.check_database(bad)
    assert ok is False and "database" in message.lower()


def test_check_database_ok(path):
    _fill(path)
    ok, message = db.check_database(path)
    assert ok and "5 saved predictions" in message


def test_database_deleted_while_running_is_recreated(tmp_path):
    p = tmp_path / "x.db"
    db.save_prediction("first one", db_path=p)
    for f in tmp_path.glob("x.db*"):
        f.unlink()
    db.save_prediction("second one", db_path=p)
    assert db.count_history(db_path=p) == 1


def test_many_threads_can_write_at_the_same_time(tmp_path):
    p = tmp_path / "threads.db"
    db.init_db(p)

    def work(worker):
        for i in range(20):
            db.save_prediction(f"worker {worker} headline {i}", "Real", 0.1, db_path=p)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(work, range(4)))
    assert db.count_history(db_path=p) == 80