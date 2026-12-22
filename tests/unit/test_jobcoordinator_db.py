"""Unit tests for job coordinator storage using an in-memory SQLite database."""

import pytest
from sqlalchemy import select

from claimed.jobcoordinator import db


@pytest.fixture
def engine():
    engine = db.get_engine("sqlite:///:memory:")
    try:
        yield engine
    finally:
        engine.dispose()


def _tasks(engine, job):
    with engine.connect() as connection:
        rows = connection.execute(
            select(db.JOBS).where(db.JOBS.c.job == job).order_by(db.JOBS.c.id)
        ).mappings()
        return [dict(row) for row in rows]


def test_empty_queue(engine):
    assert db.insert_tasks(engine, "missing", []) == 0
    assert db.insert_tasks(engine, "missing", ["", None]) == 0
    assert db.claim_next(engine, "missing", "worker") is None
    assert db.count_all(engine, "missing") == 0
    assert db.count_pending(engine, "missing") == 0
    assert db.stats(engine, "missing") == {}


def test_insert_filters_duplicates_and_initializes_rows(engine):
    assert db.insert_tasks(engine, "job", ["b", "", "a", "b", None]) == 2
    assert db.insert_tasks(engine, "job", ["a", "c"]) == 1
    rows = _tasks(engine, "job")
    assert [row["task_name"] for row in rows] == ["b", "a", "c"]
    for row in rows:
        assert row["status"] == db.PENDING
        assert row["attempts"] == 0
        assert row["worker_id"] is None
        assert row["error"] is None
        assert row["created_at"]
        assert row["created_at"] == row["updated_at"]
    assert db.count_all(engine, "job") == db.count_pending(engine, "job") == 3


def test_claim_stamps_worker_and_attempt_and_preserves_fifo(engine):
    db.insert_tasks(engine, "job", ["z-first", "a-second"])
    assert db.claim_next(engine, "job", "worker-1") == "z-first"
    first, second = _tasks(engine, "job")
    assert first["status"] == db.PROCESSING
    assert first["worker_id"] == "worker-1"
    assert first["attempts"] == 1
    assert second["status"] == db.PENDING
    assert second["attempts"] == 0
    assert db.claim_next(engine, "job", "worker-2") == "a-second"
    assert db.claim_next(engine, "job", "worker-3") is None
    assert db.count_all(engine, "job") == 2
    assert db.count_pending(engine, "job") == 0
    assert db.stats(engine, "job") == {db.PROCESSING: 2}
    # Names are in reverse alphabetical order to prove insertion order wins.

def test_mark_records_failure_and_scopes_update_to_job(engine):
    for job in ("first", "other"):
        db.insert_tasks(engine, job, ["shared"])
        db.claim_next(engine, job, "worker")
    db.mark(engine, "first", "shared", db.FAILED, error="worker failed")
    db.mark(engine, "first", "unknown", db.SUCCEEDED)
    (failed,) = _tasks(engine, "first")
    (other,) = _tasks(engine, "other")
    assert failed["status"] == db.FAILED
    assert failed["error"] == "worker failed"
    assert failed["worker_id"] == "worker"
    assert failed["attempts"] == 1
    assert other["status"] == db.PROCESSING
    assert other["error"] is None
    assert db.count_all(engine, "first") == 1
    assert db.stats(engine, "first") == {db.FAILED: 1}
    assert db.stats(engine, "other") == {db.PROCESSING: 1}
    db.mark(engine, "other", "shared", db.SUCCEEDED)
    assert db.stats(engine, "other") == {db.SUCCEEDED: 1}


def test_counts_and_stats_distinguish_all_lifecycle_states(engine):
    db.insert_tasks(engine, "job", ["ok", "bad", "running", "waiting"])
    db.claim_next(engine, "job", "worker")
    db.mark(engine, "job", "ok", db.SUCCEEDED)
    db.claim_next(engine, "job", "worker")
    db.mark(engine, "job", "bad", db.FAILED, error="failed")
    db.claim_next(engine, "job", "worker")

    # Re-propagation must not reset work already in progress or completed.
    assert db.insert_tasks(engine, "job", ["ok", "bad", "running"]) == 0
    db.insert_tasks(engine, "other", ["waiting"])
    assert db.count_all(engine, "job") == 4
    assert db.count_pending(engine, "job") == 1
    assert db.stats(engine, "job") == {
        db.PENDING: 1,
        db.PROCESSING: 1,
        db.SUCCEEDED: 1,
        db.FAILED: 1,
    }
    assert db.stats(engine, "other") == {db.PENDING: 1}
