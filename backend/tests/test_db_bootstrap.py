from __future__ import annotations

import gzip
import hashlib
import io
import sqlite3
from pathlib import Path
from urllib.error import URLError

import pytest

from app import db_bootstrap


def make_seed_archive(tmp_path: Path) -> bytes:
    database_path = tmp_path / "source.db"
    with sqlite3.connect(database_path) as db:
        db.execute("CREATE TABLE benchmark_runs (batch_id TEXT, trace_run_id TEXT)")
        db.executemany(
            "INSERT INTO benchmark_runs VALUES (?, ?)",
            [(db_bootstrap.SEED_BATCH_ID, f"trace-{index}") for index in range(90)],
        )

    archive_path = tmp_path / "seed.db.gz"
    with database_path.open("rb") as source, gzip.open(archive_path, "wb") as archive:
        archive.write(source.read())
    return archive_path.read_bytes()


def test_existing_database_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "harness.db"
    destination.write_bytes(b"existing database")

    def unexpected_download(*args: object, **kwargs: object) -> None:
        raise AssertionError("existing databases must not trigger a download")

    monkeypatch.setattr(db_bootstrap, "urlopen", unexpected_download)
    assert db_bootstrap.ensure_seed_database(destination) is False
    assert destination.read_bytes() == b"existing database"


def test_skip_download_leaves_missing_database_alone(tmp_path: Path) -> None:
    destination = tmp_path / "harness.db"

    assert db_bootstrap.ensure_seed_database(destination, skip_download=True) is False
    assert not destination.exists()


def test_offline_download_warns_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "harness.db"

    def unavailable(*args: object, **kwargs: object) -> None:
        raise URLError("offline")

    monkeypatch.setattr(db_bootstrap, "urlopen", unavailable)
    assert db_bootstrap.ensure_seed_database(destination) is False
    assert not destination.exists()
    assert "continuing without it" in caplog.text


def test_download_verifies_and_atomically_installs_seed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = make_seed_archive(tmp_path)
    destination = tmp_path / "data" / "harness.db"
    monkeypatch.setattr(db_bootstrap, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    digest = hashlib.sha256(payload).hexdigest()

    assert db_bootstrap.ensure_seed_database(destination, expected_sha256=digest) is True
    db_bootstrap._validate_seed(destination)
    assert db_bootstrap.ensure_seed_database(destination, expected_sha256="0" * 64) is False


def test_download_replaces_empty_database_created_during_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = make_seed_archive(tmp_path)
    destination = tmp_path / "harness.db"
    digest = hashlib.sha256(payload).hexdigest()

    class RacingSeedResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            with sqlite3.connect(destination) as db:
                db.execute("CREATE TABLE benchmark_runs (batch_id TEXT, trace_run_id TEXT)")
                db.execute("CREATE TABLE runs (run_id TEXT)")
                db.execute("CREATE TABLE events (event_id TEXT)")

    monkeypatch.setattr(
        db_bootstrap,
        "urlopen",
        lambda *args, **kwargs: RacingSeedResponse(payload),
    )

    assert db_bootstrap.ensure_seed_database(destination, expected_sha256=digest) is True
    db_bootstrap._validate_seed(destination)


def test_checksum_mismatch_does_not_create_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = make_seed_archive(tmp_path)
    destination = tmp_path / "harness.db"
    monkeypatch.setattr(db_bootstrap, "urlopen", lambda *args, **kwargs: io.BytesIO(payload))

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        db_bootstrap.ensure_seed_database(destination, expected_sha256="0" * 64)
    assert not destination.exists()
