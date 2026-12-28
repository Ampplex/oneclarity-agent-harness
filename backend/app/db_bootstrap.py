from __future__ import annotations

import gzip
import hashlib
import logging
import os
import shutil
import sqlite3
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

SEED_URL = (
    "https://github.com/Ampplex/oneclarity-agent-harness/releases/download/"
    "v1-frozen-benchmark/harness_seed_tb21_v1.db.gz"
)
SEED_SHA256 = "46f384b81814b60f4b166dcb0b7d71d185611473c069804849647b74fbfe10db"
SEED_BATCH_ID = "tb21_qwen3_coder_480b"
SEED_ROW_COUNT = 90
logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_seed(path: Path) -> None:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    try:
        with sqlite3.connect(uri, uri=True) as db:
            integrity = db.execute("PRAGMA quick_check").fetchone()
            counts = db.execute(
                """
                SELECT COUNT(*), COUNT(DISTINCT trace_run_id)
                FROM benchmark_runs
                WHERE batch_id = ? AND trace_run_id IS NOT NULL
                """,
                (SEED_BATCH_ID,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError("Downloaded benchmark seed is not a readable SQLite database") from exc

    if integrity != ("ok",):
        raise RuntimeError(f"Downloaded benchmark seed failed SQLite integrity check: {integrity}")
    if counts != (SEED_ROW_COUNT, SEED_ROW_COUNT):
        raise RuntimeError(f"Downloaded benchmark seed has unexpected benchmark/trace counts: {counts}")


def ensure_seed_database(
    db_path: str | Path,
    *,
    skip_download: bool = False,
    url: str = SEED_URL,
    expected_sha256: str = SEED_SHA256,
) -> bool:
    """Install the public benchmark seed only when the target database is absent."""
    destination = Path(db_path)
    if destination.exists():
        logger.info("Using existing database at %s; benchmark seed will not overwrite it", destination)
        return False
    if skip_download:
        logger.info("Seed download skipped by SKIP_SEED_DOWNLOAD")
        return False
    if not url.startswith("https://"):
        raise ValueError("Benchmark seed URL must use HTTPS")
    if len(expected_sha256) != 64 or any(c not in "0123456789abcdef" for c in expected_sha256.lower()):
        raise ValueError("Benchmark seed SHA-256 must be 64 hexadecimal characters")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".harness-seed-") as temp_dir:
        temp_path = Path(temp_dir)
        archive_path = temp_path / "seed.db.gz"
        database_path = temp_path / "harness.db"

        try:
            with urlopen(url, timeout=30) as response, archive_path.open("wb") as archive:
                shutil.copyfileobj(response, archive, length=1024 * 1024)
        except (URLError, HTTPException, TimeoutError, ConnectionError) as exc:
            logger.warning("Could not fetch benchmark seed; continuing without it: %s", exc)
            return False

        actual_sha256 = _sha256_file(archive_path)
        if actual_sha256 != expected_sha256.lower():
            raise RuntimeError(
                f"Benchmark seed SHA-256 mismatch: expected {expected_sha256.lower()}, "
                f"received {actual_sha256}"
            )

        try:
            with gzip.open(archive_path, "rb") as compressed, database_path.open("wb") as database:
                shutil.copyfileobj(compressed, database, length=1024 * 1024)
                database.flush()
                os.fsync(database.fileno())
        except (OSError, EOFError) as exc:
            raise RuntimeError("Verified benchmark seed could not be decompressed") from exc

        _validate_seed(database_path)
        try:
            os.link(database_path, destination)
        except FileExistsError:
            try:
                with sqlite3.connect(destination) as existing:
                    tables = {
                        row[0]
                        for row in existing.execute(
                            "SELECT name FROM sqlite_master WHERE type = 'table'"
                        )
                    }
                    benchmark_count = (
                        existing.execute("SELECT COUNT(*) FROM benchmark_runs").fetchone()[0]
                        if "benchmark_runs" in tables
                        else 0
                    )
                    run_count = (
                        existing.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                        if "runs" in tables
                        else 0
                    )
                    event_count = (
                        existing.execute("SELECT COUNT(*) FROM events").fetchone()[0]
                        if "events" in tables
                        else 0
                    )
            except sqlite3.Error:
                logger.info("Database appeared during seed download; leaving it unchanged")
                return False

            if benchmark_count == 0 and run_count == 0 and event_count == 0:
                os.replace(database_path, destination)
                logger.info("Replaced empty database created during seed download with verified 90-run benchmark seed")
                return True

            logger.info("Database appeared during seed download; leaving it unchanged")
            return False

    logger.info("Installed verified 90-run benchmark seed at %s", destination)
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    db_path = os.environ.get("HARNESS_DB_PATH", "harness.db")
    skip_download = os.environ.get("SKIP_SEED_DOWNLOAD", "").strip().lower() in {"1", "true", "yes"}
    ensure_seed_database(db_path, skip_download=skip_download)


if __name__ == "__main__":
    main()
