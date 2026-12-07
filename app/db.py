"""SQLite metadata store (WAL mode) for ClearSheet job records and learned feedback."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from app.schemas import JobRecord

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: set[tuple[str, int]] = set()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT NOT NULL,
    progress INTEGER NOT NULL DEFAULT 0,
    mode TEXT NOT NULL,
    sensitivity REAL NOT NULL,
    auto_dewarp INTEGER NOT NULL DEFAULT 1,
    use_learned_profile INTEGER NOT NULL DEFAULT 1,
    output_format TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    revision INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs (status);

CREATE TABLE IF NOT EXISTS feedback_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL CHECK (label IN ('keep', 'erase')),
    job_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    cx REAL NOT NULL,
    cy REAL NOT NULL,
    features_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_label_id ON feedback_samples (label, id);
CREATE INDEX IF NOT EXISTS idx_feedback_job_page ON feedback_samples (job_id, page);
"""


def _open_raw_connection(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _migrate_legacy_jobs(conn: sqlite3.Connection, storage_dir: Path) -> list[Path]:
    """Import pre-existing ``storage/<job_id>/job.json`` files into SQLite once."""
    row = conn.execute("SELECT value FROM meta WHERE key = 'legacy_jobs_migrated'").fetchone()
    if row is not None and row["value"] == "1":
        return []

    migrated_paths: list[Path] = []
    if storage_dir.is_dir():
        now = datetime.now(UTC).isoformat()
        for entry in storage_dir.iterdir():
            if not entry.is_dir():
                continue
            json_path = entry / "job.json"
            if not json_path.is_file():
                continue
            try:
                rec = JobRecord.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
                if not rec.created_at:
                    mtime = datetime.fromtimestamp(json_path.stat().st_mtime, tz=UTC)
                    rec.created_at = mtime.isoformat()
                payload = rec.model_dump_json()
                conn.execute(
                    """
                    INSERT OR IGNORE INTO jobs (
                        job_id, title, created_at, updated_at, status, stage, progress,
                        mode, sensitivity, auto_dewarp, use_learned_profile, output_format,
                        page_count, revision, error, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.job_id,
                        rec.title,
                        rec.created_at,
                        now,
                        rec.status,
                        rec.stage,
                        int(rec.progress),
                        rec.mode,
                        float(rec.sensitivity),
                        int(rec.auto_dewarp),
                        int(rec.use_learned_profile),
                        rec.output_format,
                        len(rec.input_files),
                        int(rec.revision),
                        rec.error,
                        payload,
                    ),
                )
                migrated_paths.append(json_path)
            except Exception as exc:
                logger.warning("Skipping invalid legacy job metadata %s: %s", json_path, exc)

    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('legacy_jobs_migrated', '1')")
    return migrated_paths


def _migrate_legacy_feedback(conn: sqlite3.Connection, storage_dir: Path) -> int:
    """Import pre-existing ``storage/feedback_profile.json`` into SQLite once."""
    row = conn.execute("SELECT value FROM meta WHERE key = 'legacy_feedback_migrated'").fetchone()
    if row is not None and row["value"] == "1":
        return 0

    legacy_path = storage_dir / "feedback_profile.json"
    migrated = 0
    if legacy_path.is_file():
        try:
            data = json.loads(legacy_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                now = datetime.now(UTC).isoformat()
                for label, key in (("keep", "keep_samples"), ("erase", "erase_samples")):
                    samples = data.get(key, [])
                    if not isinstance(samples, list):
                        continue
                    for sample in samples:
                        if not isinstance(sample, dict) or "features" not in sample:
                            continue
                        conn.execute(
                            """
                            INSERT INTO feedback_samples (
                                label, job_id, page, cx, cy, features_json, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                label,
                                str(sample.get("job_id", "legacy")),
                                int(sample.get("page", 1)),
                                float(sample.get("cx", 0.5)),
                                float(sample.get("cy", 0.5)),
                                json.dumps(sample["features"]),
                                str(sample.get("timestamp", now)),
                            ),
                        )
                        migrated += 1
                updated_at = str(data.get("updated_at", ""))
                if updated_at:
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('feedback_updated_at', ?)",
                        (updated_at,),
                    )
        except Exception as exc:
            logger.warning("Skipping invalid legacy feedback profile %s: %s", legacy_path, exc)

    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('legacy_feedback_migrated', '1')")
    return migrated


def ensure_database(db_path: Path, storage_dir: Path | None = None) -> Path:
    """Ensure SQLite schema, WAL mode, and one-time legacy JSON migrations are initialized."""
    resolved = db_path.resolve()
    key_str = str(resolved)
    if resolved.is_file():
        inode = resolved.stat().st_ino
        if (key_str, inode) in _INITIALIZED_DBS:
            return resolved

    with _INIT_LOCK:
        if resolved.is_file():
            inode = resolved.stat().st_ino
            if (key_str, inode) in _INITIALIZED_DBS:
                return resolved

        conn = _open_raw_connection(resolved)
        migrated_job_paths: list[Path] = []
        migrated_feedback = 0
        legacy_root = storage_dir or resolved.parent
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.executescript(_SCHEMA_SQL)

            conn.execute("BEGIN IMMEDIATE;")
            try:
                migrated_job_paths = _migrate_legacy_jobs(conn, legacy_root)
                migrated_feedback = _migrate_legacy_feedback(conn, legacy_root)
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        finally:
            conn.close()

        # Remove migrated legacy JSON files after SQLite commit so there is one source of truth
        if migrated_job_paths:
            for old_json in migrated_job_paths:
                old_json.unlink(missing_ok=True)
            logger.info(
                "Migrated %d legacy job.json record(s) into %s", len(migrated_job_paths), resolved
            )

        if migrated_feedback > 0:
            (legacy_root / "feedback_profile.json").unlink(missing_ok=True)
            logger.info("Migrated %d legacy feedback sample(s) into %s", migrated_feedback, resolved)

        if resolved.is_file():
            _INITIALIZED_DBS.add((key_str, resolved.stat().st_ino))

    return resolved


@contextmanager
def connect_db(db_path: Path, storage_dir: Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a WAL-enabled SQLite connection with 30 s busy timeout and automatic cleanup."""
    resolved = ensure_database(db_path, storage_dir=storage_dir)
    conn = _open_raw_connection(resolved)
    try:
        yield conn
    finally:
        conn.close()
