"""Job metadata persistence (SQLite WAL) and filesystem artifact storage."""

from __future__ import annotations

import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import redis

from app.config import Settings, get_settings
from app.db import connect_db, ensure_database
from app.schemas import JobRecord

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class JobStorage:
    """Manages job metadata in SQLite (WAL) and uploaded/processed image artifacts on disk."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = self.settings.storage_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = ensure_database(
            self.settings.resolve_database_path(),
            storage_dir=self.root,
        )
        self._redis_client: redis.Redis | None = None
        self._redis_checked = False

    def _get_redis(self) -> redis.Redis | None:
        if self.settings.queue_mode != "redis":
            return None
        if not self._redis_checked:
            self._redis_checked = True
            try:
                client = redis.Redis.from_url(self.settings.redis_url, decode_responses=True)
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None
        return self._redis_client

    def job_dir(self, job_id: str) -> Path:
        if not SAFE_FILENAME_RE.match(job_id):
            raise ValueError(f"Invalid job_id: {job_id!r}")
        return self.root / job_id

    def inputs_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "inputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def outputs_dir(self, job_id: str) -> Path:
        path = self.job_dir(job_id) / "outputs"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def save_job(self, record: JobRecord) -> None:
        """Atomically upsert a job record into SQLite and publish an SSE status update."""
        now = datetime.now(UTC).isoformat()
        if not record.created_at:
            record.created_at = now
        payload = record.model_dump_json()

        with connect_db(self.db_path, storage_dir=self.root) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO jobs (
                        job_id, title, created_at, updated_at, status, stage, progress,
                        mode, sensitivity, auto_dewarp, use_learned_profile, output_format,
                        page_count, revision, error, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        title = excluded.title,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at,
                        status = excluded.status,
                        stage = excluded.stage,
                        progress = excluded.progress,
                        mode = excluded.mode,
                        sensitivity = excluded.sensitivity,
                        auto_dewarp = excluded.auto_dewarp,
                        use_learned_profile = excluded.use_learned_profile,
                        output_format = excluded.output_format,
                        page_count = excluded.page_count,
                        revision = excluded.revision,
                        error = excluded.error,
                        payload_json = excluded.payload_json
                    """,
                    (
                        record.job_id,
                        record.title,
                        record.created_at,
                        now,
                        record.status,
                        record.stage,
                        int(record.progress),
                        record.mode,
                        float(record.sensitivity),
                        int(record.auto_dewarp),
                        int(record.use_learned_profile),
                        record.output_format,
                        len(record.input_files),
                        int(record.revision),
                        record.error,
                        payload,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        from app.events import publish_job_status

        publish_job_status(record, self.settings, redis_client=self._get_redis())

    def update_progress_if_active(
        self,
        job_id: str,
        stage: str,
        progress: int,
    ) -> JobRecord | None:
        """Atomically advance ``stage``/``progress`` only if the job is not completed or cancelled."""
        if not SAFE_FILENAME_RE.match(job_id):
            return None

        updated_record: JobRecord | None = None
        now = datetime.now(UTC).isoformat()

        with connect_db(self.db_path, storage_dir=self.root) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if row is None:
                    conn.execute("ROLLBACK;")
                    return None
                rec = JobRecord.model_validate_json(row["payload_json"])
                if rec.status in ("completed", "failed") or rec.stage == "cancelled":
                    conn.execute("ROLLBACK;")
                    return None

                next_progress = max(rec.progress, min(96, int(progress)))
                if rec.status == "processing" and rec.stage == stage and rec.progress == next_progress:
                    conn.execute("ROLLBACK;")
                    return rec

                rec.status = "processing"
                rec.stage = stage
                rec.progress = next_progress
                payload = rec.model_dump_json()
                conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?, stage = ?, progress = ?, updated_at = ?, payload_json = ?
                    WHERE job_id = ?
                    """,
                    (rec.status, rec.stage, rec.progress, now, payload, job_id),
                )
                conn.execute("COMMIT;")
                updated_record = rec
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        if updated_record is not None:
            from app.events import publish_job_status

            publish_job_status(updated_record, self.settings, redis_client=self._get_redis())
        return updated_record

    def get_job(self, job_id: str) -> JobRecord | None:
        """Fetch a single job record from SQLite."""
        if not SAFE_FILENAME_RE.match(job_id):
            return None
        with connect_db(self.db_path, storage_dir=self.root) as conn:
            row = conn.execute("SELECT payload_json FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return JobRecord.model_validate_json(row["payload_json"])

    def list_jobs(
        self,
        limit: int = 50,
        status: str | None = None,
        q: str | None = None,
    ) -> list[JobRecord]:
        """Return saved job records from SQLite sorted newest-first."""
        clauses: list[str] = []
        params: list[object] = []

        if status:
            clauses.append("status = ?")
            params.append(status)
        if q:
            clauses.append("LOWER(title) LIKE ?")
            params.append(f"%{q.strip().lower()}%")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT payload_json FROM jobs {where_sql} ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))

        with connect_db(self.db_path, storage_dir=self.root) as conn:
            rows = conn.execute(sql, params).fetchall()

        records: list[JobRecord] = []
        for row in rows:
            try:
                records.append(JobRecord.model_validate_json(row["payload_json"]))
            except Exception:
                continue
        return records

    def list_active_jobs(self) -> list[JobRecord]:
        """Return all currently ``queued`` or ``processing`` jobs using the status index."""
        with connect_db(self.db_path, storage_dir=self.root) as conn:
            rows = conn.execute(
                """
                SELECT payload_json FROM jobs
                WHERE status IN ('queued', 'processing')
                ORDER BY created_at ASC
                """
            ).fetchall()
        records: list[JobRecord] = []
        for row in rows:
            try:
                records.append(JobRecord.model_validate_json(row["payload_json"]))
            except Exception:
                continue
        return records

    def delete_job(self, job_id: str) -> bool:
        """Delete a persisted job record from SQLite and remove its files from disk."""
        if not SAFE_FILENAME_RE.match(job_id):
            return False

        deleted_db = False
        with connect_db(self.db_path, storage_dir=self.root) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
                deleted_db = cur.rowcount > 0
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        target_dir = self.job_dir(job_id)
        existed_dir = target_dir.exists()
        if existed_dir:
            shutil.rmtree(target_dir, ignore_errors=True)

        client = self._get_redis()
        if client is not None:
            client.delete(
                f"worksheet:job:{job_id}",
                f"worksheet:job:{job_id}:pages",
                f"worksheet:job:{job_id}:done_count",
                f"worksheet:job:{job_id}:expected_count",
            )
        return deleted_db or existed_dir

    def save_input_file(self, job_id: str, page_index: int, original_name: str, data: bytes) -> str:
        ext = Path(original_name).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}:
            ext = ".png"
        filename = f"page_{page_index}_input{ext}"
        dest = self.inputs_dir(job_id) / filename
        dest.write_bytes(data)
        return filename

    def save_output_bytes(self, job_id: str, filename: str, data: bytes) -> Path:
        if not SAFE_FILENAME_RE.match(filename):
            raise ValueError(f"Unsafe artifact filename: {filename!r}")
        dest = self.outputs_dir(job_id) / filename
        dest.write_bytes(data)
        return dest

    def resolve_output_file(self, job_id: str, filename: str) -> Path | None:
        if not SAFE_FILENAME_RE.match(job_id) or not SAFE_FILENAME_RE.match(filename):
            return None
        candidate = (self.job_dir(job_id) / "outputs" / filename).resolve()
        outputs_root = (self.job_dir(job_id) / "outputs").resolve()
        try:
            candidate.relative_to(outputs_root)
        except ValueError:
            return None
        return candidate if candidate.is_file() else None

    def prune_intermediate_caches(self, retention_days: int) -> dict[str, int]:
        """Remove heavy Stage 2-4 cache files from completed jobs older than ``retention_days``.

        Preserves user-facing artifacts (``*_orig.png``, ``*_clean.png``, ``*_mask.png``,
        ``cleaned_worksheet.pdf``) and input uploads so history browsing and exports keep working.
        """
        if retention_days <= 0:
            return {"jobs_pruned": 0, "files_removed": 0, "bytes_freed": 0}

        import time

        cutoff_ts = time.time() - float(retention_days) * 86400.0
        cache_suffixes = (
            "_norm.png",
            "_prob.png",
            "_printed.png",
            "_full_inpainted.png",
            "_region_labels.png",
        )
        jobs_pruned = 0
        files_removed = 0
        bytes_freed = 0

        for rec in self.list_jobs(limit=1000, status="completed"):
            out_dir = self.job_dir(rec.job_id) / "outputs"
            if not out_dir.is_dir():
                continue
            pruned_this_job = False
            for path in out_dir.iterdir():
                if not path.is_file() or not path.name.endswith(cache_suffixes):
                    continue
                try:
                    stat = path.stat()
                    if stat.st_mtime < cutoff_ts:
                        size = stat.st_size
                        path.unlink(missing_ok=True)
                        files_removed += 1
                        bytes_freed += size
                        pruned_this_job = True
                except OSError:
                    continue
            if pruned_this_job:
                jobs_pruned += 1

        return {
            "jobs_pruned": jobs_pruned,
            "files_removed": files_removed,
            "bytes_freed": bytes_freed,
        }
