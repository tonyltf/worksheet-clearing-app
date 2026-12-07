"""Job metadata persistence (Redis + filesystem fallback) and artifact file storage."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import redis

from app.config import Settings, get_settings
from app.schemas import JobRecord

SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class JobStorage:
    """Manages job records and uploaded/processed image artifacts on disk and Redis."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = self.settings.storage_dir
        self.root.mkdir(parents=True, exist_ok=True)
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

    def _job_json_path(self, job_id: str) -> Path:
        d = self.job_dir(job_id)
        d.mkdir(parents=True, exist_ok=True)
        return d / "job.json"

    def save_job(self, record: JobRecord) -> None:
        if not record.created_at:
            record.created_at = datetime.now(UTC).isoformat()
        payload = record.model_dump_json()
        json_path = self._job_json_path(record.job_id)
        tmp_path = json_path.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        tmp_path.replace(json_path)

        client = self._get_redis()
        if client is not None:
            client.set(f"worksheet:job:{record.job_id}", payload)

        from app.events import publish_job_status

        publish_job_status(record, self.settings, redis_client=client)

    def get_job(self, job_id: str) -> JobRecord | None:
        if not SAFE_FILENAME_RE.match(job_id):
            return None

        client = self._get_redis()
        if client is not None:
            raw = client.get(f"worksheet:job:{job_id}")
            if raw:
                return JobRecord.model_validate_json(raw)

        json_path = self.job_dir(job_id) / "job.json"
        if not json_path.exists():
            return None
        record = JobRecord.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
        if not record.created_at:
            mtime = datetime.fromtimestamp(json_path.stat().st_mtime, tz=UTC)
            record.created_at = mtime.isoformat()
        return record

    def list_jobs(self, limit: int = 50) -> list[JobRecord]:
        """Return saved job records from disk sorted newest-first."""
        records: list[tuple[float, JobRecord]] = []
        if not self.root.exists():
            return []

        for entry in self.root.iterdir():
            if not entry.is_dir() or not SAFE_FILENAME_RE.match(entry.name):
                continue
            json_path = entry / "job.json"
            if not json_path.is_file():
                continue
            try:
                rec = JobRecord.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
                mtime = json_path.stat().st_mtime
                if not rec.created_at:
                    rec.created_at = datetime.fromtimestamp(mtime, tz=UTC).isoformat()
                records.append((mtime, rec))
            except Exception:
                continue

        records.sort(key=lambda item: (item[1].created_at, item[0]), reverse=True)
        return [rec for _, rec in records[:limit]]

    def delete_job(self, job_id: str) -> bool:
        """Delete a persisted job record and all its uploaded/processed files."""
        if not SAFE_FILENAME_RE.match(job_id):
            return False
        target_dir = self.job_dir(job_id)
        existed = target_dir.exists()
        if existed:
            shutil.rmtree(target_dir, ignore_errors=True)

        client = self._get_redis()
        if client is not None:
            client.delete(
                f"worksheet:job:{job_id}",
                f"worksheet:job:{job_id}:pages",
                f"worksheet:job:{job_id}:done_count",
                f"worksheet:job:{job_id}:expected_count",
            )
        return existed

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
