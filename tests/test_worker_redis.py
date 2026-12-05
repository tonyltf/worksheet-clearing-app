"""Integration test for the Redis async job queue worker (app/worker/tasks.py)."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest
import redis

from app.config import Settings
from app.pipeline.s5_postprocess import export_png_bytes
from app.schemas import JobRecord
from app.storage import JobStorage
from app.worker.tasks import enqueue_job, run_redis_worker_loop


def _redis_available(url: str) -> bool:
    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=1)
        client.ping()
        return True
    except Exception:
        return False


def test_redis_queue_worker_processes_queued_job(
    tmp_path: Path,
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    redis_url = "redis://127.0.0.1:6379/0"
    if not _redis_available(redis_url):
        pytest.skip("Local redis-server is not running on 127.0.0.1:6379")

    shadowed = synthetic_worksheet_bundle["shadowed"]
    assert isinstance(shadowed, np.ndarray)

    queue_key = f"worksheet:test:queue:{uuid.uuid4().hex}"
    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="redis",
        redis_url=redis_url,
        redis_queue_key=queue_key,
        inpaint_backend="opencv",
    )

    storage = JobStorage(settings)
    job_id = str(uuid.uuid4())
    saved = storage.save_input_file(job_id, 1, "sample.png", export_png_bytes(shadowed))
    record = JobRecord(
        job_id=job_id,
        status="queued",
        stage="queued",
        progress=0,
        mode="color_clean",
        sensitivity=0.45,
        auto_dewarp=False,
        output_format="png",
        input_files=[saved],
    )
    storage.save_job(record)

    enqueue_job(job_id, settings=settings)
    processed_count = run_redis_worker_loop(settings=settings, poll_timeout=2, max_jobs=1)
    assert processed_count == 1

    final_record = storage.get_job(job_id)
    assert final_record is not None
    assert final_record.status == "completed"
    assert final_record.progress == 100
    assert len(final_record.results) == 1
    assert storage.resolve_output_file(job_id, "page_1_clean.png") is not None
