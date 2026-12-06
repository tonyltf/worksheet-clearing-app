"""Integration tests for Redis async job queue & horizontal multi-page fan-out/fan-in."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import redis

from app.config import Settings
from app.pipeline.s5_postprocess import export_png_bytes
from app.schemas import JobRecord
from app.storage import JobStorage
from app.worker.tasks import enqueue_job, enqueue_reprocess_job, run_redis_worker_loop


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


def test_redis_horizontal_page_fanout_and_single_page_reprocess(
    tmp_path: Path,
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    redis_url = "redis://127.0.0.1:6379/0"
    if not _redis_available(redis_url):
        pytest.skip("Local redis-server is not running on 127.0.0.1:6379")

    shadowed = synthetic_worksheet_bundle["shadowed"]
    annotated = synthetic_worksheet_bundle["annotated"]
    assert isinstance(shadowed, np.ndarray)
    assert isinstance(annotated, np.ndarray)

    queue_key = f"worksheet:test:fanout:{uuid.uuid4().hex}"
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
    p1 = storage.save_input_file(job_id, 1, "p1.png", export_png_bytes(shadowed))
    p2 = storage.save_input_file(job_id, 2, "p2.png", export_png_bytes(annotated))
    record = JobRecord(
        job_id=job_id,
        status="queued",
        stage="queued",
        progress=0,
        mode="color_clean",
        sensitivity=0.45,
        auto_dewarp=False,
        output_format="pdf",
        input_files=[p1, p2],
    )
    storage.save_job(record)

    # Enqueue fans out 2 separate per-page tasks onto Redis
    enqueue_job(job_id, settings=settings)

    # Simulate 2 horizontal worker instances consuming 1 page task each in parallel
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(run_redis_worker_loop, settings, 3, 1)
        f2 = pool.submit(run_redis_worker_loop, settings, 3, 1)
        assert f1.result() + f2.result() == 2

    done = storage.get_job(job_id)
    assert done is not None
    assert done.status == "completed"
    assert done.progress == 100
    assert [r.page for r in done.results] == [1, 2]
    assert done.pdf_filename == "cleaned_worksheet.pdf"
    assert storage.resolve_output_file(job_id, "cleaned_worksheet.pdf") is not None

    # Now reprocess ONLY page 1 via Redis fan-out and verify page 2 result stays preserved
    done.sensitivity = 0.30
    done.status = "processing"
    storage.save_job(done)
    enqueue_reprocess_job(
        job_id=job_id,
        sensitivity=0.30,
        page=1,
        sensitivity_changed=True,
        settings=settings,
    )
    assert run_redis_worker_loop(settings=settings, poll_timeout=2, max_jobs=1) == 1

    reproc = storage.get_job(job_id)
    assert reproc is not None
    assert reproc.status == "completed"
    assert reproc.revision == 2
    assert [r.page for r in reproc.results] == [1, 2]
