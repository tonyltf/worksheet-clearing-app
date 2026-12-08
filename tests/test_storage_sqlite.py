"""Unit tests for WAL-mode SQLite metadata storage, filtering, concurrency, and legacy migration."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.config import Settings
from app.pipeline.feedback import FeedbackProfileStore
from app.schemas import JobRecord
from app.storage import JobStorage


def _make_record(
    job_id: str,
    *,
    title: str = "sheet.png",
    status: str = "completed",
    stage: str = "completed",
    progress: int = 100,
    created_at: str = "2026-06-01T10:00:00+00:00",
) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        title=title,
        created_at=created_at,
        status=status,  # type: ignore[arg-type]
        stage=stage,
        progress=progress,
        mode="color_clean",
        sensitivity=0.45,
        auto_dewarp=True,
        output_format="png",
        input_files=["page_1_input.png"],
    )


def test_sqlite_metadata_wal_mode_filtering_and_filesystem_artifacts(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", queue_mode="inline")
    storage = JobStorage(settings)

    assert storage.db_path == (tmp_path / "storage" / "clearsheet.db").resolve()
    assert storage.db_path.is_file()

    # Verify WAL journal mode is active
    conn = sqlite3.connect(str(storage.db_path))
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        conn.close()
    assert str(journal_mode).lower() == "wal"

    # Save jobs + binary artifact; verify no legacy job.json is created
    storage.save_input_file("job-a", 1, "math.png", b"\x89PNG\r\n\x1a\nfake")
    storage.save_output_bytes("job-a", "page_1_clean.png", b"\x89PNG\r\n\x1a\nclean")
    storage.save_job(
        _make_record(
            "job-a", title="Math Quiz 1", status="completed", created_at="2026-06-01T08:00:00+00:00"
        )
    )
    storage.save_job(
        _make_record(
            "job-b",
            title="Science Worksheet",
            status="processing",
            stage="segmentation",
            progress=40,
            created_at="2026-06-01T09:00:00+00:00",
        )
    )
    storage.save_job(
        _make_record(
            "job-c",
            title="Math Homework 2",
            status="failed",
            stage="cancelled",
            progress=15,
            created_at="2026-06-01T10:00:00+00:00",
        )
    )

    assert not (tmp_path / "storage" / "job-a" / "job.json").exists()
    assert storage.resolve_output_file("job-a", "page_1_clean.png") is not None

    # Default listing is sorted newest-first
    all_jobs = storage.list_jobs()
    assert [j.job_id for j in all_jobs] == ["job-c", "job-b", "job-a"]

    # Status & title filters execute via SQLite
    assert [j.job_id for j in storage.list_jobs(status="completed")] == ["job-a"]
    assert [j.job_id for j in storage.list_jobs(q="math")] == ["job-c", "job-a"]
    assert [j.job_id for j in storage.list_active_jobs()] == ["job-b"]

    # Atomic progress update advances active job but refuses to overwrite cancelled/failed jobs
    adv = storage.update_progress_if_active("job-b", "inpainting", 72)
    assert adv is not None
    assert adv.stage == "inpainting"
    assert adv.progress == 72

    ignored = storage.update_progress_if_active("job-c", "inpainting", 80)
    assert ignored is None
    still_cancelled = storage.get_job("job-c")
    assert still_cancelled is not None
    assert still_cancelled.status == "failed"
    assert still_cancelled.stage == "cancelled"

    # Delete removes both SQLite row and filesystem artifacts
    assert storage.delete_job("job-a") is True
    assert storage.get_job("job-a") is None
    assert not (tmp_path / "storage" / "job-a").exists()


def test_legacy_json_auto_migration_into_sqlite(tmp_path: Path) -> None:
    storage_dir = tmp_path / "storage"
    legacy_job_dir = storage_dir / "legacy-job-01"
    (legacy_job_dir / "outputs").mkdir(parents=True)
    (legacy_job_dir / "outputs" / "page_1_clean.png").write_bytes(b"\x89PNG\r\n\x1a\nlegacy")

    legacy_rec = _make_record("legacy-job-01", title="Old Scan.png", status="completed")
    (legacy_job_dir / "job.json").write_text(legacy_rec.model_dump_json(), encoding="utf-8")

    legacy_feedback = {
        "keep_samples": [
            {
                "features": [0.1] * 14,
                "cx": 0.08,
                "cy": 0.92,
                "job_id": "legacy-job-01",
                "page": 1,
                "timestamp": "2026-05-01T12:00:00+00:00",
            }
        ],
        "erase_samples": [
            {
                "features": [0.8] * 14,
                "cx": 0.50,
                "cy": 0.50,
                "job_id": "legacy-job-01",
                "page": 1,
                "timestamp": "2026-05-01T12:00:00+00:00",
            }
        ],
        "updated_at": "2026-05-01T12:00:00+00:00",
    }
    (storage_dir / "feedback_profile.json").write_text(json.dumps(legacy_feedback), encoding="utf-8")

    # First instantiation of JobStorage automatically migrates both legacy stores into clearsheet.db
    settings = Settings(storage_dir=storage_dir, queue_mode="inline")
    storage = JobStorage(settings)

    migrated = storage.get_job("legacy-job-01")
    assert migrated is not None
    assert migrated.title == "Old Scan.png"
    assert storage.resolve_output_file("legacy-job-01", "page_1_clean.png") is not None
    assert not (legacy_job_dir / "job.json").exists()

    fb = FeedbackProfileStore(storage_dir)
    stats = fb.stats()
    assert stats["keep_count"] == 1
    assert stats["erase_count"] == 1
    assert stats["updated_at"] == "2026-05-01T12:00:00+00:00"
    assert not (storage_dir / "feedback_profile.json").exists()


def test_sqlite_concurrent_writes_are_thread_safe(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage", queue_mode="inline")
    storage = JobStorage(settings)
    feedback = FeedbackProfileStore(settings.storage_dir, db_path=settings.resolve_database_path())

    def _worker(idx: int) -> None:
        jid = f"concurrent-{idx:02d}"
        storage.save_job(_make_record(jid, title=f"Sheet {idx}"))
        feedback.record_page_feedback(
            jid,
            1,
            {
                1: {"features": [0.2] * 14, "cx": 0.1, "cy": 0.9},
                2: {"features": [0.7] * 14, "cx": 0.5, "cy": 0.5},
            },
            keep_ids={1},
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(24)))

    assert len(storage.list_jobs(limit=50)) == 24
    fb_stats = feedback.stats()
    assert fb_stats["keep_count"] == 24
    assert fb_stats["erase_count"] == 24


def test_cache_ttl_pruning_and_active_learning_dataset_export(tmp_path: Path) -> None:
    import io
    import os
    import time
    import zipfile

    from app.pipeline.feedback import export_reviewed_dataset_zip
    from app.schemas import PageResult

    settings = Settings(storage_dir=tmp_path / "storage", queue_mode="inline")
    storage = JobStorage(settings)

    rec = _make_record("reviewed-job-01", title="Workbook P1.png", status="completed")
    rec.revision = 2
    rec.results = [
        PageResult(
            page=1,
            original_url="/api/v1/jobs/reviewed-job-01/files/page_1_orig.png",
            mask_url="/api/v1/jobs/reviewed-job-01/files/page_1_mask.png",
            cleaned_url="/api/v1/jobs/reviewed-job-01/files/page_1_clean.png",
            image_width=100,
            image_height=100,
        )
    ]
    storage.save_job(rec)

    for fname in (
        "page_1_orig.png",
        "page_1_mask.png",
        "page_1_clean.png",
        "page_1_norm.png",
        "page_1_prob.png",
        "page_1_full_inpainted.png",
    ):
        storage.save_output_bytes("reviewed-job-01", fname, b"\x89PNG\r\n\x1a\nfake")

    # Export active-learning ZIP before pruning
    zip_bytes, count = export_reviewed_dataset_zip(
        storage_dir=settings.storage_dir,
        db_path=settings.resolve_database_path(),
        reviewed_only=True,
    )
    assert count == 1
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "images/reviewed_p1_input.png" in names
        assert "masks/reviewed_p1_mask.png" in names
        assert "cleaned/reviewed_p1_clean.png" in names

    # Age intermediate caches by 20 days and prune with 14-day TTL
    old_ts = time.time() - 20 * 86400
    for fname in ("page_1_norm.png", "page_1_prob.png", "page_1_full_inpainted.png"):
        p = storage.resolve_output_file("reviewed-job-01", fname)
        assert p is not None
        os.utime(p, (old_ts, old_ts))

    stats = storage.prune_intermediate_caches(retention_days=14)
    assert stats["jobs_pruned"] == 1
    assert stats["files_removed"] == 3
    # Heavy caches removed, user-facing artifacts preserved
    assert storage.resolve_output_file("reviewed-job-01", "page_1_norm.png") is None
    assert storage.resolve_output_file("reviewed-job-01", "page_1_clean.png") is not None
    assert storage.resolve_output_file("reviewed-job-01", "page_1_orig.png") is not None
