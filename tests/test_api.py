"""API integration tests for 2-page batch processing and artifact serving."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.s5_postprocess import export_png_bytes


def _wait_for_completion(client: TestClient, job_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    seen_statuses: list[str] = []
    last_payload: dict = {}

    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/jobs/{job_id}")
        assert resp.status_code == 200
        payload = resp.json()
        last_payload = payload
        if not seen_statuses or seen_statuses[-1] != payload["status"]:
            seen_statuses.append(payload["status"])
        if payload["status"] in ("completed", "failed"):
            return payload
        time.sleep(0.1)

    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s; last={last_payload}")


def test_two_page_batch_upload_and_pdf_png_artifacts(
    tmp_path: Path,
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    shadowed = synthetic_worksheet_bundle["shadowed"]
    angled = synthetic_worksheet_bundle["angled"]
    assert isinstance(shadowed, np.ndarray)
    assert isinstance(angled, np.ndarray)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
    )
    app = create_app(settings=settings)

    page1_bytes = export_png_bytes(shadowed)
    page2_bytes = export_png_bytes(angled)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # Upload 2-page batch using SPEC.md `files[]` field and output_format=pdf
        create_resp = client.post(
            "/api/v1/jobs",
            files=[
                ("files[]", ("page1.png", page1_bytes, "image/png")),
                ("files[]", ("page2.png", page2_bytes, "image/png")),
            ],
            data={
                "mode": "color_clean",
                "sensitivity": "0.45",
                "auto_dewarp": "true",
                "output_format": "pdf",
            },
        )
        assert create_resp.status_code == 202
        created = create_resp.json()
        assert created["status"] == "queued"
        assert created["page_count"] == 2
        job_id = created["job_id"]

        done = _wait_for_completion(client, job_id)
        assert done["status"] == "completed", f"Job failed: {done}"
        assert done["progress"] == 100
        assert len(done["results"]) == 2
        assert done["pdf_url"] is not None

        # Verify every page artifact (original, mask, cleaned) is a valid PNG
        for idx, page_res in enumerate(done["results"], start=1):
            assert page_res["page"] == idx
            for key in ("original_url", "mask_url", "cleaned_url"):
                file_resp = client.get(page_res[key])
                assert file_resp.status_code == 200
                assert file_resp.headers["content-type"] == "image/png"
                assert file_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify multi-page PDF download via both pdf_url and /result
        pdf_resp = client.get(done["pdf_url"])
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content[:5] == b"%PDF-"

        result_pdf = client.get(f"/api/v1/jobs/{job_id}/result")
        assert result_pdf.status_code == 200
        assert result_pdf.headers["content-type"] == "application/pdf"
        assert result_pdf.content[:5] == b"%PDF-"

        # Verify A4 PNG download via /result?format=png&fit_a4=true
        a4_png = client.get(f"/api/v1/jobs/{job_id}/result?format=png&page=1&fit_a4=true")
        assert a4_png.status_code == 200
        assert a4_png.headers["content-type"] == "image/png"
        assert a4_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify manual touch-up A4 export endpoint
        export_resp = client.post(
            "/api/v1/export/a4",
            files={"file": ("touchup.png", page1_bytes, "image/png")},
            data={"output_format": "png", "margin_mm": "15"},
        )
        assert export_resp.status_code == 200
        assert export_resp.headers["content-type"] == "image/png"
        assert export_resp.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify post-upload sensitivity & mode re-tuning via /reprocess actually recomputes mask
        import cv2

        mask_v1 = cv2.imdecode(
            np.frombuffer(client.get(done["results"][0]["mask_url"]).content, np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        assert mask_v1 is not None

        reproc_resp = client.post(
            f"/api/v1/jobs/{job_id}/reprocess",
            json={"sensitivity": 0.20, "mode": "bw_print"},
        )
        assert reproc_resp.status_code == 202
        reproc_done = _wait_for_completion(client, job_id)
        assert reproc_done["status"] == "completed"
        assert reproc_done["revision"] == 2
        assert reproc_done["sensitivity"] == 0.20
        assert reproc_done["mode"] == "bw_print"
        assert "?v=2" in reproc_done["results"][0]["cleaned_url"]

        mask_v2 = cv2.imdecode(
            np.frombuffer(client.get(reproc_done["results"][0]["mask_url"]).content, np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        assert mask_v2 is not None
        assert int(np.count_nonzero(mask_v2)) >= int(np.count_nonzero(mask_v1))

        # Raising sensitivity to 0.85 must genuinely shrink masked pixels (inline reprocess fix)
        reproc_hi = client.post(
            f"/api/v1/jobs/{job_id}/reprocess",
            json={"sensitivity": 0.85, "page": 1},
        )
        assert reproc_hi.status_code == 202
        hi_done = _wait_for_completion(client, job_id)
        assert hi_done["status"] == "completed"
        assert hi_done["revision"] == 3
        mask_v3 = cv2.imdecode(
            np.frombuffer(client.get(hi_done["results"][0]["mask_url"]).content, np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        assert mask_v3 is not None
        assert int(np.count_nonzero(mask_v3)) < int(np.count_nonzero(mask_v2))

        clean_v3 = client.get(hi_done["results"][0]["cleaned_url"])
        assert clean_v3.status_code == 200
        assert clean_v3.content[:8] == b"\x89PNG\r\n\x1a\n"

        # Verify detected regions can be selectively toggled to KEEP via instant compositing fast-path
        p1_regions = hi_done["results"][0]["regions"]
        assert len(p1_regions) >= 1
        first_region_id = p1_regions[0]["id"]

        keep_resp = client.post(
            f"/api/v1/jobs/{job_id}/reprocess",
            json={"keep_regions": {1: [first_region_id]}, "page": 1},
        )
        assert keep_resp.status_code == 202
        keep_payload = keep_resp.json()
        assert keep_payload["status"] == "completed"
        assert keep_payload["revision"] == 4
        updated_first = next(
            r for r in keep_payload["results"][0]["regions"] if r["id"] == first_region_id
        )
        assert updated_first["action"] == "keep"


def test_multipage_pdf_upload_and_touchup_export(
    tmp_path: Path,
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    from app.pipeline.s5_postprocess import export_pdf_bytes

    annotated = synthetic_worksheet_bundle["annotated"]
    assert isinstance(annotated, np.ndarray)

    two_page_pdf = export_pdf_bytes([annotated, annotated])
    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
        pdf_render_dpi=150.0,
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            files=[("files[]", ("homework_pack.pdf", two_page_pdf, "application/pdf"))],
            data={"mode": "color_clean", "output_format": "pdf", "auto_dewarp": "false"},
        )
        assert resp.status_code == 202
        created = resp.json()
        assert created["page_count"] == 2
        job_id = created["job_id"]

        done = _wait_for_completion(client, job_id, timeout_s=45.0)
        assert done["status"] == "completed", f"PDF job failed: {done}"
        assert len(done["results"]) == 2
        assert done["pdf_url"] is not None

        touchup_resp = client.post(
            f"/api/v1/jobs/{job_id}/pages/1/touchup",
            files={"file": ("p1.png", export_png_bytes(annotated), "image/png")},
        )
        assert touchup_resp.status_code == 200
        assert touchup_resp.json()["revision"] == 2

        pdf_out = client.get(f"/api/v1/jobs/{job_id}/result?format=pdf&fit_a4=true")
        assert pdf_out.status_code == 200
        assert pdf_out.headers["content-type"] == "application/pdf"
        assert pdf_out.content[:5] == b"%PDF-"


def test_job_history_delete_and_full_a4_margin_default(tmp_path: Path) -> None:
    import cv2

    # Create an A4-ratio synthetic scan (1240x1754) with a printed header bar near the top
    # (y=30..80 -> scaled 2x to y=60..160 at margin_mm=0, well inside the 177px margin_mm=15 band)
    scan = np.full((1754, 1240, 3), 245, dtype=np.uint8)
    cv2.rectangle(scan, (40, 30), (1200, 80), (40, 130, 35), thickness=-1)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/v1/jobs",
            files=[("files[]", ("math_sheet_a4.png", export_png_bytes(scan), "image/png"))],
            data={"mode": "color_clean", "auto_dewarp": "false", "output_format": "png"},
        )
        assert create_resp.status_code == 202
        job_id = create_resp.json()["job_id"]

        done = _wait_for_completion(client, job_id)
        assert done["status"] == "completed"
        assert done["title"] == "math_sheet_a4.png"
        assert done["created_at"]

        # History endpoint persists and lists the saved record
        hist_resp = client.get("/api/v1/jobs")
        assert hist_resp.status_code == 200
        history = hist_resp.json()
        assert len(history) == 1
        assert history[0]["job_id"] == job_id
        assert history[0]["title"] == "math_sheet_a4.png"
        assert history[0]["thumbnail_url"] is not None

        # Default A4 export uses margin_mm=0.0 -> header bar stays at y=60..160 (unshrunk)
        full_a4_resp = client.get(f"/api/v1/jobs/{job_id}/result?format=png&page=1&fit_a4=true")
        assert full_a4_resp.status_code == 200
        full_a4 = cv2.imdecode(np.frombuffer(full_a4_resp.content, np.uint8), cv2.IMREAD_COLOR)
        assert full_a4 is not None
        assert full_a4.shape == (3508, 2480, 3)
        assert int(full_a4[110, 1240].mean()) < 180, (
            "Default margin_mm=0 should preserve full A4 scale without adding a 15mm border"
        )

        # Explicit margin_mm=15 adds a 177px pure white border -> y=110 is now blank white margin
        margined_resp = client.get(
            f"/api/v1/jobs/{job_id}/result?format=png&page=1&fit_a4=true&margin_mm=15"
        )
        assert margined_resp.status_code == 200
        margined = cv2.imdecode(np.frombuffer(margined_resp.content, np.uint8), cv2.IMREAD_COLOR)
        assert margined is not None
        assert margined.shape == (3508, 2480, 3)
        assert int(margined[110, 1240].mean()) == 255

        # Delete removes the record from disk and history
        del_resp = client.delete(f"/api/v1/jobs/{job_id}")
        assert del_resp.status_code == 204
        assert client.get(f"/api/v1/jobs/{job_id}").status_code == 404
        assert client.get("/api/v1/jobs").json() == []


def test_web_ui_serves_favicon_assets(tmp_path: Path) -> None:
    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if not frontend_dist.is_dir():
        return

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        html = client.get("/")
        assert html.status_code == 200
        assert "/favicon.svg" in html.text
        assert "/favicon.ico" in html.text

        svg_resp = client.get("/favicon.svg")
        assert svg_resp.status_code == 200
        assert "<svg" in svg_resp.text

        ico_resp = client.get("/favicon.ico")
        assert ico_resp.status_code == 200
        assert len(ico_resp.content) > 100


def test_learned_feedback_profile_and_cross_page_pattern_propagation(tmp_path: Path) -> None:
    import cv2

    def _build_page(badge_text: str, red_y: int) -> np.ndarray:
        page = np.full((900, 700, 3), 248, dtype=np.uint8)
        # Printed black prompt
        cv2.putText(page, "Question 1:", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (22, 22, 22), 2)
        # Teal recurring footer badge near bottom-left (detected by chromatic heuristic -> user KEEPs)
        cv2.putText(page, badge_text, (40, 845), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (150, 130, 30), 3)
        # Bright red teacher grading mark in middle-right (user ERASEs)
        cv2.line(page, (460, red_y), (495, red_y + 35), (25, 30, 225), 4)
        cv2.line(page, (495, red_y + 35), (565, red_y - 35), (25, 30, 225), 4)
        return page

    p1 = _build_page("(1B)", red_y=360)
    p2 = _build_page("(2B)", red_y=410)
    p3 = _build_page("(3B)", red_y=390)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Profile starts empty
        stats0 = client.get("/api/v1/feedback")
        assert stats0.status_code == 200
        assert stats0.json()["keep_count"] == 0

        # Job 1: 2-page workbook
        resp1 = client.post(
            "/api/v1/jobs",
            files=[
                ("files[]", ("wb_p1.png", export_png_bytes(p1), "image/png")),
                ("files[]", ("wb_p2.png", export_png_bytes(p2), "image/png")),
            ],
            data={"mode": "color_clean", "auto_dewarp": "false", "output_format": "png"},
        )
        assert resp1.status_code == 202
        job1_id = resp1.json()["job_id"]
        job1 = _wait_for_completion(client, job1_id)
        assert job1["status"] == "completed"

        p1_regs = job1["results"][0]["regions"]
        p2_regs = job1["results"][1]["regions"]
        assert len(p1_regs) >= 2
        assert len(p2_regs) >= 2

        # Identify the bottom-left teal badge region on Page 1 (cy > 0.80)
        badge_p1 = max(p1_regs, key=lambda r: r["y"])
        badge_p2 = max(p2_regs, key=lambda r: r["y"])
        assert badge_p1["y"] > 700
        assert badge_p2["y"] > 700

        # Propagate Page 1 KEEP pattern to all other pages of Job 1
        prop_resp = client.post(
            f"/api/v1/jobs/{job1_id}/pages/1/propagate-keep",
            json={"keep_ids": [badge_p1["id"]], "include_global_profile": False},
        )
        assert prop_resp.status_code == 200
        prop_data = prop_resp.json()
        assert prop_data["total_auto_kept"] >= 1
        assert badge_p2["id"] in prop_data["auto_kept_by_page"].get(
            "2", prop_data["auto_kept_by_page"].get(2, [])
        )
        assert prop_data["feedback"]["keep_count"] >= 1
        assert prop_data["feedback"]["erase_count"] >= 1

        # Verify Page 2 badge region is now action="keep" & auto_kept=True while red mark stays erase
        p2_after = prop_data["job"]["results"][1]["regions"]
        p2_badge_after = next(r for r in p2_after if r["id"] == badge_p2["id"])
        assert p2_badge_after["action"] == "keep"
        assert p2_badge_after["auto_kept"] is True
        p2_red_after = [r for r in p2_after if r["id"] != badge_p2["id"]]
        assert all(r["action"] == "erase" for r in p2_red_after)

        # Job 2: Upload a brand new worksheet page with use_learned_profile=true
        resp2 = client.post(
            "/api/v1/jobs",
            files=[("files[]", ("wb_p3.png", export_png_bytes(p3), "image/png"))],
            data={
                "mode": "color_clean",
                "auto_dewarp": "false",
                "output_format": "png",
                "use_learned_profile": "true",
            },
        )
        assert resp2.status_code == 202
        job2_id = resp2.json()["job_id"]
        job2 = _wait_for_completion(client, job2_id)
        assert job2["status"] == "completed"
        assert job2["use_learned_profile"] is True

        p3_regs = job2["results"][0]["regions"]
        badge_p3 = max(p3_regs, key=lambda r: r["y"])
        assert badge_p3["action"] == "keep"
        assert badge_p3["auto_kept"] is True
        assert all(r["action"] == "erase" for r in p3_regs if r["id"] != badge_p3["id"])

        # Reset feedback profile clears learned counts
        reset_resp = client.delete("/api/v1/feedback")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["keep_count"] == 0
        assert reset_resp.json()["erase_count"] == 0


def test_sse_events_startup_recovery_cancel_and_retry(tmp_path: Path) -> None:
    import json

    import cv2

    from app.schemas import JobRecord
    from app.storage import JobStorage

    page = np.full((600, 480, 3), 248, dtype=np.uint8)
    cv2.putText(page, "1 + 1 =", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    cv2.line(page, (180, 100), (240, 130), (20, 30, 220), 3)
    page_bytes = export_png_bytes(page)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
    )

    # Seed an interrupted "processing" job on disk (simulating a service crash/restart)
    storage = JobStorage(settings)
    stuck_id = "interrupted123"
    saved_input = storage.save_input_file(stuck_id, 1, "interrupted.png", page_bytes)
    storage.save_job(
        JobRecord(
            job_id=stuck_id,
            title="interrupted.png",
            created_at="2026-01-01T00:00:00+00:00",
            status="processing",
            progress=42,
            stage="inpainting",
            mode="color_clean",
            sensitivity=0.45,
            auto_dewarp=False,
            output_format="png",
            input_files=[saved_input],
        )
    )

    # Seed a queued job to verify Cancel transitions cleanly
    cancel_id = "cancelme456"
    saved_cancel_input = storage.save_input_file(cancel_id, 1, "cancel.png", page_bytes)
    storage.save_job(
        JobRecord(
            job_id=cancel_id,
            title="cancel.png",
            created_at="2026-01-01T00:00:01+00:00",
            status="completed",
            progress=100,
            stage="completed",
            mode="color_clean",
            sensitivity=0.45,
            auto_dewarp=False,
            output_format="png",
            input_files=[saved_cancel_input],
        )
    )

    app = create_app(settings=settings)
    with TestClient(app) as client:
        # 1. FastAPI lifespan must automatically mark the interrupted job as failed & retryable
        recovered = client.get(f"/api/v1/jobs/{stuck_id}")
        assert recovered.status_code == 200
        rec_payload = recovered.json()
        assert rec_payload["status"] == "failed"
        assert "Interrupted by service restart" in (rec_payload["error"] or "")

        # 2. SSE endpoint returns 404 for missing job and streams status frames for existing job
        assert client.get("/api/v1/jobs/doesnotexist/events").status_code == 404
        with client.stream("GET", f"/api/v1/jobs/{stuck_id}/events") as sse_resp:
            assert sse_resp.status_code == 200
            assert "text/event-stream" in sse_resp.headers["content-type"]
            body = "".join(sse_resp.iter_text())
        assert "event: status" in body
        data_lines = [line[6:] for line in body.splitlines() if line.startswith("data: ")]
        assert len(data_lines) >= 1
        assert json.loads(data_lines[-1])["status"] == "failed"

        # 3. Retry re-runs the recovered job from its persisted input and completes cleanly
        retry_resp = client.post(f"/api/v1/jobs/{stuck_id}/retry")
        assert retry_resp.status_code == 202
        assert retry_resp.json()["status"] == "queued"

        # Stream live SSE until completion (closes automatically on terminal status)
        live_events: list[dict] = []
        with client.stream("GET", f"/api/v1/jobs/{stuck_id}/events") as live_sse:
            assert live_sse.status_code == 200
            for line in live_sse.iter_lines():
                if line.startswith("data: "):
                    live_events.append(json.loads(line[6:]))

        assert len(live_events) >= 1
        final_event = live_events[-1]
        assert final_event["status"] == "completed", f"Retry failed: {final_event}"
        assert final_event["progress"] == 100
        assert len(final_event["results"]) == 1
        clean_png = client.get(final_event["results"][0]["cleaned_url"])
        assert clean_png.status_code == 200
        assert clean_png.content[:8] == b"\x89PNG\r\n\x1a\n"

        # 4. Cancel marks a queued/processing job as cancelled
        storage.save_job(
            JobRecord(
                job_id=cancel_id,
                title="cancel.png",
                created_at="2026-01-01T00:00:01+00:00",
                status="queued",
                progress=5,
                stage="queued",
                mode="color_clean",
                sensitivity=0.45,
                auto_dewarp=False,
                output_format="png",
                input_files=[saved_cancel_input],
            )
        )
        cancel_resp = client.post(f"/api/v1/jobs/{cancel_id}/cancel")
        assert cancel_resp.status_code == 200
        cancelled = cancel_resp.json()
        assert cancelled["status"] == "failed"
        assert cancelled["stage"] == "cancelled"
        assert "Cancelled" in (cancelled["error"] or "")


def test_grayscale_mode_native_landscape_pdf_export_and_maintenance_endpoints(
    tmp_path: Path,
) -> None:
    import io
    import zipfile

    import cv2

    from app.pipeline.s1_dewarp import render_pdf_pages

    # Landscape scan (1400 x 1000) with shaded gray block and red pen stroke
    landscape = np.full((1000, 1400, 3), 246, dtype=np.uint8)
    cv2.rectangle(landscape, (120, 200), (420, 500), (150, 150, 150), -1)
    cv2.line(landscape, (700, 300), (1050, 420), (20, 20, 225), 5)
    png_bytes = export_png_bytes(landscape)

    settings = Settings(
        storage_dir=tmp_path / "storage",
        models_dir=tmp_path / "models",
        queue_mode="inline",
        inpaint_backend="opencv",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/jobs",
            files=[("files[]", ("landscape.png", png_bytes, "image/png"))],
            data={
                "mode": "grayscale_clean",
                "sensitivity": "0.45",
                "auto_dewarp": "false",
                "output_format": "pdf",
            },
        )
        assert resp.status_code == 202
        job_id = resp.json()["job_id"]
        final = _wait_for_completion(client, job_id)
        assert final["status"] == "completed"
        assert final["mode"] == "grayscale_clean"

        # Export PDF with fit_a4=true and compact quality -> stays landscape A4, never portrait-crushed
        pdf_resp = client.get(
            f"/api/v1/jobs/{job_id}/result?format=pdf&fit_a4=true&margin_mm=5&quality=compact"
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        rendered = render_pdf_pages(pdf_resp.content, dpi=300.0)
        assert len(rendered) == 1
        assert rendered[0].shape[1] > rendered[0].shape[0]

        # Active-learning dataset export ZIP
        ds_resp = client.get("/api/v1/feedback/export")
        assert ds_resp.status_code == 200
        assert ds_resp.headers["content-type"] == "application/zip"
        assert int(ds_resp.headers["x-sample-count"]) == 1
        with zipfile.ZipFile(io.BytesIO(ds_resp.content), "r") as zf:
            assert "manifest.json" in zf.namelist()

        # Storage cache prune endpoint
        prune_resp = client.post("/api/v1/storage/prune-cache?retention_days=30")
        assert prune_resp.status_code == 200
        assert prune_resp.json()["files_removed"] == 0
