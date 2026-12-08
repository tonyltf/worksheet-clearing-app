"""REST API routes implementing the SPEC.md contract (/jobs, /jobs/{id}, /jobs/{id}/result)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import cv2
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.config import Settings, get_settings
from app.events import stream_job_events
from app.pipeline.feedback import FeedbackProfileStore, export_reviewed_dataset_zip
from app.pipeline.s1_dewarp import load_image_with_exif, render_pdf_pages
from app.pipeline.s5_postprocess import export_pdf_bytes, export_png_bytes, fit_to_a4_canvas
from app.schemas import (
    FeedbackStatsResponse,
    JobCreateResponse,
    JobRecord,
    JobReprocessRequest,
    JobStatusResponse,
    JobSummary,
    OutputFormat,
    OutputMode,
    PdfQuality,
    PropagateKeepRequest,
    PropagateKeepResponse,
)
from app.storage import JobStorage
from app.worker.tasks import (
    cancel_job,
    enqueue_job,
    enqueue_reprocess_job,
    ensure_fresh_job_pdf,
    propagate_keep_pattern,
    retry_job,
)

router = APIRouter(tags=["jobs"])

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".pdf"}


def _parse_bool(raw: object, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


@router.get("/feedback", response_model=FeedbackStatsResponse)
def get_feedback_stats(
    settings: Settings = Depends(get_settings),
) -> FeedbackStatsResponse:
    """Return learned Keep/Erase sample counts for the persistent feedback profile."""
    store = FeedbackProfileStore(settings.storage_dir, db_path=settings.resolve_database_path())
    return FeedbackStatsResponse(**store.stats())


@router.delete("/feedback", response_model=FeedbackStatsResponse)
def reset_feedback_profile(
    settings: Settings = Depends(get_settings),
) -> FeedbackStatsResponse:
    """Clear all learned Keep/Erase preferences from the persistent feedback profile."""
    store = FeedbackProfileStore(settings.storage_dir, db_path=settings.resolve_database_path())
    return FeedbackStatsResponse(**store.clear())


@router.get("/feedback/export")
def export_feedback_training_dataset(
    reviewed_only: bool = Query(default=False),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Export completed or reviewed worksheet inputs/masks as a ZIP dataset for fine-tuning."""
    zip_bytes, count = export_reviewed_dataset_zip(
        storage_dir=settings.storage_dir,
        db_path=settings.resolve_database_path(),
        reviewed_only=reviewed_only,
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": 'attachment; filename="clearsheet_training_dataset.zip"',
            "X-Sample-Count": str(count),
        },
    )


@router.post("/storage/prune-cache")
def prune_storage_cache(
    retention_days: int | None = Query(default=None, ge=0, le=3650),
    settings: Settings = Depends(get_settings),
) -> dict[str, int]:
    """Prune stale Stage 2-4 intermediate cache PNGs older than ``retention_days``."""
    days = settings.cache_retention_days if retention_days is None else retention_days
    return JobStorage(settings).prune_intermediate_caches(days)


@router.get("/jobs", response_model=list[JobSummary])
def list_jobs(
    limit: int = Query(default=50, ge=1, le=200),
    job_status: str | None = Query(default=None, alias="status"),
    q: str | None = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> list[JobSummary]:
    """List saved worksheet jobs from SQLite metadata store, newest first."""
    storage = JobStorage(settings)
    return [
        rec.to_summary(api_prefix=settings.api_prefix)
        for rec in storage.list_jobs(limit=limit, status=job_status, q=q)
    ]


@router.post(
    "/jobs",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobCreateResponse,
)
async def create_job(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> JobCreateResponse:
    """Accept one or more worksheet images or multi-page PDFs and queue a clearing job.

    Supports both ``files[]`` (per SPEC.md) and ``files`` multipart field names.
    Multi-page PDFs are rasterized at full 300 DPI (no downscaling) into individual pages.
    """
    form = await request.form()

    uploads: list[StarletteUploadFile] = []
    for key in ("files[]", "files", "file"):
        for item in form.getlist(key):
            if isinstance(item, StarletteUploadFile):
                uploads.append(item)

    if not uploads:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one image or PDF file must be provided in 'files[]' or 'files'.",
        )

    mode_raw = str(form.get("mode", "color_clean"))
    if mode_raw not in ("color_clean", "grayscale_clean", "bw_print"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="mode must be 'color_clean', 'grayscale_clean', or 'bw_print'.",
        )
    mode: OutputMode = mode_raw  # type: ignore[assignment]

    output_format_raw = str(form.get("output_format", "png"))
    if output_format_raw not in ("png", "pdf"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="output_format must be 'png' or 'pdf'.",
        )
    output_format: OutputFormat = output_format_raw  # type: ignore[assignment]

    try:
        sensitivity = float(form.get("sensitivity", settings.default_sensitivity))
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="sensitivity must be a float between 0.1 and 0.9.",
        ) from exc

    if not (0.1 <= sensitivity <= 0.9):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="sensitivity must be between 0.1 and 0.9.",
        )

    auto_dewarp = _parse_bool(form.get("auto_dewarp"), default=True)
    use_learned_profile = _parse_bool(form.get("use_learned_profile"), default=True)
    fit_a4 = _parse_bool(form.get("fit_a4"), default=False)
    try:
        margin_mm = float(form.get("margin_mm", 0.0))
    except (TypeError, ValueError):
        margin_mm = 0.0

    job_id = str(uuid.uuid4())
    storage = JobStorage(settings)
    saved_inputs: list[str] = []
    source_names: list[str] = []
    page_counter = 0

    for upload in uploads:
        filename = upload.filename or f"page_{page_counter + 1}.png"
        source_names.append(Path(filename).name)
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file format '{ext}'. Supported: jpg, png, webp, heic, pdf.",
            )

        data = await upload.read()
        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Uploaded file '{filename}' is empty.",
            )

        is_pdf = ext == ".pdf" or data[:5] == b"%PDF-"
        if is_pdf:
            if len(data) > settings.max_pdf_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"PDF '{filename}' exceeds the 50 MB upload limit.",
                )
            try:
                remaining_budget = max(1, settings.max_pdf_pages - page_counter)
                pdf_pages = render_pdf_pages(
                    data,
                    dpi=settings.pdf_render_dpi,
                    max_pages=remaining_budget,
                )
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                ) from exc

            for page_bgr in pdf_pages:
                page_counter += 1
                saved_name = storage.save_input_file(
                    job_id, page_counter, f"page_{page_counter}.png", export_png_bytes(page_bgr)
                )
                saved_inputs.append(saved_name)
        else:
            if len(data) > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File '{filename}' exceeds the 20 MB upload limit.",
                )
            page_counter += 1
            saved_name = storage.save_input_file(job_id, page_counter, filename, data)
            saved_inputs.append(saved_name)

    title = (
        source_names[0]
        if len(source_names) == 1
        else f"{source_names[0]} (+{len(source_names) - 1} more)"
    )

    record = JobRecord(
        job_id=job_id,
        title=title,
        created_at=datetime.now(UTC).isoformat(),
        status="queued",
        progress=0,
        stage="queued",
        mode=mode,
        sensitivity=sensitivity,
        auto_dewarp=auto_dewarp,
        use_learned_profile=use_learned_profile,
        output_format=output_format,
        fit_a4=fit_a4,
        margin_mm=margin_mm,
        input_files=saved_inputs,
    )
    storage.save_job(record)
    enqueue_job(job_id, settings=settings)

    return JobCreateResponse(
        job_id=job_id,
        status="queued",
        page_count=len(saved_inputs),
    )


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> JobStatusResponse:
    """Return current processing status, progress percentage, stage, and artifact URLs."""
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return record.to_status_response(api_prefix=settings.api_prefix)


@router.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> Response:
    """Delete a persisted job record and its files from storage."""
    storage = JobStorage(settings)
    if not storage.delete_job(job_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/jobs/{job_id}/events")
async def stream_job_status_events(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    """Stream real-time job progress updates over Server-Sent Events (SSE)."""
    storage = JobStorage(settings)
    if storage.get_job(job_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return StreamingResponse(
        stream_job_events(job_id, settings=settings),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/jobs/{job_id}/cancel", response_model=JobStatusResponse)
def cancel_existing_job(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> JobStatusResponse:
    """Cancel a queued or in-progress job so pending pages are skipped immediately."""
    try:
        updated = cancel_job(job_id, settings=settings)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    return updated.to_status_response(api_prefix=settings.api_prefix)


@router.post(
    "/jobs/{job_id}/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobStatusResponse,
)
def retry_existing_job(
    job_id: str,
    settings: Settings = Depends(get_settings),
) -> JobStatusResponse:
    """Re-queue a failed or interrupted job using its persisted input files."""
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if record.status in ("queued", "processing"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is already queued or processing; cancel it first before retrying.",
        )
    try:
        requeued = retry_job(job_id, settings=settings)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return requeued.to_status_response(api_prefix=settings.api_prefix)


@router.post(
    "/jobs/{job_id}/reprocess",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobStatusResponse,
)
def reprocess_existing_job(
    job_id: str,
    payload: JobReprocessRequest,
    settings: Settings = Depends(get_settings),
) -> JobStatusResponse:
    """Re-apply sensitivity and/or output mode on a completed job without re-uploading.

    Reuses cached Stage 2 normalized pages and Stage 3 probability masks so only
    Stage 4 (mask dilation + LaMa inpainting) and Stage 5 (post-processing) re-run.
    """
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if record.status in ("queued", "processing"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is currently processing; wait for completion before reprocessing.",
        )

    if payload.page is not None and payload.page > len(record.input_files):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Page {payload.page} not found (job has {len(record.input_files)} pages).",
        )

    prev_sensitivity = record.sensitivity
    sensitivity_changed = (
        payload.sensitivity is not None and abs(payload.sensitivity - prev_sensitivity) > 1e-4
    )

    record.status = "processing"
    record.stage = "inpainting"
    record.progress = 58
    if payload.sensitivity is not None:
        record.sensitivity = payload.sensitivity
    if payload.mode is not None:
        record.mode = payload.mode
    if payload.output_format is not None:
        record.output_format = payload.output_format
    if payload.keep_regions is not None:
        merged_keep = dict(record.keep_regions)
        for k, vals in payload.keep_regions.items():
            merged_keep[int(k)] = [int(v) for v in vals]
        record.keep_regions = merged_keep
    elif sensitivity_changed:
        target_pages = (
            [payload.page] if payload.page is not None else list(range(1, len(record.input_files) + 1))
        )
        for p in target_pages:
            record.keep_regions.pop(p, None)
    record.error = None
    storage.save_job(record)

    target_pages = (
        [payload.page] if payload.page is not None else list(range(1, len(record.input_files) + 1))
    )
    should_learn = bool(
        payload.learn_feedback and payload.keep_regions is not None and not sensitivity_changed
    )
    can_fast_composite = (
        not sensitivity_changed
        and settings.queue_mode == "inline"
        and len(target_pages) <= 4
        and all(
            storage.resolve_output_file(job_id, f"page_{p}_full_inpainted.png") is not None
            and storage.resolve_output_file(job_id, f"page_{p}_region_labels.png") is not None
            for p in target_pages
        )
    )
    if can_fast_composite:
        from app.worker.tasks import reprocess_job

        updated_record = reprocess_job(
            job_id=job_id,
            sensitivity=payload.sensitivity,
            mode=payload.mode,
            output_format=payload.output_format,
            keep_regions=payload.keep_regions,
            page=payload.page,
            settings=settings,
            sensitivity_changed=False,
            learn_feedback=should_learn,
        )
        return updated_record.to_status_response(api_prefix=settings.api_prefix)

    enqueue_reprocess_job(
        job_id=job_id,
        sensitivity=payload.sensitivity,
        mode=payload.mode,
        output_format=payload.output_format,
        keep_regions=payload.keep_regions,
        page=payload.page,
        sensitivity_changed=sensitivity_changed,
        learn_feedback=should_learn,
        settings=settings,
    )
    return record.to_status_response(api_prefix=settings.api_prefix)


@router.get("/jobs/{job_id}/files/{filename}")
def get_job_artifact_file(
    job_id: str,
    filename: str,
    settings: Settings = Depends(get_settings),
) -> FileResponse:
    """Serve an individual generated PNG or PDF artifact for a job."""
    storage = JobStorage(settings)
    if filename == "cleaned_worksheet.pdf":
        record = storage.get_job(job_id)
        if record is not None:
            ensure_fresh_job_pdf(job_id, max(1, len(record.input_files)), storage)

    artifact_path = storage.resolve_output_file(job_id, filename)
    if artifact_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found")

    media_type = "application/pdf" if artifact_path.suffix.lower() == ".pdf" else "image/png"
    return FileResponse(path=artifact_path, media_type=media_type, filename=artifact_path.name)


@router.get("/jobs/{job_id}/result")
def download_job_result(
    job_id: str,
    format: Literal["png", "pdf"] | None = Query(default=None),
    page: int = Query(default=1, ge=1),
    fit_a4: bool = Query(default=False),
    margin_mm: float = Query(default=0.0, ge=0.0, le=50.0),
    quality: PdfQuality | None = Query(default=None),
    settings: Settings = Depends(get_settings),
) -> Response:
    """Download the final processed result (PNG page or multi-page A4 PDF)."""
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if record.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is not completed yet (status={record.status}).",
        )

    target_format = format or record.output_format
    pdf_quality: PdfQuality = quality or settings.default_pdf_quality

    if target_format == "pdf":
        if record.pdf_filename and margin_mm == 0.0 and pdf_quality == "lossless":
            ensure_fresh_job_pdf(job_id, max(1, len(record.input_files)), storage)
            pdf_path = storage.resolve_output_file(job_id, record.pdf_filename)
            if pdf_path is not None:
                return FileResponse(
                    path=pdf_path,
                    media_type="application/pdf",
                    filename=f"worksheet_{job_id[:8]}.pdf",
                )

        # Embed full native-resolution pages directly via img2pdf vector A4 layout (auto-oriented
        # portrait/landscape with exact millimeter margins) — never raster-resample or crush
        # landscape / high-DPI scans onto a fixed portrait bitmap!
        pages_bgr = []
        for idx in range(1, len(record.results) + 1):
            clean_path = storage.resolve_output_file(job_id, f"page_{idx}_clean.png")
            if clean_path is None:
                continue
            img = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
            if img is None:
                continue
            pages_bgr.append(img)

        if not pages_bgr:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No cleaned pages found")

        pdf_bytes = export_pdf_bytes(
            pages_bgr,
            margin_mm=margin_mm,
            auto_orient=True,
            quality=pdf_quality,
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="worksheet_{job_id[:8]}.pdf"'},
        )

    clean_path = storage.resolve_output_file(job_id, f"page_{page}_clean.png")
    if clean_path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Page {page} not found")

    if fit_a4:
        img = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Failed reading page"
            )
        a4_img = fit_to_a4_canvas(img, margin_mm=margin_mm, auto_orient=True)
        return Response(
            content=export_png_bytes(a4_img),
            media_type="image/png",
            headers={
                "Content-Disposition": f'attachment; filename="worksheet_{job_id[:8]}_p{page}_a4.png"'
            },
        )

    return FileResponse(
        path=clean_path,
        media_type="image/png",
        filename=f"worksheet_{job_id[:8]}_p{page}.png",
    )


@router.post("/export/a4")
async def export_touchup_a4(
    file: UploadFile = File(...),
    output_format: Literal["png", "pdf"] = Form(default="png"),
    margin_mm: float = Form(default=0.0, ge=0.0, le=50.0),
    pdf_quality: PdfQuality = Form(default="lossless"),
) -> Response:
    """Pack a manually touched-up canvas image onto an auto-oriented 300 DPI A4 PNG or native-res PDF."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty image upload")

    img_bgr = load_image_with_exif(data)

    if output_format == "pdf":
        # Preserve 100% of native canvas pixels inside an auto-oriented A4 PDF with exact margins
        pdf_bytes = export_pdf_bytes(
            [img_bgr],
            margin_mm=margin_mm,
            auto_orient=True,
            quality=pdf_quality,
        )
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="worksheet_a4.pdf"'},
        )

    a4_img = fit_to_a4_canvas(img_bgr, margin_mm=margin_mm, auto_orient=True)
    return Response(
        content=export_png_bytes(a4_img),
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="worksheet_a4.png"'},
    )


@router.post("/jobs/{job_id}/pages/{page}/touchup", response_model=JobStatusResponse)
async def save_page_touchup(
    job_id: str,
    page: int,
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> JobStatusResponse:
    """Persist manual canvas touch-ups for a single page so multi-page PDF export includes them."""
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if page < 1 or page > len(record.results):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Page {page} not found")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty touch-up image")

    img_bgr = load_image_with_exif(data)
    storage.save_output_bytes(job_id, f"page_{page}_clean.png", export_png_bytes(img_bgr))

    # Multi-page PDF is refreshed lazily on download via ensure_fresh_job_pdf()
    record.revision += 1
    storage.save_job(record)
    return record.to_status_response(api_prefix=settings.api_prefix)


@router.post(
    "/jobs/{job_id}/pages/{page}/propagate-keep",
    response_model=PropagateKeepResponse,
)
def propagate_page_keep_pattern(
    job_id: str,
    page: int,
    payload: PropagateKeepRequest,
    settings: Settings = Depends(get_settings),
) -> PropagateKeepResponse:
    """Learn KEEP/ERASE signatures from one page and instantly auto-keep matches on other pages."""
    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    if record.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job must be completed before propagating patterns (status={record.status}).",
        )
    if page < 1 or page > len(record.results):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Page {page} not found")

    try:
        updated_record, auto_kept_by_page, feedback_stats = propagate_keep_pattern(
            job_id=job_id,
            source_page=page,
            keep_ids=payload.keep_ids,
            include_global_profile=payload.include_global_profile,
            settings=settings,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return PropagateKeepResponse(
        job=updated_record.to_status_response(api_prefix=settings.api_prefix),
        auto_kept_by_page=auto_kept_by_page,
        total_auto_kept=sum(len(ids) for ids in auto_kept_by_page.values()),
        feedback=FeedbackStatsResponse(**feedback_stats),
    )
