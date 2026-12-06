"""Async job queue consumer (Redis BLPOP worker, Celery task, and inline dev executor)."""

from __future__ import annotations

import logging
import signal
import sys
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np
import redis
from celery import Celery

from app.config import Settings, get_settings
from app.pipeline.orchestrator import WorksheetPipeline
from app.pipeline.s1_dewarp import load_image_with_exif
from app.pipeline.s4_inpaint import (
    apply_keep_regions,
    extract_mask_regions,
    inpaint_worksheet,
    refine_mask,
)
from app.pipeline.s5_postprocess import export_pdf_bytes, export_png_bytes, postprocess_worksheet
from app.schemas import DetectedRegion, JobRecord, OutputFormat, OutputMode, PageResult
from app.storage import JobStorage

logger = logging.getLogger(__name__)

# Shared pipeline & inline thread pool for single-process development/testing
_INLINE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="worksheet-worker")
_SHARED_PIPELINE: WorksheetPipeline | None = None

# Optional Celery app for production Celery deployments
_default_settings = get_settings()
celery_app = Celery(
    "worksheet_clearer",
    broker=_default_settings.redis_url,
    backend=_default_settings.redis_url,
)


def get_shared_pipeline(settings: Settings) -> WorksheetPipeline:
    """Return a cached WorksheetPipeline instance so ONNX sessions stay warm across jobs."""
    global _SHARED_PIPELINE
    if _SHARED_PIPELINE is None or _SHARED_PIPELINE.settings != settings:
        _SHARED_PIPELINE = WorksheetPipeline(settings=settings)
    return _SHARED_PIPELINE


def _encode_u16_png(label_map: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", label_map.astype(np.uint16))
    if not ok:
        raise RuntimeError("Failed encoding 16-bit region label map")
    return buf.tobytes()


def process_job(
    job_id: str,
    settings: Settings | None = None,
    pipeline: WorksheetPipeline | None = None,
) -> JobRecord:
    """Execute the full 5-stage CV/ML pipeline for every page in a queued job."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    active_pipeline = pipeline or get_shared_pipeline(cfg)

    try:
        record.status = "processing"
        record.stage = "dewarping"
        record.progress = 5
        record.error = None
        record.results = []
        storage.save_job(record)

        total_pages = max(1, len(record.input_files))
        cleaned_pages_bgr = []

        for idx, input_filename in enumerate(record.input_files, start=1):
            input_path = storage.inputs_dir(job_id) / input_filename
            image_bgr = load_image_with_exif(input_path)

            base_pct = int(((idx - 1) / total_pages) * 90)
            span_pct = max(1, int(90 / total_pages))

            def _on_progress(
                stage_name: str,
                stage_pct: int,
                _base: int = base_pct,
                _span: int = span_pct,
            ) -> None:
                record.stage = stage_name
                record.progress = min(98, _base + int(_span * (stage_pct / 100.0)))
                storage.save_job(record)

            page_result = active_pipeline.process_page(
                image_bgr=image_bgr,
                mode=record.mode,
                sensitivity=record.sensitivity,
                auto_dewarp=record.auto_dewarp,
                fit_a4=record.fit_a4,
                margin_mm=record.margin_mm,
                progress_callback=_on_progress,
            )

            orig_name = f"page_{idx}_orig.png"
            mask_name = f"page_{idx}_mask.png"
            clean_name = f"page_{idx}_clean.png"
            norm_name = f"page_{idx}_norm.png"
            prob_name = f"page_{idx}_prob.png"
            printed_name = f"page_{idx}_printed.png"
            labels_name = f"page_{idx}_region_labels.png"

            region_dicts, label_map = extract_mask_regions(page_result.dilated_mask)
            regions = [DetectedRegion.model_validate(item) for item in region_dicts]

            storage.save_output_bytes(job_id, orig_name, export_png_bytes(page_result.dewarped_bgr))
            storage.save_output_bytes(job_id, mask_name, export_png_bytes(page_result.dilated_mask))
            storage.save_output_bytes(job_id, clean_name, export_png_bytes(page_result.cleaned_bgr))
            storage.save_output_bytes(job_id, norm_name, export_png_bytes(page_result.normalized_bgr))
            storage.save_output_bytes(job_id, prob_name, export_png_bytes(page_result.prob_mask))
            storage.save_output_bytes(job_id, labels_name, _encode_u16_png(label_map))
            if page_result.printed_mask is not None:
                storage.save_output_bytes(
                    job_id, printed_name, export_png_bytes(page_result.printed_mask)
                )

            cleaned_pages_bgr.append(page_result.cleaned_bgr)
            h, w = page_result.dewarped_bgr.shape[:2]

            record.results.append(
                PageResult(
                    page=idx,
                    original_url=f"{cfg.api_prefix}/jobs/{job_id}/files/{orig_name}",
                    mask_url=f"{cfg.api_prefix}/jobs/{job_id}/files/{mask_name}",
                    cleaned_url=f"{cfg.api_prefix}/jobs/{job_id}/files/{clean_name}",
                    image_width=w,
                    image_height=h,
                    regions=regions,
                )
            )
            storage.save_job(record)

        if record.output_format == "pdf" and cleaned_pages_bgr:
            record.stage = "exporting_pdf"
            record.progress = 98
            storage.save_job(record)

            pdf_name = "cleaned_worksheet.pdf"
            pdf_bytes = export_pdf_bytes(cleaned_pages_bgr)
            storage.save_output_bytes(job_id, pdf_name, pdf_bytes)
            record.pdf_filename = pdf_name

        record.status = "completed"
        record.stage = "completed"
        record.progress = 100
        storage.save_job(record)
        return record

    except Exception as exc:
        logger.exception("Failed processing job %s", job_id)
        record.status = "failed"
        record.stage = "failed"
        record.error = str(exc)
        storage.save_job(record)
        return record


def reprocess_job(
    job_id: str,
    sensitivity: float | None = None,
    mode: OutputMode | None = None,
    output_format: OutputFormat | None = None,
    keep_regions: dict[int, list[int]] | None = None,
    settings: Settings | None = None,
    pipeline: WorksheetPipeline | None = None,
) -> JobRecord:
    """Fast post-upload re-tuning: reuses cached Stage 2 & 3 outputs and re-runs Stages 4 & 5.

    Supports adjusting sensitivity, output mode, AND per-section Keep/Erase selections.
    """
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    prev_sensitivity = record.sensitivity
    sensitivity_changed = sensitivity is not None and abs(sensitivity - prev_sensitivity) > 1e-4

    if sensitivity is not None:
        record.sensitivity = sensitivity
    if mode is not None:
        record.mode = mode
    if output_format is not None:
        record.output_format = output_format
    if keep_regions is not None:
        record.keep_regions = {int(k): [int(v) for v in vals] for k, vals in keep_regions.items()}
    elif sensitivity_changed:
        # Region IDs are recomputed when sensitivity changes
        record.keep_regions = {}
    record.error = None

    total_pages = max(1, len(record.input_files))
    cached_pairs = []
    for idx in range(1, total_pages + 1):
        norm_path = storage.resolve_output_file(job_id, f"page_{idx}_norm.png")
        prob_path = storage.resolve_output_file(job_id, f"page_{idx}_prob.png")
        if norm_path is None or prob_path is None:
            cached_pairs = []
            break
        printed_path = storage.resolve_output_file(job_id, f"page_{idx}_printed.png")
        labels_path = storage.resolve_output_file(job_id, f"page_{idx}_region_labels.png")
        cached_pairs.append((idx, norm_path, prob_path, printed_path, labels_path))

    if not cached_pairs:
        record.revision += 1
        storage.save_job(record)
        return process_job(job_id, settings=cfg, pipeline=pipeline)

    active_pipeline = pipeline or get_shared_pipeline(cfg)

    try:
        record.status = "processing"
        record.stage = "inpainting"
        record.progress = 60
        storage.save_job(record)

        cleaned_pages_bgr = []
        updated_results: list[PageResult] = []

        for idx, norm_path, prob_path, printed_path, labels_path in cached_pairs:
            norm_bgr = cv2.imread(str(norm_path), cv2.IMREAD_COLOR)
            prob_mask = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE)
            if norm_bgr is None or prob_mask is None:
                raise RuntimeError(f"Failed loading cached intermediates for page {idx}")

            printed_mask = (
                cv2.imread(str(printed_path), cv2.IMREAD_GRAYSCALE) if printed_path is not None else None
            )

            keep_ids_for_page = set(record.keep_regions.get(idx, []))

            # Reuse existing region label map if sensitivity did not change; otherwise rebuild it
            label_map: np.ndarray | None = None
            if not sensitivity_changed and labels_path is not None:
                loaded_labels = cv2.imread(str(labels_path), cv2.IMREAD_UNCHANGED)
                if loaded_labels is not None and loaded_labels.shape == prob_mask.shape:
                    label_map = loaded_labels.astype(np.uint16)

            if label_map is not None:
                full_dilated_mask = (label_map > 0).astype(np.uint8) * 255
                # Refresh actions on existing regions cleanly
                existing_page = next((r for r in record.results if r.page == idx), None)
                if existing_page and existing_page.regions:
                    regions = [
                        DetectedRegion(
                            id=r.id,
                            x=r.x,
                            y=r.y,
                            width=r.width,
                            height=r.height,
                            area=r.area,
                            action="keep" if r.id in keep_ids_for_page else "erase",
                        )
                        for r in existing_page.regions
                    ]
                else:
                    region_dicts, label_map = extract_mask_regions(
                        full_dilated_mask, keep_ids=keep_ids_for_page
                    )
                    regions = [DetectedRegion.model_validate(item) for item in region_dicts]
            else:
                full_dilated_mask = refine_mask(
                    prob_mask,
                    threshold=record.sensitivity,
                    dilation_iterations=cfg.dilation_iterations,
                    image_bgr=norm_bgr,
                    printed_mask=printed_mask,
                )
                region_dicts, label_map = extract_mask_regions(
                    full_dilated_mask, keep_ids=keep_ids_for_page
                )
                regions = [DetectedRegion.model_validate(item) for item in region_dicts]
                storage.save_output_bytes(
                    job_id, f"page_{idx}_region_labels.png", _encode_u16_png(label_map)
                )

            effective_mask = apply_keep_regions(full_dilated_mask, label_map, keep_ids_for_page)

            record.stage = "inpainting"
            record.progress = min(90, 60 + int(((idx - 1) / total_pages) * 30))
            storage.save_job(record)

            inpainted, _ = inpaint_worksheet(
                norm_bgr,
                effective_mask,
                threshold=record.sensitivity,
                dilation_iterations=cfg.dilation_iterations,
                backend=active_pipeline.inpaint_backend,
                mask_is_binary=True,
            )

            record.stage = "postprocessing"
            record.progress = min(96, 60 + int((idx / total_pages) * 34))
            storage.save_job(record)

            cleaned = postprocess_worksheet(
                inpainted,
                mode=record.mode,
                fit_a4=record.fit_a4,
                margin_mm=record.margin_mm,
            )

            storage.save_output_bytes(job_id, f"page_{idx}_mask.png", export_png_bytes(effective_mask))
            storage.save_output_bytes(job_id, f"page_{idx}_clean.png", export_png_bytes(cleaned))
            cleaned_pages_bgr.append(cleaned)

            h, w = norm_bgr.shape[:2]
            updated_results.append(
                PageResult(
                    page=idx,
                    original_url=f"{cfg.api_prefix}/jobs/{job_id}/files/page_{idx}_orig.png",
                    mask_url=f"{cfg.api_prefix}/jobs/{job_id}/files/page_{idx}_mask.png",
                    cleaned_url=f"{cfg.api_prefix}/jobs/{job_id}/files/page_{idx}_clean.png",
                    image_width=w,
                    image_height=h,
                    regions=regions,
                )
            )

        record.results = updated_results

        if record.output_format == "pdf" and cleaned_pages_bgr:
            record.stage = "exporting_pdf"
            record.progress = 98
            storage.save_job(record)
            pdf_name = "cleaned_worksheet.pdf"
            storage.save_output_bytes(job_id, pdf_name, export_pdf_bytes(cleaned_pages_bgr))
            record.pdf_filename = pdf_name

        record.revision += 1
        record.status = "completed"
        record.stage = "completed"
        record.progress = 100
        storage.save_job(record)
        return record

    except Exception as exc:
        logger.exception("Failed reprocessing job %s", job_id)
        record.status = "failed"
        record.stage = "failed"
        record.error = str(exc)
        storage.save_job(record)
        return record


@celery_app.task(name="worksheet.process_job")
def process_worksheet_job_celery(job_id: str) -> dict:
    """Celery task wrapper for distributed worker deployments."""
    rec = process_job(job_id)
    return rec.model_dump()


def enqueue_job(job_id: str, settings: Settings | None = None) -> Future | None:
    """Push a job onto Redis (when queue_mode=='redis') or run in the inline background pool."""
    cfg = settings or get_settings()
    if cfg.queue_mode == "redis":
        client = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
        client.rpush(cfg.redis_queue_key, job_id)
        return None
    return _INLINE_EXECUTOR.submit(process_job, job_id, cfg)


def enqueue_reprocess_job(
    job_id: str,
    sensitivity: float | None = None,
    mode: OutputMode | None = None,
    output_format: OutputFormat | None = None,
    keep_regions: dict[int, list[int]] | None = None,
    settings: Settings | None = None,
) -> Future:
    """Run fast Stage 4+5 reprocessing asynchronously on the background executor."""
    cfg = settings or get_settings()
    return _INLINE_EXECUTOR.submit(
        reprocess_job, job_id, sensitivity, mode, output_format, keep_regions, cfg
    )


def run_redis_worker_loop(
    settings: Settings | None = None,
    poll_timeout: int = 2,
    max_jobs: int | None = None,
) -> int:
    """Consume job IDs from Redis queue using BLPOP and process them sequentially."""
    cfg = settings or get_settings()
    client = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
    pipeline = get_shared_pipeline(cfg)

    running = True

    def _stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    if max_jobs is None:
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)

    processed = 0
    logger.info("Worker listening on Redis queue %s (%s)", cfg.redis_queue_key, cfg.redis_url)

    while running:
        item = client.blpop(cfg.redis_queue_key, timeout=poll_timeout)
        if item is None:
            if max_jobs is not None:
                break
            continue
        _, job_id = item
        logger.info("Processing job %s from Redis queue", job_id)
        process_job(job_id, settings=cfg, pipeline=pipeline)
        processed += 1
        if max_jobs is not None and processed >= max_jobs:
            break

    return processed


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    sys.exit(0 if run_redis_worker_loop() >= 0 else 1)
