"""Async job queue consumer with in-process multi-page parallelism and Redis page fan-out/fan-in."""

from __future__ import annotations

import json
import logging
import signal
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import redis
from celery import Celery

from app.config import Settings, get_settings
from app.pipeline.feedback import (
    FeedbackProfileStore,
    extract_region_features,
    predict_auto_keep_regions,
)
from app.pipeline.orchestrator import ProgressCallback, WorksheetPipeline
from app.pipeline.s1_dewarp import load_image_with_exif
from app.pipeline.s4_inpaint import (
    apply_keep_regions,
    composite_keep_regions,
    extract_mask_regions,
    inpaint_worksheet,
    refine_mask_detailed,
)
from app.pipeline.s5_postprocess import export_pdf_bytes, export_png_bytes, postprocess_worksheet
from app.schemas import DetectedRegion, JobRecord, OutputFormat, OutputMode, PageResult
from app.storage import JobStorage

logger = logging.getLogger(__name__)

# Shared pipeline & inline thread pool for single-process development/testing
_INLINE_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="worksheet-job")
_SHARED_PIPELINE: WorksheetPipeline | None = None
_PIPELINE_LOCK = threading.Lock()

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
    with _PIPELINE_LOCK:
        if _SHARED_PIPELINE is None or _SHARED_PIPELINE.settings != settings:
            _SHARED_PIPELINE = WorksheetPipeline(settings=settings)
        return _SHARED_PIPELINE


def _encode_u16_png(label_map: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", label_map.astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("Failed encoding 16-bit region label map")
    return buf.tobytes()


def _build_job_pdf(job_id: str, total_pages: int, storage: JobStorage) -> str | None:
    """Assemble page_1_clean.png..page_N_clean.png into a single multi-page A4 PDF."""
    cleaned_pages_bgr = []
    for idx in range(1, total_pages + 1):
        clean_path = storage.resolve_output_file(job_id, f"page_{idx}_clean.png")
        if clean_path is None:
            continue
        img = cv2.imread(str(clean_path), cv2.IMREAD_COLOR)
        if img is not None:
            cleaned_pages_bgr.append(img)

    if not cleaned_pages_bgr:
        return None
    pdf_name = "cleaned_worksheet.pdf"
    storage.save_output_bytes(
        job_id,
        pdf_name,
        export_pdf_bytes(cleaned_pages_bgr, auto_orient=True),
    )
    return pdf_name


def ensure_fresh_job_pdf(job_id: str, total_pages: int, storage: JobStorage) -> str | None:
    """Return path filename to an up-to-date cleaned_worksheet.pdf, rebuilding lazily if stale."""
    pdf_name = "cleaned_worksheet.pdf"
    pdf_path = storage.resolve_output_file(job_id, pdf_name)
    needs_rebuild = pdf_path is None
    if pdf_path is not None:
        pdf_mtime = pdf_path.stat().st_mtime
        for idx in range(1, total_pages + 1):
            clean_path = storage.resolve_output_file(job_id, f"page_{idx}_clean.png")
            if clean_path is not None and clean_path.stat().st_mtime > pdf_mtime:
                needs_rebuild = True
                break
    if needs_rebuild:
        return _build_job_pdf(job_id, total_pages, storage)
    return pdf_name


def process_single_page(
    job_id: str,
    page_index: int,
    record: JobRecord,
    settings: Settings,
    pipeline: WorksheetPipeline,
    progress_callback: ProgressCallback | None = None,
) -> PageResult:
    """Run all 5 pipeline stages on a single 1-indexed page and persist its artifacts."""
    storage = JobStorage(settings)
    input_filename = record.input_files[page_index - 1]
    input_path = storage.inputs_dir(job_id) / input_filename
    image_bgr = load_image_with_exif(input_path)

    page_result = pipeline.process_page(
        image_bgr=image_bgr,
        mode=record.mode,
        sensitivity=record.sensitivity,
        auto_dewarp=record.auto_dewarp,
        fit_a4=record.fit_a4,
        margin_mm=record.margin_mm,
        progress_callback=progress_callback,
    )

    orig_name = f"page_{page_index}_orig.png"
    mask_name = f"page_{page_index}_mask.png"
    clean_name = f"page_{page_index}_clean.png"
    norm_name = f"page_{page_index}_norm.png"
    prob_name = f"page_{page_index}_prob.png"
    printed_name = f"page_{page_index}_printed.png"
    labels_name = f"page_{page_index}_region_labels.png"
    full_inpainted_name = f"page_{page_index}_full_inpainted.png"

    region_dicts, label_map = extract_mask_regions(
        page_result.dilated_mask,
        barrier_mask=page_result.box_borders,
    )
    regions = [DetectedRegion.model_validate(item) for item in region_dicts]

    effective_mask = page_result.dilated_mask
    cleaned_bgr = page_result.cleaned_bgr

    # Apply learned Keep/Erase profile automatically if enabled and populated
    if record.use_learned_profile and regions:
        profile_store = FeedbackProfileStore(
            settings.storage_dir, db_path=settings.resolve_database_path()
        )
        descriptors = extract_region_features(
            page_result.normalized_bgr,
            page_result.prob_mask,
            label_map,
            regions,
            printed_mask=page_result.printed_mask,
            color_ctx=page_result.color_ctx,
        )
        auto_keep_ids = set(profile_store.predict_auto_keep(descriptors))
        if auto_keep_ids:
            regions = [
                r.model_copy(update={"action": "keep", "auto_kept": True})
                if r.id in auto_keep_ids
                else r
                for r in regions
            ]
            effective_mask = apply_keep_regions(page_result.dilated_mask, label_map, auto_keep_ids)
            inpainted_kept = composite_keep_regions(
                page_result.normalized_bgr,
                page_result.inpainted_bgr,
                label_map,
                auto_keep_ids,
            )
            cleaned_bgr = postprocess_worksheet(
                inpainted_kept,
                mode=record.mode,
                fit_a4=record.fit_a4,
                margin_mm=record.margin_mm,
            )

    # User-facing artifacts keep balanced compression=3; internal Stage 2-4 caches use fast compression=1
    storage.save_output_bytes(job_id, orig_name, export_png_bytes(page_result.dewarped_bgr))
    storage.save_output_bytes(job_id, mask_name, export_png_bytes(effective_mask))
    storage.save_output_bytes(job_id, clean_name, export_png_bytes(cleaned_bgr))
    storage.save_output_bytes(
        job_id, norm_name, export_png_bytes(page_result.normalized_bgr, compression=1)
    )
    storage.save_output_bytes(job_id, prob_name, export_png_bytes(page_result.prob_mask, compression=1))
    storage.save_output_bytes(job_id, labels_name, _encode_u16_png(label_map))
    storage.save_output_bytes(
        job_id, full_inpainted_name, export_png_bytes(page_result.inpainted_bgr, compression=1)
    )
    if page_result.printed_mask is not None:
        storage.save_output_bytes(
            job_id, printed_name, export_png_bytes(page_result.printed_mask, compression=1)
        )

    h, w = page_result.dewarped_bgr.shape[:2]
    return PageResult(
        page=page_index,
        original_url=f"{settings.api_prefix}/jobs/{job_id}/files/{orig_name}",
        mask_url=f"{settings.api_prefix}/jobs/{job_id}/files/{mask_name}",
        cleaned_url=f"{settings.api_prefix}/jobs/{job_id}/files/{clean_name}",
        image_width=w,
        image_height=h,
        regions=regions,
    )


def reprocess_single_page(
    job_id: str,
    page_index: int,
    record: JobRecord,
    sensitivity_changed: bool,
    settings: Settings,
    pipeline: WorksheetPipeline,
    learn_feedback: bool = False,
) -> PageResult:
    """Re-run Stages 4 & 5 on a single 1-indexed page using cached Stage 2 & 3 intermediates.

    When only region Keep/Erase selections or output mode change (``not sensitivity_changed``),
    reuses the cached ``page_{i}_full_inpainted.png`` via instant compositing instead of
    re-running LaMa ONNX inference.
    """
    storage = JobStorage(settings)
    norm_path = storage.resolve_output_file(job_id, f"page_{page_index}_norm.png")
    prob_path = storage.resolve_output_file(job_id, f"page_{page_index}_prob.png")
    if norm_path is None or prob_path is None:
        return process_single_page(job_id, page_index, record, settings, pipeline)

    norm_bgr = cv2.imread(str(norm_path), cv2.IMREAD_COLOR)
    prob_mask = cv2.imread(str(prob_path), cv2.IMREAD_GRAYSCALE)
    if norm_bgr is None or prob_mask is None:
        return process_single_page(job_id, page_index, record, settings, pipeline)

    printed_path = storage.resolve_output_file(job_id, f"page_{page_index}_printed.png")
    printed_mask = (
        cv2.imread(str(printed_path), cv2.IMREAD_GRAYSCALE) if printed_path is not None else None
    )
    labels_path = storage.resolve_output_file(job_id, f"page_{page_index}_region_labels.png")
    full_inpainted_name = f"page_{page_index}_full_inpainted.png"
    full_inpainted_path = storage.resolve_output_file(job_id, full_inpainted_name)

    keep_ids_for_page = set(record.keep_regions.get(page_index, []))
    existing_page = next((r for r in record.results if r.page == page_index), None)
    had_auto_kept = bool(existing_page and any(r.auto_kept for r in existing_page.regions))

    label_map: np.ndarray | None = None
    if not sensitivity_changed and labels_path is not None:
        loaded_labels = cv2.imread(str(labels_path), cv2.IMREAD_UNCHANGED)
        if loaded_labels is not None and loaded_labels.shape == prob_mask.shape:
            label_map = loaded_labels.astype(np.uint16)

    if label_map is not None:
        full_dilated_mask = (label_map > 0).astype(np.uint8) * 255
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
                    auto_kept=False if learn_feedback else (r.auto_kept and r.id in keep_ids_for_page),
                )
                for r in existing_page.regions
            ]
        else:
            region_dicts, label_map = extract_mask_regions(full_dilated_mask, keep_ids=keep_ids_for_page)
            regions = [DetectedRegion.model_validate(item) for item in region_dicts]
    else:
        full_dilated_mask, box_borders = refine_mask_detailed(
            prob_mask,
            threshold=record.sensitivity,
            dilation_iterations=settings.dilation_iterations,
            image_bgr=norm_bgr,
            printed_mask=printed_mask,
        )
        region_dicts, label_map = extract_mask_regions(
            full_dilated_mask,
            keep_ids=keep_ids_for_page,
            barrier_mask=box_borders,
        )
        regions = [DetectedRegion.model_validate(item) for item in region_dicts]
        storage.save_output_bytes(
            job_id, f"page_{page_index}_region_labels.png", _encode_u16_png(label_map)
        )

    # Record selective Keep/Erase choices into persistent feedback profile
    # (Skip degenerate "Keep All" so keeping everything on a page never poisons future pages.)
    if learn_feedback and not sensitivity_changed and regions:
        selective_keep = 0 < len(keep_ids_for_page) < len(regions)
        corrected_auto_keep = len(keep_ids_for_page) == 0 and had_auto_kept
        if selective_keep or corrected_auto_keep:
            descriptors = extract_region_features(
                norm_bgr,
                prob_mask,
                label_map,
                regions,
                printed_mask=printed_mask,
            )
            FeedbackProfileStore(
                settings.storage_dir, db_path=settings.resolve_database_path()
            ).record_page_feedback(
                job_id=job_id,
                page=page_index,
                descriptors=descriptors,
                keep_ids=keep_ids_for_page,
            )

    effective_mask = apply_keep_regions(full_dilated_mask, label_map, keep_ids_for_page)

    # Fast path: when sensitivity did not change and cached full_inpainted image is present,
    # composite kept regions back from norm_bgr in ~40ms without re-running LaMa ONNX!
    full_inpainted_bgr: np.ndarray | None = None
    if not sensitivity_changed and full_inpainted_path is not None:
        loaded_inp = cv2.imread(str(full_inpainted_path), cv2.IMREAD_COLOR)
        if loaded_inp is not None and loaded_inp.shape == norm_bgr.shape:
            full_inpainted_bgr = loaded_inp

    if full_inpainted_bgr is not None:
        inpainted = composite_keep_regions(norm_bgr, full_inpainted_bgr, label_map, keep_ids_for_page)
    else:
        # Compute full inpainting (all regions erased) and cache it so future Keep/Erase toggles
        # and Color/B&W switches on this sensitivity are instant.
        full_inpainted_bgr, _ = inpaint_worksheet(
            norm_bgr,
            full_dilated_mask,
            threshold=record.sensitivity,
            dilation_iterations=settings.dilation_iterations,
            backend=pipeline.inpaint_backend,
            mask_is_binary=True,
        )
        storage.save_output_bytes(
            job_id, full_inpainted_name, export_png_bytes(full_inpainted_bgr, compression=1)
        )
        inpainted = composite_keep_regions(norm_bgr, full_inpainted_bgr, label_map, keep_ids_for_page)

    cleaned = postprocess_worksheet(
        inpainted,
        mode=record.mode,
        fit_a4=record.fit_a4,
        margin_mm=record.margin_mm,
    )

    storage.save_output_bytes(job_id, f"page_{page_index}_mask.png", export_png_bytes(effective_mask))
    storage.save_output_bytes(job_id, f"page_{page_index}_clean.png", export_png_bytes(cleaned))

    h, w = norm_bgr.shape[:2]
    return PageResult(
        page=page_index,
        original_url=f"{settings.api_prefix}/jobs/{job_id}/files/page_{page_index}_orig.png",
        mask_url=f"{settings.api_prefix}/jobs/{job_id}/files/page_{page_index}_mask.png",
        cleaned_url=f"{settings.api_prefix}/jobs/{job_id}/files/page_{page_index}_clean.png",
        image_width=w,
        image_height=h,
        regions=regions,
    )


def process_job(
    job_id: str,
    settings: Settings | None = None,
    pipeline: WorksheetPipeline | None = None,
) -> JobRecord:
    """Execute the 5-stage pipeline for all pages of a job (with in-process page parallelism)."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    active_pipeline = pipeline or get_shared_pipeline(cfg)

    def _is_cancelled() -> bool:
        latest = storage.get_job(job_id)
        return latest is None or latest.stage == "cancelled" or latest.status == "failed"

    try:
        if _is_cancelled():
            return storage.get_job(job_id) or record
        record.status = "processing"
        record.stage = "dewarping"
        record.progress = 5
        record.error = None
        record.results = []
        storage.save_job(record)

        total_pages = max(1, len(record.input_files))
        max_workers = min(cfg.page_concurrency, total_pages)
        results_by_page: dict[int, PageResult] = {}

        if max_workers <= 1:
            for idx in range(1, total_pages + 1):
                if _is_cancelled():
                    return storage.get_job(job_id) or record
                base_pct = int(((idx - 1) / total_pages) * 90)
                span_pct = max(1, int(90 / total_pages))

                def _on_progress(
                    stage_name: str,
                    stage_pct: int,
                    _base: int = base_pct,
                    _span: int = span_pct,
                ) -> None:
                    if _is_cancelled():
                        return
                    record.stage = stage_name
                    record.progress = min(98, _base + int(_span * (stage_pct / 100.0)))
                    storage.save_job(record)

                page_res = process_single_page(
                    job_id, idx, record, cfg, active_pipeline, progress_callback=_on_progress
                )
                if _is_cancelled():
                    return storage.get_job(job_id) or record
                results_by_page[idx] = page_res
                auto_kept = [r.id for r in page_res.regions if r.action == "keep"]
                if auto_kept:
                    record.keep_regions[idx] = auto_kept
                record.results = [results_by_page[p] for p in sorted(results_by_page)]
                storage.save_job(record)
        else:
            # In-process multi-page parallelism sharing one ONNX session in memory
            # Warm backends once on the main thread before fanning out
            _ = active_pipeline.segment_backend
            _ = active_pipeline.inpaint_backend

            state_lock = threading.Lock()
            completed_pages = 0

            def _run_page(page_idx: int) -> PageResult:
                return process_single_page(job_id, page_idx, record, cfg, active_pipeline)

            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="worksheet-page"
            ) as pool:
                futures = {pool.submit(_run_page, idx): idx for idx in range(1, total_pages + 1)}
                for fut in as_completed(futures):
                    page_res = fut.result()
                    if _is_cancelled():
                        return storage.get_job(job_id) or record
                    with state_lock:
                        results_by_page[page_res.page] = page_res
                        auto_kept = [r.id for r in page_res.regions if r.action == "keep"]
                        if auto_kept:
                            record.keep_regions[page_res.page] = auto_kept
                        completed_pages += 1
                        record.stage = (
                            "inpainting" if completed_pages < total_pages else "postprocessing"
                        )
                        record.progress = min(96, 5 + int((completed_pages / total_pages) * 90))
                        record.results = [results_by_page[p] for p in sorted(results_by_page)]
                        storage.save_job(record)

        if _is_cancelled():
            return storage.get_job(job_id) or record

        if record.output_format == "pdf":
            record.stage = "exporting_pdf"
            record.progress = 98
            storage.save_job(record)
            record.pdf_filename = _build_job_pdf(job_id, total_pages, storage)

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
    page: int | None = None,
    settings: Settings | None = None,
    pipeline: WorksheetPipeline | None = None,
    sensitivity_changed: bool | None = None,
    learn_feedback: bool = False,
) -> JobRecord:
    """Fast post-upload re-tuning for a single page or all pages (parallel in inline mode)."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    prev_sensitivity = record.sensitivity
    if sensitivity_changed is None:
        sensitivity_changed = sensitivity is not None and abs(sensitivity - prev_sensitivity) > 1e-4

    if sensitivity is not None:
        record.sensitivity = sensitivity
    if mode is not None:
        record.mode = mode
    if output_format is not None:
        record.output_format = output_format

    total_pages = max(1, len(record.input_files))
    target_pages = [page] if page is not None else list(range(1, total_pages + 1))

    if keep_regions is not None:
        merged_keep = dict(record.keep_regions)
        for k, vals in keep_regions.items():
            merged_keep[int(k)] = [int(v) for v in vals]
        record.keep_regions = merged_keep
    elif sensitivity_changed:
        for p in target_pages:
            record.keep_regions.pop(p, None)

    record.error = None
    active_pipeline = pipeline or get_shared_pipeline(cfg)

    try:
        record.status = "processing"
        record.stage = "inpainting"
        record.progress = 60
        storage.save_job(record)

        results_by_page: dict[int, PageResult] = {r.page: r for r in record.results}
        max_workers = min(cfg.page_concurrency, len(target_pages))

        if max_workers <= 1:
            for done_idx, p in enumerate(target_pages, start=1):
                res = reprocess_single_page(
                    job_id,
                    p,
                    record,
                    sensitivity_changed,
                    cfg,
                    active_pipeline,
                    learn_feedback=learn_feedback,
                )
                results_by_page[p] = res
                record.progress = min(96, 60 + int((done_idx / len(target_pages)) * 34))
                record.results = [results_by_page[k] for k in sorted(results_by_page)]
                storage.save_job(record)
        else:
            if sensitivity_changed:
                _ = active_pipeline.inpaint_backend
            state_lock = threading.Lock()
            done_count = 0

            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="worksheet-reproc"
            ) as pool:
                futures = {
                    pool.submit(
                        reprocess_single_page,
                        job_id,
                        p,
                        record,
                        sensitivity_changed,
                        cfg,
                        active_pipeline,
                        learn_feedback,
                    ): p
                    for p in target_pages
                }
                for fut in as_completed(futures):
                    res = fut.result()
                    with state_lock:
                        results_by_page[res.page] = res
                        done_count += 1
                        record.progress = min(96, 60 + int((done_count / len(target_pages)) * 34))
                        record.results = [results_by_page[k] for k in sorted(results_by_page)]
                        storage.save_job(record)

        if record.output_format == "pdf":
            # PDF is refreshed lazily on download via ensure_fresh_job_pdf() so re-applying
            # region Keep/Erase selections on a multi-page PDF stays instant.
            record.pdf_filename = "cleaned_worksheet.pdf"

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


def propagate_keep_pattern(
    job_id: str,
    source_page: int,
    keep_ids: list[int] | None = None,
    include_global_profile: bool = False,
    settings: Settings | None = None,
    pipeline: WorksheetPipeline | None = None,
) -> tuple[JobRecord, dict[int, list[int]], dict[str, object]]:
    """Learn KEEP/ERASE signatures from ``source_page`` and auto-keep matches on all other pages.

    Runs via instant cached compositing (~40ms/page) without re-running LaMa ONNX inpainting.
    """
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    source_res = next((r for r in record.results if r.page == source_page), None)
    if source_res is None:
        raise ValueError(f"Page {source_page} not found in job {job_id}")

    src_keep_set = (
        {int(v) for v in keep_ids}
        if keep_ids is not None
        else set(record.keep_regions.get(source_page, []))
    )

    def _load_page_inputs(
        p: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray] | None:
        norm_p = storage.resolve_output_file(job_id, f"page_{p}_norm.png")
        prob_p = storage.resolve_output_file(job_id, f"page_{p}_prob.png")
        lbl_p = storage.resolve_output_file(job_id, f"page_{p}_region_labels.png")
        if norm_p is None or prob_p is None or lbl_p is None:
            return None
        n_bgr = cv2.imread(str(norm_p), cv2.IMREAD_COLOR)
        p_msk = cv2.imread(str(prob_p), cv2.IMREAD_GRAYSCALE)
        l_map = cv2.imread(str(lbl_p), cv2.IMREAD_UNCHANGED)
        if n_bgr is None or p_msk is None or l_map is None:
            return None
        prt_p = storage.resolve_output_file(job_id, f"page_{p}_printed.png")
        prt_msk = cv2.imread(str(prt_p), cv2.IMREAD_GRAYSCALE) if prt_p is not None else None
        return n_bgr, p_msk, prt_msk, l_map.astype(np.uint16)

    src_loaded = _load_page_inputs(source_page)
    if src_loaded is None:
        raise RuntimeError(f"Cached intermediates missing for page {source_page}")

    src_norm, src_prob, src_prt, src_labels = src_loaded
    src_desc = extract_region_features(
        src_norm, src_prob, src_labels, source_res.regions, printed_mask=src_prt
    )

    # First apply source_page's selection and record into global feedback store
    merged_keep = dict(record.keep_regions)
    merged_keep[source_page] = sorted(src_keep_set)
    record.keep_regions = merged_keep

    profile_store = FeedbackProfileStore(cfg.storage_dir, db_path=cfg.resolve_database_path())
    if 0 < len(src_keep_set) < len(source_res.regions):
        feedback_stats = profile_store.record_page_feedback(
            job_id=job_id,
            page=source_page,
            descriptors=src_desc,
            keep_ids=src_keep_set,
        )
    else:
        feedback_stats = profile_store.stats()

    keep_samples = [
        {"features": d["features"], "cx": d["cx"], "cy": d["cy"]}
        for rid, d in src_desc.items()
        if rid in src_keep_set
    ]
    erase_samples = [
        {"features": d["features"], "cx": d["cx"], "cy": d["cy"]}
        for rid, d in src_desc.items()
        if rid not in src_keep_set
    ]
    if include_global_profile:
        global_data = profile_store.load()
        keep_samples = list(keep_samples) + list(global_data["keep_samples"])
        erase_samples = list(erase_samples) + list(global_data["erase_samples"])

    active_pipeline = pipeline or get_shared_pipeline(cfg)
    results_by_page: dict[int, PageResult] = {r.page: r for r in record.results}

    # Re-composite source page with its updated keep set
    results_by_page[source_page] = reprocess_single_page(
        job_id,
        source_page,
        record,
        sensitivity_changed=False,
        settings=cfg,
        pipeline=active_pipeline,
        learn_feedback=False,
    )

    auto_kept_by_page: dict[int, list[int]] = {}
    if keep_samples:
        for page_res in record.results:
            p = page_res.page
            if p == source_page or not page_res.regions:
                continue
            loaded = _load_page_inputs(p)
            if loaded is None:
                continue
            p_norm, p_prob, p_prt, p_labels = loaded
            p_desc = extract_region_features(
                p_norm, p_prob, p_labels, page_res.regions, printed_mask=p_prt
            )
            matched = predict_auto_keep_regions(
                candidate_descriptors=p_desc,
                keep_samples=keep_samples,
                erase_samples=erase_samples,
            )
            if not matched:
                continue

            existing_keep = set(record.keep_regions.get(p, []))
            newly_matched = sorted(set(matched) - existing_keep)
            if not newly_matched:
                continue
            combined_keep = sorted(existing_keep | set(matched))
            record.keep_regions[p] = combined_keep
            auto_kept_by_page[p] = newly_matched

            updated_page = reprocess_single_page(
                job_id,
                p,
                record,
                sensitivity_changed=False,
                settings=cfg,
                pipeline=active_pipeline,
                learn_feedback=False,
            )
            matched_set = set(matched)
            updated_page.regions = [
                r.model_copy(update={"auto_kept": True})
                if (r.id in matched_set and r.id not in existing_keep)
                else r
                for r in updated_page.regions
            ]
            results_by_page[p] = updated_page

    record.results = [results_by_page[k] for k in sorted(results_by_page)]
    if record.output_format == "pdf":
        record.pdf_filename = "cleaned_worksheet.pdf"
    record.revision += 1
    record.status = "completed"
    record.stage = "completed"
    record.progress = 100
    storage.save_job(record)
    return record, auto_kept_by_page, feedback_stats


# --- Redis Horizontal Page Fan-Out / Fan-In Helpers ---


def _fanin_keys(job_id: str) -> tuple[str, str, str]:
    return (
        f"worksheet:job:{job_id}:pages",
        f"worksheet:job:{job_id}:done_count",
        f"worksheet:job:{job_id}:expected_count",
    )


def _enqueue_redis_page_tasks(
    job_id: str,
    record: JobRecord,
    target_pages: list[int],
    kind: str,
    settings: Settings,
    sensitivity_changed: bool = False,
    learn_feedback: bool = False,
) -> None:
    """Fan out one Redis queue message per target page and initialize atomic fan-in counters."""
    client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    pages_key, done_key, expected_key = _fanin_keys(job_id)

    pipe = client.pipeline()
    pipe.delete(pages_key, done_key, expected_key)
    # Pre-seed untouched pages so fan-in preserves them during single-page reprocess
    target_set = set(target_pages)
    for existing in record.results:
        if existing.page not in target_set:
            pipe.hset(pages_key, str(existing.page), existing.model_dump_json())
    pipe.set(done_key, 0)
    pipe.set(expected_key, len(target_pages))

    for p in target_pages:
        msg = json.dumps(
            {
                "kind": kind,
                "job_id": job_id,
                "page": p,
                "sensitivity_changed": sensitivity_changed,
                "learn_feedback": learn_feedback,
            }
        )
        pipe.rpush(settings.redis_queue_key, msg)
    pipe.execute()


def _handle_redis_page_task(
    payload: dict,
    client: redis.Redis,
    settings: Settings,
    pipeline: WorksheetPipeline,
) -> None:
    """Process one fanned-out page task and atomically finalize the job on the last page."""
    job_id = str(payload["job_id"])
    page_index = int(payload["page"])
    kind = str(payload.get("kind", "page_process"))
    sensitivity_changed = bool(payload.get("sensitivity_changed", False))
    learn_feedback = bool(payload.get("learn_feedback", False))

    storage = JobStorage(settings)
    record = storage.get_job(job_id)
    if record is None or record.status == "failed" or record.stage == "cancelled":
        logger.info("Skipping %s for missing/cancelled job %s page %s", kind, job_id, page_index)
        return

    pages_key, done_key, expected_key = _fanin_keys(job_id)
    total_pages = max(1, len(record.input_files))

    def _on_redis_progress(stage_name: str, stage_pct: int) -> None:
        done_raw = client.get(done_key)
        done_so_far = int(done_raw) if done_raw is not None else 0
        expected_raw_inner = client.get(expected_key)
        expected_inner = int(expected_raw_inner) if expected_raw_inner is not None else total_pages
        base_pct = int((done_so_far / max(1, expected_inner)) * 90)
        span_pct = max(1, int(90 / max(1, expected_inner)))
        next_progress = min(96, 4 + base_pct + int(span_pct * (stage_pct / 100.0)))
        storage.update_progress_if_active(job_id, stage_name, next_progress)

    try:
        if kind == "page_reprocess":
            page_res = reprocess_single_page(
                job_id,
                page_index,
                record,
                sensitivity_changed,
                settings,
                pipeline,
                learn_feedback=learn_feedback,
            )
        else:
            page_res = process_single_page(
                job_id,
                page_index,
                record,
                settings,
                pipeline,
                progress_callback=_on_redis_progress,
            )

        # If the user cancelled the job while this page was executing, discard output cleanly
        latest_check = storage.get_job(job_id)
        if latest_check is None or latest_check.status == "failed" or latest_check.stage == "cancelled":
            client.delete(pages_key, done_key, expected_key)
            return

        client.hset(pages_key, str(page_index), page_res.model_dump_json())
        done_count = int(client.incr(done_key))
        expected_raw = client.get(expected_key)
        expected_count = int(expected_raw) if expected_raw is not None else len(record.input_files)

        if done_count >= expected_count:
            # Atomic fan-in: last finishing worker assembles final results
            latest = storage.get_job(job_id) or record
            if latest.status == "failed" or latest.stage == "cancelled":
                client.delete(pages_key, done_key, expected_key)
                return
            raw_map = client.hgetall(pages_key)
            assembled = [
                PageResult.model_validate_json(raw_map[k]) for k in sorted(raw_map.keys(), key=int)
            ]
            latest.results = assembled
            if kind != "page_reprocess":
                for p_res in assembled:
                    auto_kept = [r.id for r in p_res.regions if r.action == "keep"]
                    if auto_kept:
                        latest.keep_regions[p_res.page] = auto_kept
            if latest.output_format == "pdf":
                if kind == "page_reprocess":
                    latest.pdf_filename = "cleaned_worksheet.pdf"
                else:
                    latest.pdf_filename = _build_job_pdf(job_id, len(latest.input_files), storage)
            if kind == "page_reprocess":
                latest.revision += 1
            latest.status = "completed"
            latest.stage = "completed"
            latest.progress = 100
            latest.error = None
            storage.save_job(latest)
            client.delete(pages_key, done_key, expected_key)
        else:
            next_pct = min(96, 10 + int((done_count / max(1, expected_count)) * 85))
            storage.update_progress_if_active(job_id, "inpainting", next_pct)
    except Exception as exc:
        logger.exception("Failed %s for job %s page %s", kind, job_id, page_index)
        latest = storage.get_job(job_id) or record
        latest.status = "failed"
        latest.stage = "failed"
        latest.error = f"Page {page_index} failed: {exc}"
        storage.save_job(latest)


def recover_interrupted_jobs(settings: Settings | None = None) -> int:
    """Mark stale ``queued``/``processing`` jobs left behind by a restart as ``failed`` (retryable)."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    redis_client: redis.Redis | None = None
    if cfg.queue_mode == "redis":
        try:
            candidate = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
            candidate.ping()
            redis_client = candidate
        except Exception:
            redis_client = None

    recovered = 0
    for rec in storage.list_active_jobs():
        if cfg.queue_mode == "redis" and redis_client is not None:
            _, _, expected_key = _fanin_keys(rec.job_id)
            try:
                if redis_client.exists(expected_key):
                    # Active fan-in state still exists in Redis; leave live worker job untouched
                    continue
            except Exception:
                pass
        rec.status = "failed"
        rec.stage = "failed"
        rec.error = "Interrupted by service restart — click Retry to run again."
        storage.save_job(rec)
        recovered += 1

    if recovered:
        logger.info("Recovered %d interrupted job(s) on startup.", recovered)
    return recovered


def cancel_job(job_id: str, settings: Settings | None = None) -> JobRecord:
    """Cancel a queued or in-progress job so remaining tasks are skipped immediately."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    if record.status in ("queued", "processing"):
        record.status = "failed"
        record.stage = "cancelled"
        record.error = "Cancelled by user."
        if cfg.queue_mode == "redis":
            try:
                client = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
                client.delete(*_fanin_keys(job_id))
            except Exception:
                pass
        storage.save_job(record)
    return record


def retry_job(job_id: str, settings: Settings | None = None) -> JobRecord:
    """Re-enqueue a failed or cancelled job using its persisted input files."""
    cfg = settings or get_settings()
    storage = JobStorage(cfg)
    record = storage.get_job(job_id)
    if record is None:
        raise FileNotFoundError(f"Job not found: {job_id}")

    inputs_dir = storage.inputs_dir(job_id)
    if not record.input_files or not all((inputs_dir / name).is_file() for name in record.input_files):
        raise ValueError("Original input files are missing and cannot be retried.")

    record.status = "queued"
    record.stage = "queued"
    record.progress = 0
    record.error = None
    record.results = []
    record.pdf_filename = None
    record.keep_regions = {}
    storage.save_job(record)
    enqueue_job(job_id, settings=cfg)
    return record


@celery_app.task(name="worksheet.process_job")
def process_worksheet_job_celery(job_id: str) -> dict:
    """Celery task wrapper for distributed worker deployments."""
    rec = process_job(job_id)
    return rec.model_dump()


def enqueue_job(job_id: str, settings: Settings | None = None) -> Future | None:
    """Fan out per-page tasks onto Redis (when queue_mode=='redis') or run in inline pool."""
    cfg = settings or get_settings()
    if cfg.queue_mode == "redis":
        storage = JobStorage(cfg)
        record = storage.get_job(job_id)
        if record is None:
            raise FileNotFoundError(f"Job not found: {job_id}")
        target_pages = list(range(1, len(record.input_files) + 1))
        _enqueue_redis_page_tasks(job_id, record, target_pages, kind="page_process", settings=cfg)
        return None
    return _INLINE_EXECUTOR.submit(process_job, job_id, cfg)


def enqueue_reprocess_job(
    job_id: str,
    sensitivity: float | None = None,
    mode: OutputMode | None = None,
    output_format: OutputFormat | None = None,
    keep_regions: dict[int, list[int]] | None = None,
    page: int | None = None,
    sensitivity_changed: bool = False,
    learn_feedback: bool = False,
    settings: Settings | None = None,
) -> Future | None:
    """Fan out per-page reprocess tasks onto Redis or run asynchronously in inline pool."""
    cfg = settings or get_settings()
    if cfg.queue_mode == "redis":
        storage = JobStorage(cfg)
        record = storage.get_job(job_id)
        if record is None:
            raise FileNotFoundError(f"Job not found: {job_id}")
        total_pages = max(1, len(record.input_files))
        target_pages = [page] if page is not None else list(range(1, total_pages + 1))
        _enqueue_redis_page_tasks(
            job_id,
            record,
            target_pages,
            kind="page_reprocess",
            settings=cfg,
            sensitivity_changed=sensitivity_changed,
            learn_feedback=learn_feedback,
        )
        return None
    return _INLINE_EXECUTOR.submit(
        reprocess_job,
        job_id,
        sensitivity,
        mode,
        output_format,
        keep_regions,
        page,
        cfg,
        None,
        sensitivity_changed,
        learn_feedback,
    )


def run_redis_worker_loop(
    settings: Settings | None = None,
    poll_timeout: int = 2,
    max_jobs: int | None = None,
) -> int:
    """Consume per-page (or legacy whole-job) tasks from Redis queue via BLPOP."""
    cfg = settings or get_settings()
    client = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
    pipeline = get_shared_pipeline(cfg)

    if cfg.prewarm_models:
        try:
            pipeline.warmup()
        except Exception as exc:  # pragma: no cover - defensive GPU warmup guard
            logger.warning("Model prewarm failed (continuing lazily): %s", exc)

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
        try:
            item = client.blpop(cfg.redis_queue_key, timeout=poll_timeout)
        except redis.exceptions.RedisError as exc:
            if max_jobs is not None:
                raise
            logger.warning("Waiting for Redis (%s): %s", cfg.redis_url, exc)
            time.sleep(1.5)
            continue

        if item is None:
            if max_jobs is not None:
                break
            continue
        _, raw_msg = item
        if raw_msg.startswith("{"):
            payload = json.loads(raw_msg)
            logger.info(
                "Processing %s job=%s page=%s",
                payload.get("kind"),
                payload.get("job_id"),
                payload.get("page"),
            )
            _handle_redis_page_task(payload, client, cfg, pipeline)
        else:
            logger.info("Processing job %s from Redis queue", raw_msg)
            process_job(raw_msg, settings=cfg, pipeline=pipeline)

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
