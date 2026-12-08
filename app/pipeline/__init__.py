"""Modular 5-stage CV/ML worksheet clearing pipeline."""

from app.pipeline.orchestrator import PagePipelineResult, WorksheetPipeline
from app.pipeline.s1_dewarp import (
    deskew_document,
    detect_document_quad,
    dewarp_document,
    estimate_skew_angle,
    load_image_with_exif,
)
from app.pipeline.s2_illumination import normalize_illumination
from app.pipeline.s3_segment import (
    HeuristicHandwritingBackend,
    OnnxSegmentationBackend,
    SegmentationBackend,
    segment_handwriting,
)
from app.pipeline.s4_inpaint import inpaint_worksheet, refine_mask
from app.pipeline.s5_postprocess import (
    A4_HEIGHT_PX,
    A4_WIDTH_PX,
    export_pdf_bytes,
    export_png_bytes,
    fit_to_a4_canvas,
    postprocess_worksheet,
)

__all__ = [
    "A4_HEIGHT_PX",
    "A4_WIDTH_PX",
    "HeuristicHandwritingBackend",
    "OnnxSegmentationBackend",
    "PagePipelineResult",
    "SegmentationBackend",
    "WorksheetPipeline",
    "deskew_document",
    "detect_document_quad",
    "dewarp_document",
    "estimate_skew_angle",
    "export_pdf_bytes",
    "export_png_bytes",
    "fit_to_a4_canvas",
    "inpaint_worksheet",
    "load_image_with_exif",
    "normalize_illumination",
    "postprocess_worksheet",
    "refine_mask",
    "segment_handwriting",
]
