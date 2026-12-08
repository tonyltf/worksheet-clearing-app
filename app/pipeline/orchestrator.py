"""Deterministic end-to-end 5-stage worksheet clearing pipeline orchestrator."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from app.config import Settings, get_settings
from app.pipeline.s1_dewarp import dewarp_document
from app.pipeline.s2_illumination import normalize_illumination
from app.pipeline.s3_segment import (
    SegmentationBackend,
    load_segmentation_backend,
    segment_handwriting_detailed,
)
from app.pipeline.s4_inpaint import (
    InpaintingBackend,
    inpaint_worksheet,
    load_inpainting_backend,
)
from app.pipeline.s5_postprocess import postprocess_worksheet
from app.schemas import OutputMode

ProgressCallback = Callable[[str, int], None]


@dataclass
class PagePipelineResult:
    """Artifacts produced by executing Stages 1-5 on a single worksheet page."""

    original_bgr: np.ndarray
    dewarped_bgr: np.ndarray
    normalized_bgr: np.ndarray
    prob_mask: np.ndarray
    printed_mask: np.ndarray | None
    dilated_mask: np.ndarray
    inpainted_bgr: np.ndarray
    cleaned_bgr: np.ndarray
    was_dewarped: bool


class WorksheetPipeline:
    """Executes the strict deterministic sequence:

    Dewarp -> Shadow Normalization -> Tile Segmentation -> Mask Dilation ->
    LaMa Inpainting -> Post-Processing.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        segment_backend: SegmentationBackend | None = None,
        inpaint_backend: InpaintingBackend | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._segment_backend = segment_backend
        self._inpaint_backend = inpaint_backend

    @property
    def segment_backend(self) -> SegmentationBackend:
        if self._segment_backend is None:
            self._segment_backend = load_segmentation_backend(
                model_path=self.settings.resolve_segment_model(),
                device=self.settings.resolve_segment_device(),
                intra_op_num_threads=self.settings.resolve_ort_threads(),
            )
        return self._segment_backend

    @property
    def inpaint_backend(self) -> InpaintingBackend:
        if self._inpaint_backend is None:
            self._inpaint_backend = load_inpainting_backend(
                model_path=self.settings.resolve_lama_model(),
                backend_preference=self.settings.inpaint_backend,
                device=self.settings.resolve_lama_device(),
                intra_op_num_threads=self.settings.resolve_ort_threads(),
            )
        return self._inpaint_backend

    def process_page(
        self,
        image_bgr: np.ndarray,
        mode: OutputMode = "color_clean",
        sensitivity: float = 0.45,
        auto_dewarp: bool = True,
        fit_a4: bool = False,
        margin_mm: float | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> PagePipelineResult:
        """Run all 5 pipeline stages in strict deterministic order on a BGR uint8 page."""
        if image_bgr.dtype != np.uint8 or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected BGR uint8 image (H, W, 3), got shape={image_bgr.shape}, "
                f"dtype={image_bgr.dtype}"
            )

        def _notify(stage: str, pct: int) -> None:
            if progress_callback is not None:
                progress_callback(stage, pct)

        # Stage 1: Document boundary detection & homography dewarping
        _notify("dewarping", 10)
        dewarped, was_dewarped = dewarp_document(image_bgr, enabled=auto_dewarp)

        # Stage 2: Illumination & shadow normalization (no thresholding, color preserved)
        _notify("illumination", 30)
        normalized = normalize_illumination(dewarped)

        # Stage 3: Native-resolution overlapping tile handwriting segmentation
        _notify("segmentation", 55)
        prob_mask, printed_mask = segment_handwriting_detailed(
            normalized,
            tile_size=self.settings.tile_size,
            overlap=self.settings.tile_overlap,
            threshold=sensitivity,
            backend=self.segment_backend,
        )

        # Stage 4: Printed-rule protection, hysteresis mask dilation & LaMa inpainting
        _notify("inpainting", 80)
        inpainted, dilated_mask = inpaint_worksheet(
            normalized,
            prob_mask,
            threshold=sensitivity,
            dilation_iterations=self.settings.dilation_iterations,
            backend=self.inpaint_backend,
            printed_mask=printed_mask,
        )

        # Stage 5: Print post-processing (color_clean / bw_print) & optional A4 layout
        _notify("postprocessing", 95)
        cleaned = postprocess_worksheet(
            inpainted,
            mode=mode,
            fit_a4=fit_a4,
            margin_mm=margin_mm if margin_mm is not None else self.settings.default_margin_mm,
        )

        return PagePipelineResult(
            original_bgr=image_bgr,
            dewarped_bgr=dewarped,
            normalized_bgr=normalized,
            prob_mask=prob_mask,
            printed_mask=printed_mask,
            dilated_mask=dilated_mask,
            inpainted_bgr=inpainted,
            cleaned_bgr=cleaned,
            was_dewarped=was_dewarped,
        )
