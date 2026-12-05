"""End-to-end deterministic orchestrator tests."""

from __future__ import annotations

import numpy as np

from app.config import Settings
from app.pipeline.orchestrator import WorksheetPipeline


def test_orchestrator_enforces_deterministic_stage_order(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    angled = synthetic_worksheet_bundle["angled"]
    assert isinstance(angled, np.ndarray)

    settings = Settings(inpaint_backend="opencv")
    pipeline = WorksheetPipeline(settings=settings)

    recorded_stages: list[str] = []
    result = pipeline.process_page(
        image_bgr=angled,
        mode="color_clean",
        sensitivity=0.45,
        auto_dewarp=True,
        fit_a4=False,
        progress_callback=lambda stage, _pct: recorded_stages.append(stage),
    )

    assert recorded_stages == [
        "dewarping",
        "illumination",
        "segmentation",
        "inpainting",
        "postprocessing",
    ]
    assert result.was_dewarped is True
    assert result.cleaned_bgr.dtype == np.uint8
    assert result.cleaned_bgr.ndim == 3 and result.cleaned_bgr.shape[2] == 3
    assert result.prob_mask.dtype == np.uint8 and result.prob_mask.ndim == 2
    assert result.dilated_mask.dtype == np.uint8 and result.dilated_mask.ndim == 2
    assert result.cleaned_bgr.shape == result.dewarped_bgr.shape
