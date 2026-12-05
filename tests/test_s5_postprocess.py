"""Isolated unit tests for Stage 5: Post-processing, A4 layout, and PNG/PDF export."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.s5_postprocess import (
    A4_HEIGHT_PX,
    A4_WIDTH_PX,
    export_pdf_bytes,
    export_png_bytes,
    fit_to_a4_canvas,
    postprocess_worksheet,
)


def test_color_clean_whitens_paper_and_preserves_colors(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    clean = synthetic_worksheet_bundle["clean"]
    regions = synthetic_worksheet_bundle["regions"]
    assert isinstance(clean, np.ndarray)
    assert isinstance(regions, dict)

    out = postprocess_worksheet(clean, mode="color_clean", fit_a4=False)
    assert out.shape == clean.shape
    assert out.dtype == np.uint8
    assert out.ndim == 3 and out.shape[2] == 3

    # Off-white paper (244, 246, 248 -> L > 240) must snap to pure #FFFFFF
    assert tuple(int(c) for c in out[10, 10]) == (255, 255, 255)

    # Colored green illustration block must stay colorful
    gx1, gy1, gx2, gy2 = regions["green_block"]
    crop_hsv = cv2.cvtColor(out[gy1 + 10 : gy2 - 10, gx1 + 10 : gx2 - 10], cv2.COLOR_BGR2HSV)
    assert float(crop_hsv[:, :, 1].mean()) > 100.0


def test_bw_print_outputs_pure_black_and_white(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    clean = synthetic_worksheet_bundle["clean"]
    assert isinstance(clean, np.ndarray)

    out = postprocess_worksheet(clean, mode="bw_print", fit_a4=False)
    assert out.shape == clean.shape
    assert out.dtype == np.uint8
    assert out.ndim == 3 and out.shape[2] == 3

    unique_vals = set(np.unique(out).tolist())
    assert unique_vals.issubset({0, 255})
    assert 0 in unique_vals and 255 in unique_vals


def test_fit_to_a4_canvas_dimensions_and_margins(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    clean = synthetic_worksheet_bundle["clean"]
    assert isinstance(clean, np.ndarray)

    a4 = fit_to_a4_canvas(clean, margin_mm=15.0)
    assert a4.shape == (A4_HEIGHT_PX, A4_WIDTH_PX, 3)
    assert a4.dtype == np.uint8
    # Top and bottom 15mm (~177px) margins must be pure white #FFFFFF
    assert np.all(a4[:160, :, :] == 255)
    assert np.all(a4[-160:, :, :] == 255)


def test_export_png_and_multipage_pdf(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    clean = synthetic_worksheet_bundle["clean"]
    assert isinstance(clean, np.ndarray)

    png_bytes = export_png_bytes(clean)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    pdf_bytes = export_pdf_bytes([clean, clean])
    assert pdf_bytes[:5] == b"%PDF-"
    assert b"/Type /Page" in pdf_bytes
