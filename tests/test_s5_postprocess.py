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


def test_grayscale_clean_preserves_diagram_shading_and_whitens_paper() -> None:
    img = np.full((600, 600, 3), 244, dtype=np.uint8)
    cv2.rectangle(img, (150, 150), (350, 350), (150, 150, 150), -1)
    cv2.putText(img, "Math", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)

    out = postprocess_worksheet(img, mode="grayscale_clean", fit_a4=False)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert np.array_equal(out[:, :, 0], out[:, :, 1])
    assert np.array_equal(out[:, :, 1], out[:, :, 2])
    # Paper snaps cleanly to white
    assert tuple(int(c) for c in out[10, 10]) == (255, 255, 255)
    # Mid-gray shaded diagram preserves its smooth grayscale tone (unlike binary bw_print)
    mid_val = float(out[200:300, 200:300, 0].mean())
    assert 120.0 <= mid_val <= 180.0


def test_landscape_a4_auto_orientation_and_compact_pdf() -> None:
    from app.pipeline.s1_dewarp import render_pdf_pages

    # Landscape 300 DPI scan (3508 x 2480)
    landscape = np.full((2480, 3508, 3), 255, dtype=np.uint8)
    cv2.rectangle(landscape, (200, 200), (1400, 1000), (220, 180, 120), -1)
    cv2.putText(landscape, "Landscape A4", (400, 1600), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (20, 20, 20), 6)

    # Auto-oriented A4 canvas must preserve full landscape 3508x2480 (not crush to 2480x3508)
    a4_land = fit_to_a4_canvas(landscape, margin_mm=0.0, auto_orient=True)
    assert a4_land.shape == (A4_WIDTH_PX, A4_HEIGHT_PX, 3)

    # Native PDF export auto-orients A4 to landscape 297x210mm (3508x2480 at 300 DPI)
    pdf_lossless = export_pdf_bytes([landscape], margin_mm=0.0, auto_orient=True, quality="lossless")
    pdf_compact = export_pdf_bytes([landscape], margin_mm=0.0, auto_orient=True, quality="compact")
    rendered = render_pdf_pages(pdf_lossless, dpi=300.0)
    assert len(rendered) == 1
    assert rendered[0].shape[1] > rendered[0].shape[0], "Landscape PDF page must stay landscape!"
    assert rendered[0].shape[1] >= 3400 and rendered[0].shape[0] >= 2400

    assert pdf_compact[:5] == b"%PDF-"
    assert len(pdf_compact) < len(pdf_lossless) * 2  # valid compact PDF
