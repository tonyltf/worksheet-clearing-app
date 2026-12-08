"""Isolated unit tests for Stage 1: Document boundary detection & perspective warping."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from app.pipeline.s1_dewarp import detect_document_quad, dewarp_document, load_image_with_exif


def test_dewarp_rectifies_angled_document(synthetic_worksheet_bundle: dict[str, object]) -> None:
    angled = synthetic_worksheet_bundle["angled"]
    assert isinstance(angled, np.ndarray)

    quad = detect_document_quad(angled, min_area_ratio=0.35)
    assert quad is not None
    assert quad.shape == (4, 2)

    rectified, was_dewarped = dewarp_document(angled, enabled=True)
    assert was_dewarped is True
    assert rectified.dtype == np.uint8
    assert rectified.ndim == 3 and rectified.shape[2] == 3
    # Rectified page should preserve native page dimensions (not destructively downscaled)
    assert rectified.shape[0] >= 700
    assert rectified.shape[1] >= 550
    # Dark desk border corners (mean ~55) should be removed, leaving paper brightness > 110
    corner_mean = float(rectified[10:30, 10:30].mean())
    assert corner_mean > 110.0


def test_dewarp_skips_already_cropped_flat_scan(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    clean = synthetic_worksheet_bundle["clean"]
    assert isinstance(clean, np.ndarray)

    output, was_dewarped = dewarp_document(clean, enabled=True)
    assert was_dewarped is False
    assert output.shape == clean.shape
    assert output.dtype == np.uint8
    assert output.ndim == 3 and output.shape[2] == 3
    assert np.array_equal(output, clean)


def test_dewarp_disabled_returns_exact_copy(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    angled = synthetic_worksheet_bundle["angled"]
    assert isinstance(angled, np.ndarray)

    output, was_dewarped = dewarp_document(angled, enabled=False)
    assert was_dewarped is False
    assert output.shape == angled.shape
    assert output.dtype == np.uint8
    assert np.array_equal(output, angled)


def test_load_image_with_exif_autocorrects_orientation() -> None:
    # Create a landscape 120x80 image with EXIF Orientation=6 (rotate 90 deg CW -> 80x120 portrait)
    arr = np.zeros((80, 120, 3), dtype=np.uint8)
    arr[:, :60] = (255, 0, 0)  # red left half in raw stored buffer
    pil_img = Image.fromarray(arr, mode="RGB")

    exif = pil_img.getexif()
    exif[274] = 6  # Orientation tag: Rotate 90 CW

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", exif=exif.tobytes())

    loaded = load_image_with_exif(buf.getvalue())
    assert loaded.dtype == np.uint8
    assert loaded.ndim == 3 and loaded.shape[2] == 3
    # After 90 deg CW transpose, dimensions swap from (80, 120) -> (120, 80)
    assert loaded.shape == (120, 80, 3)


def test_render_pdf_pages_rasterizes_multipage_pdf_at_300dpi(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    from app.pipeline.s1_dewarp import render_pdf_pages
    from app.pipeline.s5_postprocess import export_pdf_bytes

    clean = synthetic_worksheet_bundle["clean"]
    assert isinstance(clean, np.ndarray)

    pdf_bytes = export_pdf_bytes([clean, clean])
    pages = render_pdf_pages(pdf_bytes, dpi=300.0)
    assert len(pages) == 2
    for page in pages:
        assert page.dtype == np.uint8
        assert page.ndim == 3 and page.shape[2] == 3
        # 300 DPI A4 rasterization must not downscale below 300 DPI (~2480x3508)
        assert page.shape[1] >= 2400 and page.shape[0] >= 3400


def test_deskew_straightens_tilted_scanner_page() -> None:
    import cv2

    from app.pipeline.s1_dewarp import deskew_document, estimate_skew_angle

    # Synthetic flatbed scan with printed text rows & answer lines (no desk border), skewed 2.5 deg CW
    h, w = 1100, 900
    straight = np.full((h, w, 3), 250, dtype=np.uint8)
    for row_y in range(140, 960, 85):
        cv2.putText(
            straight,
            f"Question {row_y // 85}: Calculate the sum and write below.",
            (80, row_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (25, 25, 25),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.line(straight, (80, row_y + 24), (820, row_y + 24), (40, 40, 40), 2)

    # Rotate clockwise by 2.5 degrees (OpenCV negative angle = CW)
    mat_cw = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), -2.5, 1.0)
    skewed = cv2.warpAffine(
        straight,
        mat_cw,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(250, 250, 250),
    )

    est_before = estimate_skew_angle(skewed)
    assert abs(est_before - 2.5) <= 0.45, f"Expected ~+2.5 deg skew, got {est_before}"

    deskewed, applied = deskew_document(skewed)
    assert deskewed.shape == skewed.shape
    assert deskewed.dtype == np.uint8
    assert abs(applied - 2.5) <= 0.45

    residual = estimate_skew_angle(deskewed)
    assert abs(residual) <= 0.35, f"Residual skew after deskew too high: {residual}"
    # Corners must be filled with bright paper color, not black triangles
    assert float(deskewed[:15, :15].mean()) > 230.0

    # End-to-end dewarp_document should automatically straighten the skewed scan too
    rectified, was_dewarped = dewarp_document(skewed, enabled=True, enable_deskew=True)
    assert was_dewarped is True
    assert abs(estimate_skew_angle(rectified)) <= 0.35
