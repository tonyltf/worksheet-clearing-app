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
