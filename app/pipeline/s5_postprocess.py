"""Stage 5: Print post-processing, background whitening, A4 canvas packing, and PNG/PDF export."""

from __future__ import annotations

import cv2
import img2pdf
import numpy as np

from app.schemas import OutputMode

# Standard A4 at 300 DPI: 210mm x 297mm -> 2480 x 3508 px
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
A4_DPI = 300.0
A4_WIDTH_PX = 2480
A4_HEIGHT_PX = 3508


def _whiten_paper_color_clean(image_bgr: np.ndarray, l_threshold: int = 240) -> np.ndarray:
    """Snap near-white neutral paper pixels (L > 240 in 8-bit CIELAB) to pure #FFFFFF.

    Preserves colored illustrations, headers, and diagrams.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    a_dev = np.abs(lab[:, :, 1].astype(np.int16) - 128)
    b_dev = np.abs(lab[:, :, 2].astype(np.int16) - 128)

    near_white_paper = (l_ch > l_threshold) & (a_dev <= 12) & (b_dev <= 12)
    out = image_bgr.copy()
    out[near_white_paper] = (255, 255, 255)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _convert_bw_print(image_bgr: np.ndarray) -> np.ndarray:
    """Convert to crisp high-contrast black-on-white print output (#000000 ink on #FFFFFF)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive Gaussian thresholding handles subtle local contrast while keeping crisp lines
    block_size = 31
    min_dim = min(gray.shape[:2])
    if block_size >= min_dim:
        block_size = max(3, min_dim if min_dim % 2 == 1 else min_dim - 1)

    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        22,
    )
    # Snap clearly bright paper & faint light-gray residuals to white to avoid ghosting
    bw = np.where(gray > 205, 255, adaptive).astype(np.uint8)
    # Preserve definitely dark ink cores even inside thick printed shapes
    bw = np.where(gray < 95, 0, bw).astype(np.uint8)
    return np.ascontiguousarray(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


def fit_to_a4_canvas(
    image_bgr: np.ndarray,
    margin_mm: float = 15.0,
    width_px: int = A4_WIDTH_PX,
    height_px: int = A4_HEIGHT_PX,
) -> np.ndarray:
    """Scale and center an image onto a pure #FFFFFF 300 DPI A4 canvas (2480x3508 px)."""
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image_bgr.dtype}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image_bgr.shape}")
    if margin_mm < 0 or margin_mm * 2 >= A4_WIDTH_MM:
        raise ValueError(f"Invalid margin_mm: {margin_mm}")

    margin_px = int(round(margin_mm * (A4_DPI / 25.4)))
    avail_w = max(1, width_px - 2 * margin_px)
    avail_h = max(1, height_px - 2 * margin_px)

    src_h, src_w = image_bgr.shape[:2]
    scale = min(avail_w / src_w, avail_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    if new_w == src_w and new_h == src_h:
        resized = image_bgr
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((height_px, width_px, 3), 255, dtype=np.uint8)
    offset_x = (width_px - new_w) // 2
    offset_y = (height_px - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return np.ascontiguousarray(canvas, dtype=np.uint8)


def postprocess_worksheet(
    image: np.ndarray,
    mode: OutputMode = "color_clean",
    fit_a4: bool = False,
    margin_mm: float = 15.0,
    white_l_threshold: int = 240,
) -> np.ndarray:
    """Apply Stage 5 background whitening (or B&W print conversion) and optional A4 packing.

    Args:
        image: Stage 4 inpainted BGR uint8 image ``(H, W, 3)``.
        mode: ``"color_clean"`` (preserves colors, snaps L* > 240 to #FFFFFF) or ``"bw_print"``.
        fit_a4: If True, fits output onto a 2480x3508 px (300 DPI A4) canvas with margins.
        margin_mm: Print margin in millimeters (default 15.0 mm).
        white_l_threshold: OpenCV CIELAB L threshold for near-white snapping (default 240).

    Returns:
        BGR uint8 array ``(H_out, W_out, 3)``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    if mode == "color_clean":
        processed = _whiten_paper_color_clean(image, l_threshold=white_l_threshold)
    elif mode == "bw_print":
        processed = _convert_bw_print(image)
    else:
        raise ValueError(f"Unsupported post-processing mode: {mode}")

    if fit_a4:
        processed = fit_to_a4_canvas(processed, margin_mm=margin_mm)

    return np.ascontiguousarray(processed, dtype=np.uint8)


def export_png_bytes(image: np.ndarray) -> bytes:
    """Encode a BGR uint8 image (or 2D grayscale mask) as lossless PNG bytes."""
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return buf.tobytes()


def export_pdf_bytes(images: list[np.ndarray]) -> bytes:
    """Export one or more BGR uint8 pages as a lossless multi-page A4 PDF using img2pdf."""
    if not images:
        raise ValueError("Cannot export PDF with zero pages")

    png_pages = [export_png_bytes(img) for img in images]
    a4_layout = img2pdf.get_layout_fun((img2pdf.mm_to_pt(A4_WIDTH_MM), img2pdf.mm_to_pt(A4_HEIGHT_MM)))
    return img2pdf.convert(png_pages, layout_fun=a4_layout)
