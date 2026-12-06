"""Stage 1: Document boundary detection, EXIF orientation correction, and perspective warping."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover - optional runtime dependency guard
    pass


def load_image_with_exif(source: bytes | str | Path) -> np.ndarray:
    """Load JPEG/PNG/WebP/HEIC image, auto-correct EXIF orientation, and return BGR uint8."""
    if isinstance(source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(source))
    else:
        pil_img = Image.open(source)

    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    rgb = np.asarray(pil_img, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(bgr, dtype=np.uint8)


def render_pdf_pages(
    source: bytes | str | Path,
    dpi: float = 300.0,
    max_pages: int = 30,
) -> list[np.ndarray]:
    """Rasterize every page of a PDF at full 300 DPI (no destructive downscaling) as BGR uint8."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(source)
    try:
        total = len(doc)
        if total == 0:
            raise ValueError("Uploaded PDF contains zero pages.")
        if total > max_pages:
            raise ValueError(
                f"PDF has {total} pages, exceeding the maximum allowed limit of {max_pages} pages."
            )

        scale = float(dpi) / 72.0
        pages_bgr: list[np.ndarray] = []
        for idx in range(total):
            page = doc[idx]
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil()
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                pages_bgr.append(np.ascontiguousarray(bgr, dtype=np.uint8))
            finally:
                page.close()
        return pages_bgr
    finally:
        doc.close()


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)

    coord_sum = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(coord_sum)]  # top-left
    ordered[2] = pts[np.argmax(coord_sum)]  # bottom-right

    coord_diff = np.diff(pts, axis=1).reshape(-1)
    ordered[1] = pts[np.argmin(coord_diff)]  # top-right
    ordered[3] = pts[np.argmax(coord_diff)]  # bottom-left
    return ordered


def _is_full_frame_quad(quad: np.ndarray, width: int, height: int, margin: float = 3.0) -> bool:
    """Return True if all 4 corners lie directly on the image boundary (already cropped scan)."""
    expected = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]],
        dtype=np.float32,
    )
    dists = np.linalg.norm(quad - expected, axis=1)
    return bool(np.all(dists <= margin))


def detect_document_quad(
    image: np.ndarray,
    min_area_ratio: float = 0.35,
) -> np.ndarray | None:
    """Detect a 4-point page quadrilateral covering > min_area_ratio of the image area.

    Uses grayscale conversion, Gaussian blur, Canny edge detection, contour extraction,
    and Douglas-Peucker 4-point polygon approximation at native aspect ratio.
    Returns ordered (4, 2) float32 corners in original image coordinates, or None if not found.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    height, width = image.shape[:2]
    image_area = float(height * width)
    if image_area <= 0:
        return None

    # Use a detection working copy ONLY for contour finding while mapping coordinates back
    # to full native resolution so the actual perspective warp never downscales the page.
    max_detect_dim = 1200.0
    scale = min(1.0, max_detect_dim / max(height, width))
    if scale < 1.0:
        detect_img = cv2.resize(
            image,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        detect_img = image

    det_h, det_w = detect_img.shape[:2]
    det_area = float(det_h * det_w)

    gray = cv2.cvtColor(detect_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Try standard Canny thresholds (plus an adaptive median-based Canny pass) to handle
    # varying table/desk contrasts cleanly.
    median_val = float(np.median(blurred))
    low_auto = int(max(10, 0.66 * median_val))
    high_auto = int(min(255, max(50, 1.33 * median_val)))

    edge_candidates = [
        cv2.Canny(blurred, 50, 150),
        cv2.Canny(blurred, 30, 120),
        cv2.Canny(blurred, low_auto, high_auto),
    ]

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    best_quad: np.ndarray | None = None
    best_area = 0.0

    for edges in edge_candidates:
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, close_kernel, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        for contour in contours:
            area = cv2.contourArea(contour)
            area_ratio = area / det_area
            if area_ratio <= min_area_ratio:
                continue

            peri = cv2.arcLength(contour, True)
            if peri <= 0:
                continue

            for eps_factor in (0.02, 0.03, 0.04):
                approx = cv2.approxPolyDP(contour, eps_factor * peri, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    quad_orig = order_quad_points(approx.reshape(4, 2) / scale)
                    if _is_full_frame_quad(quad_orig, width, height):
                        break
                    # Check edge lengths are sane (non-degenerate quadrilateral)
                    tl, tr, br, bl = quad_orig
                    w_top = np.linalg.norm(tr - tl)
                    w_bot = np.linalg.norm(br - bl)
                    h_left = np.linalg.norm(bl - tl)
                    h_right = np.linalg.norm(br - tr)
                    if min(w_top, w_bot, h_left, h_right) < 32.0:
                        break
                    if area > best_area:
                        best_area = area
                        best_quad = quad_orig
                    break

        if best_quad is not None:
            break

    return best_quad


def dewarp_document(
    image: np.ndarray,
    min_area_ratio: float = 0.35,
    enabled: bool = True,
) -> tuple[np.ndarray, bool]:
    """Detect page boundaries and apply 4-point perspective transform if a page quad is found.

    Preserves native pixel resolution of the detected page (no destructive downscaling).
    If the image is already a flat cropped scan (no outer border detected) or ``enabled=False``,
    returns a copy of the original image without cropping content.

    Returns:
        Tuple of ``(rectified_bgr_uint8, was_dewarped)``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    if not enabled:
        return image.copy(), False

    quad = detect_document_quad(image, min_area_ratio=min_area_ratio)
    if quad is None:
        return image.copy(), False

    tl, tr, br, bl = quad
    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    target_w = max(1, int(round(max(width_top, width_bottom))))

    height_left = float(np.linalg.norm(bl - tl))
    height_right = float(np.linalg.norm(br - tr))
    target_h = max(1, int(round(max(height_left, height_right))))

    dst = np.array(
        [
            [0.0, 0.0],
            [target_w - 1.0, 0.0],
            [target_w - 1.0, target_h - 1.0],
            [0.0, target_h - 1.0],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(
        image,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(warped, dtype=np.uint8), True
