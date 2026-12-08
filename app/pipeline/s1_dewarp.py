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


def _estimate_paper_border_color(image: np.ndarray) -> tuple[int, int, int]:
    """Estimate clean paper background BGR color from high-percentile border pixels."""
    h, w = image.shape[:2]
    band = max(4, min(24, min(h, w) // 25))
    samples = np.concatenate(
        [
            image[:band, :, :].reshape(-1, 3),
            image[h - band :, :, :].reshape(-1, 3),
            image[:, :band, :].reshape(-1, 3),
            image[:, w - band :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bgr = np.percentile(samples, 85, axis=0)
    if float(bgr.mean()) >= 220.0:
        return (255, 255, 255)
    return (int(round(bgr[0])), int(round(bgr[1])), int(round(bgr[2])))


def _projection_sharpness(ink_bin: np.ndarray, angle_deg: float) -> float:
    """Measure horizontal text-line/rule alignment sharpness after rotating by ``angle_deg``."""
    h, w = ink_bin.shape[:2]
    if abs(angle_deg) < 1e-4:
        rotated = ink_bin
    else:
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle_deg, 1.0)
        rotated = cv2.warpAffine(
            ink_bin,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    row_sums = rotated.sum(axis=1, dtype=np.float64)
    diffs = np.diff(row_sums)
    return float(np.mean(diffs * diffs))


def estimate_skew_angle(
    image: np.ndarray,
    max_angle: float = 6.0,
    min_angle: float = 0.25,
) -> float:
    """Estimate residual small page skew angle in degrees (positive = clockwise tilt).

    Combines Sobel-Y horizontal Hough line consensus with a coarse-to-fine horizontal
    projection-profile sharpness sweep on a downscaled working copy (native image is
    never downscaled). Returns ``0.0`` when the page is already straight or ambiguous.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    h, w = image.shape[:2]
    if min(h, w) < 120:
        return 0.0

    # Downscale working copy solely for fast skew angle estimation
    max_det = 1400.0
    scale = min(1.0, max_det / max(h, w))
    if scale < 1.0:
        det = cv2.resize(
            image,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        det = image

    # Crop outer 4% scanner-bezel margin before measuring ink alignment
    dh, dw = det.shape[:2]
    my = max(2, int(round(dh * 0.04)))
    mx = max(2, int(round(dw * 0.04)))
    roi = det[my : dh - my, mx : dw - mx]
    rh, rw = roi.shape[:2]
    if min(rh, rw) < 80:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur_k = max(21, min(61, int(round(rw * 0.04)) | 1))
    local_bg = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    ink_bin = ((local_bg.astype(np.int16) - gray.astype(np.int16)) > 18).astype(np.uint8)
    ink_ratio = float(np.mean(ink_bin))
    if ink_ratio < 0.002 or ink_ratio > 0.65:
        return 0.0

    # Signal A: Horizontal Hough line consensus on strong horizontal edges
    hough_angle: float | None = None
    sob_y = np.abs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3))
    edge_thresh = max(35, int(np.percentile(sob_y, 96)))
    h_edges = (sob_y >= edge_thresh).astype(np.uint8) * 255
    min_line_len = max(40, int(round(rw * 0.07)))
    lines = cv2.HoughLinesP(
        h_edges,
        rho=1.0,
        theta=np.pi / 720.0,  # 0.25-degree angular resolution
        threshold=max(40, min_line_len // 2),
        minLineLength=min_line_len,
        maxLineGap=max(6, int(round(rw * 0.008))),
    )
    if lines is not None:
        line_rows = np.asarray(lines).reshape(-1, 4)
        if len(line_rows) >= 3:
            angles: list[float] = []
            weights: list[float] = []
            for line in line_rows:
                x1, y1, x2, y2 = int(line[0]), int(line[1]), int(line[2]), int(line[3])
                dx = float(x2 - x1)
                dy = float(y2 - y1)
                if abs(dx) < 1e-3:
                    continue
                if dx < 0:
                    dx, dy = -dx, -dy
                ang = float(np.degrees(np.arctan2(dy, dx)))
                if abs(ang) <= max_angle:
                    angles.append(ang)
                    weights.append(float(np.hypot(dx, dy)))
            if len(angles) >= 3 and sum(weights) >= rw * 0.35:
                ang_arr = np.asarray(angles, dtype=np.float64)
                w_arr = np.asarray(weights, dtype=np.float64)
                order = np.argsort(ang_arr)
                ang_sorted = ang_arr[order]
                cdf = np.cumsum(w_arr[order]) / float(w_arr.sum())
                w_med = float(ang_sorted[int(np.searchsorted(cdf, 0.5))])
                mad = float(np.median(np.abs(ang_arr - w_med)))
                if mad <= 0.45:
                    hough_angle = w_med

    # Signal B: Coarse-to-fine projection-profile sharpness sweep
    # Downsample binary ink further to <= 640px wide for ultra-fast sweep (~10 ms)
    proj_scale = min(1.0, 640.0 / max(rh, rw))
    if proj_scale < 1.0:
        ink_proj = cv2.resize(
            ink_bin,
            (max(32, int(round(rw * proj_scale))), max(32, int(round(rh * proj_scale)))),
            interpolation=cv2.INTER_AREA,
        )
        ink_proj = (ink_proj > 0).astype(np.uint8)
    else:
        ink_proj = ink_bin

    score_zero = _projection_sharpness(ink_proj, 0.0)
    if score_zero <= 0.0:
        return 0.0

    if hough_angle is not None:
        if abs(hough_angle) < min_angle:
            return 0.0
        fine_grid = np.linspace(
            max(-max_angle, hough_angle - 0.5),
            min(max_angle, hough_angle + 0.5),
            21,
        )
        best_ang = hough_angle
        best_score = _projection_sharpness(ink_proj, hough_angle)
        for cand in fine_grid:
            sc = _projection_sharpness(ink_proj, float(cand))
            if sc > best_score:
                best_score = sc
                best_ang = float(cand)
        if abs(best_ang) >= min_angle and best_score >= score_zero * 1.01:
            return round(best_ang, 2)
        return 0.0

    coarse_grid = np.arange(-max_angle, max_angle + 0.01, 0.5)
    best_coarse = 0.0
    best_score = score_zero
    for cand in coarse_grid:
        sc = _projection_sharpness(ink_proj, float(cand))
        if sc > best_score:
            best_score = sc
            best_coarse = float(cand)

    fine_grid = np.arange(
        max(-max_angle, best_coarse - 0.5),
        min(max_angle, best_coarse + 0.5) + 0.01,
        0.1,
    )
    best_ang = best_coarse
    for cand in fine_grid:
        sc = _projection_sharpness(ink_proj, float(cand))
        if sc > best_score:
            best_score = sc
            best_ang = float(cand)

    if abs(best_ang) < min_angle or best_score < score_zero * 1.03:
        return 0.0
    return round(best_ang, 2)


def deskew_document(
    image: np.ndarray,
    max_angle: float = 6.0,
    min_angle: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Straighten small scanner/camera rotational skew at full native resolution.

    Returns:
        Tuple ``(deskewed_bgr_uint8, applied_angle_deg)``. If no meaningful skew is found
        (``|angle| < min_angle``), returns a copy of ``image`` and ``0.0``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    angle = estimate_skew_angle(image, max_angle=max_angle, min_angle=min_angle)
    if abs(angle) < min_angle:
        return image.copy(), 0.0

    h, w = image.shape[:2]
    border_bgr = _estimate_paper_border_color(image)
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_bgr,
    )
    return np.ascontiguousarray(rotated, dtype=np.uint8), angle


def unwarp_curved_page_uvdoc(
    image: np.ndarray,
    model_path: str | Path,
    device: str = "auto",
) -> np.ndarray:
    """Optionally flatten curved open-workbook pages via a UVDoc ONNX grid model at native DPI.

    Supports both 2-channel UVDoc grid outputs ``(1, 2, gh, gw)`` (remapped at full native
    resolution with ``cv2.remap``) and 3-channel direct image outputs.
    """
    from app.pipeline.runtime import create_ort_session

    path = Path(model_path)
    if not path.exists():
        return image.copy()

    session = create_ort_session(path, device=device)  # type: ignore[arg-type]
    inp = session.get_inputs()[0]
    shape = inp.shape
    in_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 712
    in_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 488

    orig_h, orig_w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    tensor = np.transpose(resized, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    out = np.asarray(session.run(None, {inp.name: tensor})[0], dtype=np.float32)
    if out.ndim == 4 and out.shape[1] == 2:
        grid = out[0]  # (2, gh, gw)
        gx = cv2.resize(grid[0], (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        gy = cv2.resize(grid[1], (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        if float(np.nanmin(grid)) < -0.1:
            # Normalized [-1, 1] grid coordinates
            map_x = ((gx + 1.0) * 0.5 * (orig_w - 1)).astype(np.float32)
            map_y = ((gy + 1.0) * 0.5 * (orig_h - 1)).astype(np.float32)
        else:
            # Normalized [0, 1] grid coordinates
            map_x = (gx * (orig_w - 1)).astype(np.float32)
            map_y = (gy * (orig_h - 1)).astype(np.float32)
        remapped = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return np.ascontiguousarray(remapped, dtype=np.uint8)

    if out.ndim == 4 and out.shape[1] == 3:
        out_rgb = np.transpose(out[0], (1, 2, 0))
        if float(out_rgb.max()) <= 1.5:
            out_rgb = out_rgb * 255.0
        out_u8 = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
        if out_u8.shape[:2] != (orig_h, orig_w):
            out_u8 = cv2.resize(out_u8, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        return np.ascontiguousarray(cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), dtype=np.uint8)

    return image.copy()


def dewarp_document(
    image: np.ndarray,
    min_area_ratio: float = 0.35,
    enabled: bool = True,
    enable_deskew: bool = True,
    uvdoc_model_path: str | Path | None = None,
    enable_curved_unwarp: bool = False,
    device: str = "auto",
) -> tuple[np.ndarray, bool]:
    """Detect page boundaries, apply 4-point homography / optional UVDoc unwarp, and fine deskew.

    Preserves native pixel resolution of the detected page (no destructive downscaling).
    Flatbed scans without outer desk borders skip perspective cropping cleanly while still
    benefiting from automatic fine deskew (``±0.25°–6°``) when ``enable_deskew=True``.

    Returns:
        Tuple of ``(rectified_bgr_uint8, was_dewarped)``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    if not enabled:
        return image.copy(), False

    working = image.copy()
    was_transformed = False

    quad = detect_document_quad(working, min_area_ratio=min_area_ratio)
    if quad is not None:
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
        working = cv2.warpPerspective(
            working,
            matrix,
            (target_w, target_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        was_transformed = True

    if enable_curved_unwarp and uvdoc_model_path is not None and Path(uvdoc_model_path).exists():
        working = unwarp_curved_page_uvdoc(working, model_path=uvdoc_model_path, device=device)
        was_transformed = True

    if enable_deskew:
        deskewed, applied_angle = deskew_document(working)
        if abs(applied_angle) > 0.0:
            working = deskewed
            was_transformed = True

    return np.ascontiguousarray(working, dtype=np.uint8), was_transformed
