"""Stage 2: Illumination and shadow normalization while preserving color channels."""

from __future__ import annotations

import cv2
import numpy as np


def _resolve_blur_kernel(width: int, height: int, blur_kernel_size: int | None) -> int:
    """Compute a valid odd median blur kernel >= 3 scaled to image width (default >= 51)."""
    min_dim = min(width, height)
    if blur_kernel_size is None:
        # Scale with image width while keeping 51 as the baseline for typical documents.
        scaled = max(51, int(round(width * 0.045)))
        kernel = min(scaled, 151)
    else:
        kernel = int(blur_kernel_size)

    # Clamp to image dimensions if testing on tiny synthetic images
    kernel = min(kernel, max(3, min_dim if min_dim % 2 == 1 else min_dim - 1))
    if kernel < 3:
        kernel = 3
    if kernel % 2 == 0:
        kernel += 1
    return kernel


def normalize_illumination(
    image: np.ndarray,
    dilation_kernel_size: int = 7,
    blur_kernel_size: int | None = None,
) -> np.ndarray:
    """Remove uneven shadows and warm/yellow paper tint without thresholding.

    Estimates the background illumination map per BGR channel using a 7x7 morphological
    dilation followed by a large-kernel median blur, then divides the original image by
    the illumination map (``cv2.divide(..., scale=255)``). Colored diagrams, printed text,
    and handwritten ink are preserved intact for downstream semantic segmentation.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")

    height, width = image.shape[:2]
    dil_k = max(3, int(dilation_kernel_size))
    if dil_k % 2 == 0:
        dil_k += 1
    dilation_kernel = np.ones((dil_k, dil_k), dtype=np.uint8)
    median_k = _resolve_blur_kernel(width, height, blur_kernel_size)

    channels = cv2.split(image)
    bg_channels: list[np.ndarray] = []

    for channel in channels:
        dilated = cv2.dilate(channel, dilation_kernel)
        bg_map = cv2.medianBlur(dilated, median_k)
        bg_channels.append(bg_map)

    bg_bgr = cv2.merge(bg_channels)

    # Guard against large solid colored diagrams/banners AND compact interior grayscale shaded
    # diagrams (e.g. shaded 3D geometry/charts) being absorbed into the paper illumination map.
    bg_hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    paper_sat_baseline = float(np.percentile(bg_hsv[:, :, 1], 40))
    color_diagram = bg_hsv[:, :, 1].astype(np.float32) > (paper_sat_baseline + 28.0)

    bg_lab = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2LAB)
    bg_l = bg_lab[:, :, 0].astype(np.float32)
    paper_l_baseline = float(np.percentile(bg_l, 70))
    dark_bg = (bg_l < (paper_l_baseline - 28.0)).astype(np.uint8)
    gray_diagram = np.zeros_like(dark_bg, dtype=bool)
    if np.any(dark_bg):
        total_px = float(height * width)
        n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(dark_bg, connectivity=8)
        for idx in range(1, n_c):
            area = float(stats_c[idx, cv2.CC_STAT_AREA])
            if not (0.004 * total_px <= area <= 0.25 * total_px):
                continue
            bx = int(stats_c[idx, cv2.CC_STAT_LEFT])
            by = int(stats_c[idx, cv2.CC_STAT_TOP])
            bw = int(stats_c[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats_c[idx, cv2.CC_STAT_HEIGHT])
            # Exclude broad edge-to-edge cast shadows that span the page borders
            touches_edges = (
                int(bx <= 2) + int(by <= 2) + int(bx + bw >= width - 2) + int(by + bh >= height - 2)
            )
            if touches_edges >= 2:
                continue
            gray_diagram[lbl_c == idx] = True

    diagram_mask = ((color_diagram | gray_diagram).astype(np.uint8)) * 255

    small_w = max(32, width // 8)
    small_h = max(32, height // 8)
    small_bg = cv2.resize(bg_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)

    if np.any(diagram_mask) and float(np.mean(diagram_mask > 0)) < 0.65:
        # Interpolate surrounding paper illumination smoothly across colored/shaded diagram blocks
        # on a downsampled illumination grid (illumination is strictly low-frequency).
        small_mask = cv2.resize(diagram_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        small_mask = cv2.dilate(
            small_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=2,
        )
        small_bg = cv2.inpaint(small_bg, small_mask, 5, cv2.INPAINT_TELEA)
        small_bg = cv2.GaussianBlur(small_bg, (9, 9), 0)
        bg_bgr = cv2.resize(small_bg, (width, height), interpolation=cv2.INTER_LINEAR)
    else:
        # Edge-preserving bilateral pass keeps sharper cast-shadow transitions cleaner
        filtered_bg = cv2.bilateralFilter(small_bg, d=7, sigmaColor=24, sigmaSpace=12)
        bg_bgr = cv2.resize(filtered_bg, (width, height), interpolation=cv2.INTER_LINEAR)

    # Luminance-anchored normalization with bounded per-channel white-balance prevents
    # deep-shadow JPEG/sensor chroma noise blowup while still removing warm/yellow paper tint.
    bg_f = np.maximum(bg_bgr.astype(np.float32), 48.0)
    bg_lum = np.maximum(
        0.114 * bg_f[:, :, 0] + 0.587 * bg_f[:, :, 1] + 0.299 * bg_f[:, :, 2],
        48.0,
    )
    wb_ratio = np.clip(bg_f / bg_lum[:, :, None], 0.78, 1.28)
    effective_bg = np.maximum(bg_lum[:, :, None] * wb_ratio, 48.0)

    normalized = np.clip(image.astype(np.float32) * (255.0 / effective_bg), 0.0, 255.0)
    return np.ascontiguousarray(np.round(normalized).astype(np.uint8), dtype=np.uint8)
