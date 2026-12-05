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

    # Guard against large solid colored diagrams/banners (larger than median_k) being
    # absorbed into the paper illumination estimate, which would bleach colored illustrations.
    # Paper illumination varies smoothly and has consistent low/warm saturation, whereas
    # solid colored diagrams exhibit localized elevated saturation in bg_bgr.
    bg_hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    paper_sat_baseline = float(np.percentile(bg_hsv[:, :, 1], 40))
    diagram_mask = (bg_hsv[:, :, 1].astype(np.float32) > (paper_sat_baseline + 28.0)).astype(
        np.uint8
    ) * 255

    if np.any(diagram_mask) and float(np.mean(diagram_mask > 0)) < 0.65:
        # Interpolate surrounding paper illumination smoothly across colored diagram blocks
        # on a downsampled illumination grid (illumination is strictly low-frequency).
        small_w = max(32, width // 8)
        small_h = max(32, height // 8)
        small_bg = cv2.resize(bg_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
        small_mask = cv2.resize(diagram_mask, (small_w, small_h), interpolation=cv2.INTER_NEAREST)
        small_mask = cv2.dilate(
            small_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=2,
        )
        inpainted_bg = cv2.inpaint(small_bg, small_mask, 5, cv2.INPAINT_TELEA)
        inpainted_bg = cv2.GaussianBlur(inpainted_bg, (9, 9), 0)
        bg_bgr = cv2.resize(inpainted_bg, (width, height), interpolation=cv2.INTER_LINEAR)

    bg_safe = np.maximum(bg_bgr, 1).astype(np.uint8)
    normalized_channels = [
        cv2.divide(orig_ch, bg_ch, scale=255.0)
        for orig_ch, bg_ch in zip(channels, cv2.split(bg_safe), strict=True)
    ]
    result = cv2.merge(normalized_channels)
    return np.ascontiguousarray(result, dtype=np.uint8)
