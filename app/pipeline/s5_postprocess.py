"""Stage 5: Print post-processing, soft-knee whitening, grayscale print, and auto-oriented A4/PDF."""

from __future__ import annotations

import cv2
import img2pdf
import numpy as np

from app.schemas import OutputMode, PdfQuality

# Standard A4 at 300 DPI: 210mm x 297mm -> 2480 x 3508 px
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0
A4_DPI = 300.0
A4_WIDTH_PX = 2480
A4_HEIGHT_PX = 3508


def _whiten_paper_color_clean(image_bgr: np.ndarray, l_threshold: int = 240) -> np.ndarray:
    """Smoothly whiten near-white neutral paper to pure #FFFFFF without contour banding.

    Uses a smoothstep soft-knee ramp over ``[l_threshold - 16, l_threshold]`` with chroma
    attenuation (snapping ``L >= l_threshold`` neutral paper to exact ``#FFFFFF``) plus a
    gentle dark-ink unsharp mask so printed fonts stay crisp while colored diagrams survive.
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    a_dev = np.abs(lab[:, :, 1].astype(np.float32) - 128.0)
    b_dev = np.abs(lab[:, :, 2].astype(np.float32) - 128.0)
    max_dev = np.maximum(a_dev, b_dev)

    knee_low = float(max(200, l_threshold - 16))
    knee_high = float(l_threshold)
    t_l = np.clip((l_ch - knee_low) / max(1.0, knee_high - knee_low), 0.0, 1.0)
    smooth_l = t_l * t_l * (3.0 - 2.0 * t_l)

    # Full whitening for neutral paper (max_dev <= 12), fading cleanly to 0 by max_dev >= 18
    chroma_weight = np.clip((18.0 - max_dev) / 6.0, 0.0, 1.0)
    blend = smooth_l * chroma_weight

    out_f = image_bgr.astype(np.float32)
    # Gentle unsharp mask restricted to dark printed ink (never adds noise to bright paper)
    dark_ink = np.clip((175.0 - l_ch) / 55.0, 0.0, 1.0)
    if np.any(dark_ink > 0.05):
        blurred = cv2.GaussianBlur(out_f, (0, 0), sigmaX=1.0)
        sharpened = out_f + 0.22 * (out_f - blurred)
        out_f = out_f * (1.0 - dark_ink[:, :, None]) + sharpened * dark_ink[:, :, None]

    out_f = out_f * (1.0 - blend[:, :, None]) + 255.0 * blend[:, :, None]
    out = np.clip(np.round(out_f), 0, 255).astype(np.uint8)

    # Guarantee exact #FFFFFF on neutral paper above threshold
    exact_white = (l_ch > l_threshold) & (a_dev <= 12.0) & (b_dev <= 12.0)
    out[exact_white] = (255, 255, 255)
    return np.ascontiguousarray(out, dtype=np.uint8)


def _convert_grayscale_clean(image_bgr: np.ndarray, l_threshold: int = 234) -> np.ndarray:
    """Convert to crisp print-ready grayscale preserving shaded diagrams & smooth gradients.

    Unlike binary ``bw_print``, ``grayscale_clean`` keeps smooth grayscale shading for 3D
    shapes, charts, and illustrations while snapping paper cleanly to ``#FFFFFF`` and
    deepening printed ink contrast for monochrome laser/inkjet printing.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Soft-knee white point ramp to pure white paper
    knee_low = float(max(195, l_threshold - 20))
    knee_high = float(l_threshold)
    t = np.clip((gray - knee_low) / max(1.0, knee_high - knee_low), 0.0, 1.0)
    smooth = t * t * (3.0 - 2.0 * t)
    whitened = gray * (1.0 - smooth) + 255.0 * smooth

    # Mild black-point & dark-text unsharp contrast boost without clipping mid-gray diagrams
    dark_mask = np.clip((165.0 - whitened) / 60.0, 0.0, 1.0)
    if np.any(dark_mask > 0.05):
        blurred = cv2.GaussianBlur(whitened, (0, 0), sigmaX=1.0)
        sharp = whitened + 0.28 * (whitened - blurred)
        # Gently pull dark text cores deeper toward black
        deepened = np.clip((sharp - 12.0) * (255.0 / 243.0), 0.0, 255.0)
        whitened = whitened * (1.0 - dark_mask) + deepened * dark_mask

    gray_u8 = np.clip(np.round(whitened), 0, 255).astype(np.uint8)
    gray_u8[gray >= l_threshold] = 255
    return np.ascontiguousarray(cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR), dtype=np.uint8)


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
    auto_orient: bool = True,
) -> np.ndarray:
    """Scale and center an image onto a pure #FFFFFF 300 DPI A4 canvas (auto-oriented P/L).

    Portrait images pack onto ``2480x3508`` px; when ``auto_orient=True``, landscape images
    (``width > height``) automatically pack onto landscape A4 ``3508x2480`` px instead of
    being shrunk by 50% onto a portrait page.
    """
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image_bgr.dtype}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image_bgr.shape}")
    if margin_mm < 0 or margin_mm * 2 >= min(A4_WIDTH_MM, A4_HEIGHT_MM):
        raise ValueError(f"Invalid margin_mm: {margin_mm}")

    src_h, src_w = image_bgr.shape[:2]
    target_w, target_h = width_px, height_px
    if auto_orient and src_w > src_h and target_w < target_h:
        target_w, target_h = target_h, target_w

    margin_px = int(round(margin_mm * (A4_DPI / 25.4)))
    avail_w = max(1, target_w - 2 * margin_px)
    avail_h = max(1, target_h - 2 * margin_px)

    scale = min(avail_w / src_w, avail_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))

    if new_w == src_w and new_h == src_h:
        resized = image_bgr
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized
    return np.ascontiguousarray(canvas, dtype=np.uint8)


def postprocess_worksheet(
    image: np.ndarray,
    mode: OutputMode = "color_clean",
    fit_a4: bool = False,
    margin_mm: float = 15.0,
    white_l_threshold: int = 240,
) -> np.ndarray:
    """Apply Stage 5 background whitening (or grayscale/B&W print conversion) and optional A4 packing.

    Args:
        image: Stage 4 inpainted BGR uint8 image ``(H, W, 3)``.
        mode: ``"color_clean"`` (soft-knee white paper, colors intact), ``"grayscale_clean"``
            (white paper + smooth grayscale shading for diagrams), or ``"bw_print"``.
        fit_a4: If True, fits output onto an auto-oriented 300 DPI A4 canvas with margins.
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
    elif mode == "grayscale_clean":
        processed = _convert_grayscale_clean(image, l_threshold=min(234, white_l_threshold))
    elif mode == "bw_print":
        processed = _convert_bw_print(image)
    else:
        raise ValueError(f"Unsupported post-processing mode: {mode}")

    if fit_a4:
        processed = fit_to_a4_canvas(processed, margin_mm=margin_mm)

    return np.ascontiguousarray(processed, dtype=np.uint8)


def export_png_bytes(image: np.ndarray, compression: int = 3) -> bytes:
    """Encode a BGR uint8 image (or 2D grayscale mask) as lossless PNG bytes."""
    level = max(0, min(9, int(compression)))
    ok, buf = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise RuntimeError("Failed to encode image as PNG")
    return buf.tobytes()


def _encode_pdf_page_image(image: np.ndarray, quality: PdfQuality) -> bytes:
    """Encode a single page image for PDF embedding without ever downscaling its native pixels."""
    if quality == "compact":
        # Grayscale / B&W pages stay 100% lossless as compact 8-bit grayscale PNG
        if image.ndim == 2 or (
            image.ndim == 3
            and image.shape[2] == 3
            and np.array_equal(image[:, :, 0], image[:, :, 1])
            and np.array_equal(image[:, :, 1], image[:, :, 2])
        ):
            gray = image if image.ndim == 2 else image[:, :, 0]
            ok, buf = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok:
                raise RuntimeError("Failed encoding compact grayscale PDF page")
            return buf.tobytes()

        # High-quality 4:4:4 JPEG preserves full native DPI & sharp colored text at ~10x smaller size
        params = [cv2.IMWRITE_JPEG_QUALITY, 92]
        if hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR") and hasattr(
            cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444"
        ):
            params.extend([cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
        ok, buf = cv2.imencode(".jpg", image, params)
        if not ok:
            raise RuntimeError("Failed encoding compact color PDF page")
        return buf.tobytes()

    return export_png_bytes(image, compression=3)


def export_pdf_bytes(
    images: list[np.ndarray],
    margin_mm: float = 0.0,
    auto_orient: bool = True,
    quality: PdfQuality = "lossless",
) -> bytes:
    """Export one or more native-resolution pages as an auto-oriented A4 PDF via img2pdf.

    Embeds full native pixel dimensions directly into A4 vector coordinates (portrait
    210x297 mm or landscape 297x210 mm when ``auto_orient=True``) with exact millimeter
    margins — avoiding destructive downscaling or bicubic resampling blur.
    """
    if not images:
        raise ValueError("Cannot export PDF with zero pages")
    if margin_mm < 0 or margin_mm * 2 >= min(A4_WIDTH_MM, A4_HEIGHT_MM):
        raise ValueError(f"Invalid margin_mm: {margin_mm}")

    encoded_pages = [_encode_pdf_page_image(img, quality=quality) for img in images]
    margin_pt = img2pdf.mm_to_pt(margin_mm)
    border = (margin_pt, margin_pt) if margin_mm > 0.0 else None
    a4_layout = img2pdf.get_layout_fun(
        pagesize=(img2pdf.mm_to_pt(A4_WIDTH_MM), img2pdf.mm_to_pt(A4_HEIGHT_MM)),
        border=border,
        auto_orient=auto_orient,
    )
    return img2pdf.convert(encoded_pages, layout_fun=a4_layout)
