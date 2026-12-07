"""Isolated unit tests for Stage 4: Mask dilation, LaMa inpainting, and Line Continuity Check."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.pipeline.s3_segment import segment_handwriting
from app.pipeline.s4_inpaint import (
    LinePreservingOpenCVBackend,
    OnnxLamaBackend,
    inpaint_worksheet,
    refine_mask,
)


def _make_underline_crossing_fixture() -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Create a synthetic image with a 2px black horizontal underline crossed by a blue stroke."""
    h, w = 256, 512
    clean = np.full((h, w, 3), 250, dtype=np.uint8)
    # 2px black horizontal answer underline
    cv2.line(clean, (40, 128), (472, 128), (15, 15, 15), 2)

    annotated = clean.copy()
    # Handwritten blue diagonal stroke crossing the underline cleanly
    pts = np.array([[220, 96], [238, 120], [254, 140], [272, 162]], dtype=np.int32)
    cv2.polylines(annotated, [pts], False, (215, 70, 25), 4, cv2.LINE_AA)

    # Underline evaluation ROI centered on the crossing
    underline_roi = (120, 114, 392, 144)
    return clean, annotated, underline_roi


def test_refine_mask_thresholds_and_dilates() -> None:
    prob = np.zeros((64, 64), dtype=np.uint8)
    prob[30:34, 30:34] = 200
    prob[10:12, 10:12] = 60  # below 0.45 (~115)

    dilated_1 = refine_mask(prob, threshold=0.45, dilation_iterations=1)
    dilated_2 = refine_mask(prob, threshold=0.45, dilation_iterations=2)

    assert dilated_1.shape == (64, 64)
    assert dilated_1.dtype == np.uint8
    assert set(np.unique(dilated_1)).issubset({0, 255})
    assert dilated_1[10, 10] == 0
    assert int(np.count_nonzero(dilated_1)) > 16
    assert int(np.count_nonzero(dilated_2)) > int(np.count_nonzero(dilated_1))


def test_refine_mask_hysteresis_connects_weak_stroke_without_isolated_fp() -> None:
    prob = np.zeros((64, 64), dtype=np.uint8)
    # Strong handwriting core touching a weaker stroke extension (above 0.55 * 0.45 ~= 63)
    prob[20:24, 20:24] = 200
    prob[20:24, 24:34] = 85
    # Isolated weak region NOT touching any strong pixel must remain suppressed
    prob[45:49, 45:52] = 85

    refined = refine_mask(prob, threshold=0.45, dilation_iterations=0, use_hysteresis=True)
    assert refined[22, 30] == 255
    assert refined[47, 48] == 0


def test_printed_rule_protection_preserves_horizontal_underline() -> None:
    from app.pipeline.s4_inpaint import detect_printed_rules

    img = np.full((200, 400, 3), 250, dtype=np.uint8)
    # 2px black printed horizontal answer underline
    cv2.line(img, (40, 120), (360, 120), (15, 15, 15), 2)
    rules = detect_printed_rules(img)
    assert rules[120, 200] == 255

    # Even if a noisy probability map accidentally flags the underline at 0.60,
    # refine_mask with image_bgr must keep the uncrossed underline protected!
    noisy_prob = np.zeros((200, 400), dtype=np.uint8)
    noisy_prob[119:122, 40:360] = 160
    refined = refine_mask(noisy_prob, threshold=0.45, dilation_iterations=1, image_bgr=img)
    assert refined[120, 200] == 0


def test_extract_and_apply_keep_regions() -> None:
    from app.pipeline.s4_inpaint import apply_keep_regions, extract_mask_regions

    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[30:60, 30:80] = 255  # Region 1 (top-left)
    mask[180:220, 180:240] = 255  # Region 2 (bottom-right)

    regions, label_map = extract_mask_regions(mask)
    assert len(regions) == 2
    assert regions[0]["id"] == 1 and regions[0]["action"] == "erase"
    assert regions[1]["id"] == 2 and regions[1]["action"] == "erase"

    filtered = apply_keep_regions(mask, label_map, keep_ids={1})
    assert np.count_nonzero(filtered[30:60, 30:80]) == 0
    assert np.count_nonzero(filtered[180:220, 180:240]) > 0


def test_printed_rule_protection_preserves_small_answer_boxes() -> None:
    from app.pipeline.s4_inpaint import detect_printed_rules

    img = np.full((400, 600, 3), 252, dtype=np.uint8)
    # Small fill-in-the-blank rectangular answer box [  ] (64x36 px)
    cv2.rectangle(img, (100, 150), (164, 186), (95, 95, 95), thickness=2)
    # Handwritten vertical stroke inside the box (no 90-deg corner junction)
    cv2.line(img, (132, 158), (132, 178), (110, 110, 110), thickness=2)

    rules = detect_printed_rules(img)
    assert rules[150, 132] == 255, "Top edge of small answer box should be protected"
    assert rules[186, 132] == 255, "Bottom edge of small answer box should be protected"
    assert rules[168, 100] == 255, "Left edge of small answer box should be protected"
    assert rules[168, 164] == 255, "Right edge of small answer box should be protected"
    assert rules[168, 132] == 0, "Standalone handwritten stroke inside box must NOT be protected"


def test_composite_keep_regions_restores_only_kept_region() -> None:
    from app.pipeline.s4_inpaint import composite_keep_regions, extract_mask_regions

    norm = np.full((200, 200, 3), 250, dtype=np.uint8)
    norm[30:55, 30:65] = (30, 40, 210)  # Region 1 (red)
    norm[130:155, 130:165] = (200, 50, 40)  # Region 2 (blue)

    full_inpainted = np.full((200, 200, 3), 250, dtype=np.uint8)  # Both regions erased

    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[30:55, 30:65] = 255
    mask[130:155, 130:165] = 255
    _, label_map = extract_mask_regions(mask)

    composited = composite_keep_regions(norm, full_inpainted, label_map, keep_ids={1})
    assert composited.shape == norm.shape and composited.dtype == np.uint8
    # Region 1 restored to original red ink; Region 2 remains cleanly erased white paper
    assert int(composited[42, 47, 2]) > 180 and int(composited[42, 47, 0]) < 80
    assert int(composited[142, 147].mean()) > 240


def test_line_continuity_opencv_fallback_meets_psnr_and_ssim() -> None:
    clean, annotated, (x1, y1, x2, y2) = _make_underline_crossing_fixture()
    prob_mask = segment_handwriting(annotated, tile_size=512, overlap=64, threshold=0.45)

    inpainted, dilated = inpaint_worksheet(
        annotated,
        prob_mask,
        threshold=0.45,
        dilation_iterations=1,
        backend=LinePreservingOpenCVBackend(),
    )

    assert inpainted.shape == annotated.shape
    assert inpainted.dtype == np.uint8
    assert inpainted.ndim == 3 and inpainted.shape[2] == 3
    assert dilated.shape == annotated.shape[:2]

    clean_roi = clean[y1:y2, x1:x2]
    inpainted_roi = inpainted[y1:y2, x1:x2]

    psnr = peak_signal_noise_ratio(clean_roi, inpainted_roi, data_range=255)
    ssim = structural_similarity(clean_roi, inpainted_roi, channel_axis=2, data_range=255)
    assert psnr > 30.0, f"Expected PSNR > 30 dB on underline ROI, got {psnr:.2f} dB"
    assert ssim > 0.92, f"Expected SSIM > 0.92 on underline ROI, got {ssim:.4f}"


def test_line_continuity_onnx_lama_meets_psnr_and_ssim(lama_model_path: Path | None) -> None:
    if lama_model_path is None:
        pytest.skip("models/lama_fp32.onnx not downloaded")

    clean, annotated, (x1, y1, x2, y2) = _make_underline_crossing_fixture()
    prob_mask = segment_handwriting(annotated, tile_size=512, overlap=64, threshold=0.45)

    inpainted, dilated = inpaint_worksheet(
        annotated,
        prob_mask,
        threshold=0.45,
        dilation_iterations=1,
        backend=OnnxLamaBackend(lama_model_path, device="cpu"),
    )

    assert inpainted.shape == annotated.shape
    assert inpainted.dtype == np.uint8
    assert inpainted.ndim == 3 and inpainted.shape[2] == 3
    assert int(np.count_nonzero(dilated)) > 0

    clean_roi = clean[y1:y2, x1:x2]
    inpainted_roi = inpainted[y1:y2, x1:x2]

    psnr = peak_signal_noise_ratio(clean_roi, inpainted_roi, data_range=255)
    ssim = structural_similarity(clean_roi, inpainted_roi, channel_axis=2, data_range=255)
    assert psnr > 30.0, f"Expected LaMa ONNX PSNR > 30 dB on underline ROI, got {psnr:.2f} dB"
    assert ssim > 0.92, f"Expected LaMa ONNX SSIM > 0.92 on underline ROI, got {ssim:.4f}"
