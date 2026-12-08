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


def test_tilted_answer_box_walls_stay_strictly_separate_from_interior_handwriting() -> None:
    import cv2

    from app.pipeline.s4_inpaint import detect_printed_rules_detailed, refine_mask

    h, w = 800, 1000
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    # Draw thin gray rectangular answer box [  ] and a handwritten 'C' inside near its wall
    cv2.rectangle(img, (320, 260), (420, 360), (115, 115, 115), 2)
    cv2.putText(img, "C", (345, 335), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, (120, 120, 120), 4)

    # Tilt the whole sheet by 1.2 degrees to verify skew-tolerant box wall detection
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), 1.2, 1.0)
    tilted = cv2.warpAffine(img, rot, (w, h), borderValue=(248, 248, 248))

    _, box_borders, box_bboxes = detect_printed_rules_detailed(tilted)
    assert len(box_bboxes) == 1, f"Expected 1 tilted answer box, got {box_bboxes}"
    assert int(np.count_nonzero(box_borders)) > 200

    # Simulate IS-Net falsely assigning prob=250 (and printed=0) to BOTH the box walls and 'C'
    prob = np.zeros((h, w), dtype=np.uint8)
    prob[245:375, 305:435] = 250
    printed = np.zeros((h, w), dtype=np.uint8)

    refined = refine_mask(
        prob,
        threshold=0.55,
        dilation_iterations=2,
        image_bgr=tilted,
        printed_mask=printed,
    )

    # Box perimeter walls must be strictly excluded from the refined mask even at prob=250
    box_wall_masked = int(np.count_nonzero((box_borders > 0) & (refined > 0)))
    assert box_wall_masked == 0, f"Answer box walls leaked into mask: {box_wall_masked} px"
    # Interior handwriting ('C') inside the box must still be masked for erasure
    assert int(np.count_nonzero(refined[285:335, 345:395])) > 1000


def test_circled_question_numbers_and_math_operators_protected() -> None:
    import cv2

    from app.pipeline.s4_inpaint import (
        detect_printed_circled_numbers,
        detect_printed_math_operators,
        detect_printed_rules_detailed,
    )

    h, w = 800, 1200
    img = np.full((h, w, 3), 248, dtype=np.uint8)

    # 1. Printed circled numbers (1) and (2)
    cv2.circle(img, (90, 120), 18, (25, 25, 25), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "1", (82, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)
    cv2.circle(img, (620, 120), 18, (25, 25, 25), 2, lineType=cv2.LINE_AA)
    cv2.putText(img, "2", (612, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)

    # 2. Standalone handwritten '0' (no inner glyph -> must NOT be treated as circled numeral)
    cv2.circle(img, (900, 120), 18, (110, 110, 110), 2, lineType=cv2.LINE_AA)

    # 3. Large irregular hand-drawn circle around an answer (must NOT be protected)
    cv2.ellipse(img, (260, 560), (95, 70), 15, 0, 355, (70, 70, 70), 3)
    cv2.putText(img, "5+4", (225, 570), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)

    # 4. Equation boxes [ ] + [ ] = [ ] with printed '+' and '=' between boxes
    for bx in (180, 380, 580):
        cv2.rectangle(img, (bx, 320), (bx + 120, 400), (95, 95, 95), 2)
    cv2.putText(img, "+", (328, 372), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)
    cv2.putText(img, "=", (528, 372), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3)

    circled = detect_printed_circled_numbers(img)
    assert circled[120, 90] == 255, "Printed circled (1) must be protected"
    assert circled[120, 620] == 255, "Printed circled (2) must be protected"
    assert circled[120, 900] == 0, "Empty handwritten '0' must NOT be protected"
    assert circled[560, 260] == 0, "Large hand-drawn answer circle must NOT be protected"

    _, _, boxes = detect_printed_rules_detailed(img)
    assert len(boxes) == 3
    ops = detect_printed_math_operators(img, boxes)
    assert int(np.count_nonzero(ops[340:380, 320:365])) > 30, (
        "Printed '+' between boxes must be protected"
    )
    assert int(np.count_nonzero(ops[340:380, 520:565])) > 30, (
        "Printed '=' between boxes must be protected"
    )


def test_barrier_aware_region_extraction_and_pastel_banner_fill() -> None:
    import cv2

    from app.pipeline.s4_inpaint import _fill_isolated_paper_strokes, extract_mask_regions

    # 1. Two strokes separated by a thin 2px box wall within group_k must stay separate regions
    mask = np.zeros((700, 700), dtype=np.uint8)
    barrier = np.zeros((700, 700), dtype=np.uint8)
    cv2.rectangle(barrier, (100, 100), (240, 220), 255, 2)
    cv2.rectangle(mask, (180, 140), (237, 180), 255, -1)  # inside box, 3px from right wall
    cv2.rectangle(mask, (243, 140), (290, 180), 255, -1)  # outside box, 3px from right wall

    regions_no_barrier, _ = extract_mask_regions(mask)
    regions_with_barrier, _ = extract_mask_regions(mask, barrier_mask=barrier)
    assert len(regions_no_barrier) == 1
    assert len(regions_with_barrier) == 2

    # 2. Isolated red stroke on a uniform cyan pastel banner fills directly with banner color
    banner = np.full((700, 700, 3), (240, 225, 185), dtype=np.uint8)
    stroke_mask = np.zeros((700, 700), dtype=np.uint8)
    cv2.line(banner, (280, 300), (360, 360), (25, 25, 220), 6)
    cv2.line(stroke_mask, (280, 300), (360, 360), 255, 10)

    filled, remaining = _fill_isolated_paper_strokes(banner, stroke_mask)
    assert int(np.count_nonzero(remaining)) == 0, "Uniform pastel banner stroke should fill directly"
    center_bgr = filled[330, 320]
    assert np.all(np.abs(center_bgr.astype(int) - np.array([240, 225, 185])) <= 4)
