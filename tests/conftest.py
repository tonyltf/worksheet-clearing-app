"""Shared synthetic worksheet fixtures for isolated stage and end-to-end tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


def make_clean_worksheet(
    width: int = 760, height: int = 980
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Generate a synthetic worksheet with printed text, a colored diagram, and 2px underlines.

    Returns:
        Tuple of ``(clean_bgr_uint8, regions_dict)`` where ``regions_dict`` holds bounding
        boxes ``(x1, y1, x2, y2)`` for ``underline_1``, ``underline_2``, ``diagram``, ``printed_text``.
    """
    canvas = np.full((height, width, 3), (244, 246, 248), dtype=np.uint8)

    # Solid colored illustration/header banner (must be preserved in color_clean mode!)
    diag_box = (40, 35, width - 40, 125)
    cv2.rectangle(canvas, (diag_box[0], diag_box[1]), (diag_box[2], diag_box[3]), (195, 130, 35), -1)
    cv2.putText(
        canvas,
        "GRADE 5 MATHEMATICS WORKSHEET",
        (65, 92),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Colored green geometry diagram block on the right side
    green_box = (width - 210, 165, width - 50, 295)
    cv2.rectangle(canvas, (green_box[0], green_box[1]), (green_box[2], green_box[3]), (70, 170, 65), -1)

    # Printed black questions
    cv2.putText(
        canvas,
        "1. Solve: 14 + 28 =",
        (55, 230),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "2. Solve: 9 x 7 =",
        (55, 420),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "3. Explain your reasoning:",
        (55, 610),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    # Crisp 2px black horizontal answer underlines
    cv2.line(canvas, (350, 235), (520, 235), (15, 15, 15), 2)
    cv2.line(canvas, (330, 425), (660, 425), (15, 15, 15), 2)
    cv2.line(canvas, (55, 700), (width - 60, 700), (15, 15, 15), 2)
    cv2.line(canvas, (55, 780), (width - 60, 780), (15, 15, 15), 2)

    regions = {
        "diagram": diag_box,
        "green_block": green_box,
        "printed_text": (50, 195, 340, 250),
        "underline_1": (350, 220, 520, 250),
        "underline_2": (330, 410, 660, 440),
        "underline_3": (55, 685, width - 60, 715),
    }
    return canvas, regions


def add_handwriting_and_grading(clean_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlay blue pen answers, red teacher marks, and gray pencil scribbles onto a worksheet."""
    img = clean_bgr.copy()
    gt_mask = np.zeros(clean_bgr.shape[:2], dtype=np.uint8)

    # Blue pen answer crossing underline_1
    pts_blue_1 = np.array([[375, 205], [390, 245], [415, 210], [435, 242], [460, 215]], dtype=np.int32)
    cv2.polylines(img, [pts_blue_1], False, (210, 75, 25), 4, cv2.LINE_AA)
    cv2.polylines(gt_mask, [pts_blue_1], False, 255, 4)

    # Blue pen answer crossing underline_2
    pts_blue_2 = np.array([[380, 395], [410, 438], [450, 400], [485, 435], [530, 405]], dtype=np.int32)
    cv2.polylines(img, [pts_blue_2], False, (205, 65, 20), 4, cv2.LINE_AA)
    cv2.polylines(gt_mask, [pts_blue_2], False, 255, 4)

    # Red teacher checkmark and grading mark
    pts_red_check = np.array([[565, 215], [585, 245], [635, 180]], dtype=np.int32)
    cv2.polylines(img, [pts_red_check], False, (35, 35, 225), 5, cv2.LINE_AA)
    cv2.polylines(gt_mask, [pts_red_check], False, 255, 5)

    # Red grading circle near bottom
    cv2.circle(img, (620, 560), 42, (30, 30, 220), 4, cv2.LINE_AA)
    cv2.circle(gt_mask, (620, 560), 42, 255, 4)

    # Graphite pencil strokes across underline_3
    pts_pencil = np.array([[150, 675], [185, 712], [230, 682], [275, 714], [320, 684]], dtype=np.int32)
    cv2.polylines(img, [pts_pencil], False, (148, 148, 148), 4, cv2.LINE_AA)
    cv2.polylines(gt_mask, [pts_pencil], False, 255, 4)

    return img, gt_mask


def apply_shadow_and_tint(image_bgr: np.ndarray) -> np.ndarray:
    """Apply uneven diagonal shadow illumination and warm yellow lighting tint."""
    h, w = image_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Smooth illumination falloff from top-left (1.0) to bottom-right shadow (0.48)
    shadow = 1.0 - 0.52 * (0.55 * (xx / max(1, w - 1)) + 0.45 * (yy / max(1, h - 1)))
    # Warm tungsten paper tint: attenuate blue channel slightly
    tint = np.array([0.84, 0.94, 1.0], dtype=np.float32).reshape(1, 1, 3)
    shaded = image_bgr.astype(np.float32) * shadow[:, :, np.newaxis] * tint
    return np.clip(np.round(shaded), 0, 255).astype(np.uint8)


def place_on_desk_with_perspective(page_bgr: np.ndarray) -> np.ndarray:
    """Warp a worksheet page onto a darker desk background at an angled perspective (>45% area)."""
    ph, pw = page_bgr.shape[:2]
    bg_w = int(pw * 1.35)
    bg_h = int(ph * 1.32)

    # Dark wood-toned desk background
    desk = np.full((bg_h, bg_w, 3), (42, 54, 68), dtype=np.uint8)

    src_pts = np.array(
        [[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]],
        dtype=np.float32,
    )
    dst_pts = np.array(
        [
            [bg_w * 0.16, bg_h * 0.10],
            [bg_w * 0.87, bg_h * 0.14],
            [bg_w * 0.83, bg_h * 0.91],
            [bg_w * 0.11, bg_h * 0.87],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_page = cv2.warpPerspective(page_bgr, matrix, (bg_w, bg_h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(
        np.full((ph, pw), 255, dtype=np.uint8),
        matrix,
        (bg_w, bg_h),
        flags=cv2.INTER_NEAREST,
    )
    out = np.where(mask[:, :, np.newaxis] > 0, warped_page, desk)
    return np.ascontiguousarray(out, dtype=np.uint8)


@pytest.fixture()
def synthetic_worksheet_bundle() -> dict[str, object]:
    """Full synthetic test bundle with clean, annotated, shadowed, and perspective-angled variants."""
    clean, regions = make_clean_worksheet()
    annotated, gt_mask = add_handwriting_and_grading(clean)
    shadowed = apply_shadow_and_tint(annotated)
    angled = place_on_desk_with_perspective(shadowed)
    return {
        "clean": clean,
        "annotated": annotated,
        "gt_mask": gt_mask,
        "shadowed": shadowed,
        "angled": angled,
        "regions": regions,
    }


@pytest.fixture()
def lama_model_path() -> Path | None:
    """Return path to local LaMa ONNX weights if downloaded."""
    candidate = Path(__file__).resolve().parent.parent / "models" / "lama_fp32.onnx"
    return candidate if candidate.exists() else None
