"""Stage 4: Mask refinement, rule protection, region extraction, and LaMa inpainting."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.pipeline.color_context import PageColorContext
from app.pipeline.runtime import DeviceType, create_ort_session
from app.pipeline.s3_segment import (
    compute_tile_starts,
    create_blending_window,
    pad_to_min_tile_size,
)


def detect_printed_rules_detailed(
    image_bgr: np.ndarray,
    color_ctx: PageColorContext | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Detect straight printed rules and rectangular fill-in-the-blank answer boxes ``[ ]``.

    Uses skew-tolerant directional openings (handling +/-2 deg camera/scanner tilt on thin 1-2px
    lines) plus 4-wall rectangular box contour verification so answer-box perimeters are
    completely protected while keeping their interiors open for handwriting erasure.

    Returns:
        Tuple ``(long_rules_u8, box_borders_u8, box_bboxes)`` where masks are 2D uint8 (0/255)
        and ``box_bboxes`` lists ``(x, y, w, h)`` for each verified rectangular answer box.
    """
    h, w = image_bgr.shape[:2]
    min_dim = min(h, w)
    ctx = (
        color_ctx
        if (color_ctx is not None and color_ctx.shape == (h, w))
        else PageColorContext.from_bgr(image_bgr)
    )
    l_ch = ctx.l_ch
    chroma = ctx.chroma

    # Neutral dark/gray ink (covers crisp black underlines and light-gray thin answer-box borders)
    neutral_dark = ((l_ch < 210.0) & (chroma < 15.0)).astype(np.uint8)

    # Skew-tolerant 1px perpendicular tolerance so +/-2 deg tilted 1px lines stay unbroken
    h_tol = cv2.dilate(neutral_dark, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3)), iterations=1)
    v_tol = cv2.dilate(neutral_dark, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)), iterations=1)

    # 1. Long rules (underlines, table borders, section dividers)
    h_len = max(35, int(round(w * 0.042)))
    v_len = max(45, int(round(h * 0.048)))

    h_lines = cv2.morphologyEx(
        h_tol,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)),
    )
    v_lines = cv2.morphologyEx(
        v_tol,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)),
    )
    thick_h = cv2.morphologyEx(
        h_tol,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 11)),
    )
    thick_v = cv2.morphologyEx(
        v_tol,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (11, v_len)),
    )
    long_h = cv2.bitwise_and(cv2.subtract(h_lines, thick_h), neutral_dark)
    long_v = cv2.bitwise_and(cv2.subtract(v_lines, thick_v), neutral_dark)
    long_rules = cv2.bitwise_or(long_h, long_v)

    # 2. Small rectangular fill-in-the-blank answer boxes [  ]:
    box_h_len = max(14, min(int(round(min_dim * 0.032)), int(round(w * 0.020))))
    box_v_len = max(12, min(int(round(min_dim * 0.028)), int(round(h * 0.015))))

    bh = cv2.morphologyEx(
        h_tol, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (box_h_len, 1))
    )
    bv = cv2.morphologyEx(
        v_tol, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, box_v_len))
    )
    t_bh = cv2.morphologyEx(
        h_tol, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (box_h_len, 9))
    )
    t_bv = cv2.morphologyEx(
        v_tol, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, box_v_len))
    )
    thin_bh = cv2.bitwise_and(cv2.subtract(bh, t_bh), neutral_dark)
    thin_bv = cv2.bitwise_and(cv2.subtract(bv, t_bv), neutral_dark)

    # 2a. Corner-connected thin H/V box edges
    k7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    corners = (cv2.dilate(thin_bh, k7) > 0) & (cv2.dilate(thin_bv, k7) > 0)

    box_edges = np.zeros_like(neutral_dark)
    if np.any(corners):
        for seg_map in (thin_bh, thin_bv):
            n_c, lbl_c = cv2.connectedComponents(seg_map, connectivity=8)
            if n_c > 1:
                hit_lbls = np.unique(lbl_c[corners])
                hit_lbls = hit_lbls[hit_lbls > 0]
                if hit_lbls.size > 0:
                    box_edges[np.isin(lbl_c, hit_lbls)] = 1

    # 2b. Full 4-wall rectangular answer-box verification: recovers any wall slightly clipped
    # by handwriting touching the border while leaving the box interior strictly unprotected.
    box_bboxes: list[tuple[int, int, int, int]] = []
    hv_union = cv2.bitwise_or(thin_bh, thin_bv)
    if np.any(hv_union):
        closed_hv = cv2.morphologyEx(
            hv_union,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)),
        )
        contours, _ = cv2.findContours(closed_hv, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        min_bw = max(18, int(round(min_dim * 0.022)))
        min_bh = max(16, int(round(min_dim * 0.020)))
        max_bw = int(round(w * 0.35))
        max_bh = int(round(h * 0.25))

        seen_boxes: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, bw, bh_box = cv2.boundingRect(cnt)
            if bw < min_bw or bh_box < min_bh or bw > max_bw or bh_box > max_bh:
                continue
            aspect = bw / max(1, bh_box)
            if not (0.45 <= aspect <= 4.5):
                continue

            # Deduplicate nested inner/outer contours of the same rectangle
            if any(
                abs(x - sx) <= 6 and abs(y - sy) <= 6 and abs(bw - sbw) <= 10 and abs(bh_box - sbh) <= 10
                for sx, sy, sbw, sbh in seen_boxes
            ):
                continue

            band = max(3, min(7, int(round(min(bw, bh_box) * 0.09))))
            roi_dark = neutral_dark[y : y + bh_box, x : x + bw]

            top_cov = float(np.mean(np.any(roi_dark[:band, :] > 0, axis=0)))
            bot_cov = float(np.mean(np.any(roi_dark[bh_box - band :, :] > 0, axis=0)))
            left_cov = float(np.mean(np.any(roi_dark[:, :band] > 0, axis=1)))
            right_cov = float(np.mean(np.any(roi_dark[:, bw - band :] > 0, axis=1)))
            covs = sorted([top_cov, bot_cov, left_cov, right_cov])

            # Require strong straight border evidence on all 4 sides (allows minor gap on 1 wall)
            if not (covs[0] >= 0.45 and covs[1] >= 0.65 and covs[2] >= 0.72):
                continue

            # Reject solid dark blocks: box interior must be predominantly bright paper
            inset_x = max(band + 1, int(round(bw * 0.16)))
            inset_y = max(band + 1, int(round(bh_box * 0.16)))
            if bw > 2 * inset_x + 2 and bh_box > 2 * inset_y + 2:
                interior_l = l_ch[y + inset_y : y + bh_box - inset_y, x + inset_x : x + bw - inset_x]
                if float(np.percentile(interior_l, 50)) < 175.0:
                    continue

            seen_boxes.append((x, y, bw, bh_box))
            box_bboxes.append((x, y, bw, bh_box))

            # Protect ONLY the thin 4-sided perimeter ring of neutral ink (never interior handwriting)
            ring_t = max(3, min(6, int(round(min(bw, bh_box) * 0.07))))
            perim_mask = np.zeros((bh_box, bw), dtype=np.uint8)
            perim_mask[:ring_t, :] = 1
            perim_mask[bh_box - ring_t :, :] = 1
            perim_mask[:, :ring_t] = 1
            perim_mask[:, bw - ring_t :] = 1
            box_edges[y : y + bh_box, x : x + bw] |= perim_mask & roi_dark

    return (
        (long_rules > 0).astype(np.uint8) * 255,
        (box_edges > 0).astype(np.uint8) * 255,
        box_bboxes,
    )


def detect_printed_rules(image_bgr: np.ndarray) -> np.ndarray:
    """Detect straight neutral-black horizontal/vertical printed rules AND answer boxes ``[ ]``."""
    long_rules, box_borders, _ = detect_printed_rules_detailed(image_bgr)
    return cv2.bitwise_or(long_rules, box_borders)


def detect_printed_circled_numbers(
    image_bgr: np.ndarray,
    color_ctx: PageColorContext | None = None,
) -> np.ndarray:
    """Detect small neutral-black printed circled question numerals (e.g. ``① ② ③ ④ ⑤``).

    Uses ``cv2.RETR_TREE`` contour hierarchy to match only geometrically crisp, small circular
    rings enclosing a centered printed glyph, avoiding hand-drawn answer circles and standalone
    handwritten ``0``/``O`` characters.
    """
    h, w = image_bgr.shape[:2]
    ctx = (
        color_ctx
        if (color_ctx is not None and color_ctx.shape == (h, w))
        else PageColorContext.from_bgr(image_bgr)
    )
    l_ch = ctx.l_ch
    chroma = ctx.chroma

    neutral_dark = ((l_ch < 192.0) & (chroma < 14.0)).astype(np.uint8) * 255
    # Seal 1px anti-aliasing breaks on tiny printed circles without filling their interior hole
    closed = cv2.morphologyEx(
        neutral_dark,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )

    contours, hierarchy = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    circled_mask = np.zeros((h, w), dtype=np.uint8)
    if hierarchy is None or len(contours) == 0:
        return circled_mask

    hier = hierarchy[0]
    min_d = max(12, int(round(w * 0.011)))
    max_d = max(34, min(115, int(round(w * 0.048))))

    for idx, cnt in enumerate(contours):
        first_child = int(hier[idx][2])
        if first_child < 0:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < min_d or bw > max_d or bh < min_d or bh > max_d:
            continue
        aspect = bw / max(1, bh)
        if not (0.80 <= aspect <= 1.25):
            continue

        outer_area = float(cv2.contourArea(cnt))
        outer_perim = float(cv2.arcLength(cnt, True))
        if outer_area < 80.0 or outer_perim <= 0.0:
            continue
        circularity = (4.0 * math.pi * outer_area) / (outer_perim * outer_perim)
        fill_ratio = outer_area / max(1.0, float(bw * bh))
        if circularity < 0.72 or fill_ratio < 0.56:
            continue

        # Find the largest circular inner hole child contour and verify it encloses a digit
        best_hole_idx = -1
        best_hole_area = 0.0
        child = first_child
        while child >= 0:
            c_area = float(cv2.contourArea(contours[child]))
            if c_area > best_hole_area:
                best_hole_area = c_area
                best_hole_idx = child
            child = int(hier[child][0])

        if best_hole_idx < 0 or best_hole_area < 0.28 * outer_area:
            continue

        hole_perim = float(cv2.arcLength(contours[best_hole_idx], True))
        if hole_perim <= 0.0:
            continue
        hole_circ = (4.0 * math.pi * best_hole_area) / (hole_perim * hole_perim)
        if hole_circ < 0.64:
            continue

        # Must contain at least one inner glyph (grandchild contour) inside the circular hole
        grandchild = int(hier[best_hole_idx][2])
        if grandchild < 0:
            continue
        inner_glyph_area = 0.0
        while grandchild >= 0:
            inner_glyph_area += float(cv2.contourArea(contours[grandchild]))
            grandchild = int(hier[grandchild][0])
        if not (0.025 * best_hole_area <= inner_glyph_area <= 0.72 * best_hole_area):
            continue

        # Verify neutral printed ink (reject colored teacher circles)
        roi_dark = neutral_dark[y : y + bh, x : x + bw] > 0
        if not np.any(roi_dark):
            continue
        if float(np.median(chroma[y : y + bh, x : x + bw][roi_dark])) >= 13.0:
            continue

        cv2.drawContours(circled_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    if np.any(circled_mask):
        circled_mask = cv2.dilate(
            circled_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
    return circled_mask


def detect_printed_math_operators(
    image_bgr: np.ndarray,
    box_bboxes: list[tuple[int, int, int, int]],
    color_ctx: PageColorContext | None = None,
) -> np.ndarray:
    """Protect crisp neutral-black printed math operators (``+``, ``-``, ``=``, ``×``, ``÷``)
    situated in the horizontal gaps directly between/adjacent to detected answer boxes."""
    h, w = image_bgr.shape[:2]
    ops_mask = np.zeros((h, w), dtype=np.uint8)
    if not box_bboxes:
        return ops_mask

    ctx = (
        color_ctx
        if (color_ctx is not None and color_ctx.shape == (h, w))
        else PageColorContext.from_bgr(image_bgr)
    )
    l_ch = ctx.l_ch
    chroma = ctx.chroma

    # Crisp dark printed black ink only (excludes lighter graphite pencil and colored pen)
    crisp_black = ((l_ch < 155.0) & (chroma < 12.0)).astype(np.uint8)
    # Exclude the interior & perimeter of boxes themselves
    box_excl = np.zeros((h, w), dtype=np.uint8)
    for bx, by, bw, bh in box_bboxes:
        box_excl[max(0, by - 2) : min(h, by + bh + 2), max(0, bx - 2) : min(w, bx + bw + 2)] = 1
    crisp_outside_boxes = crisp_black & (1 - box_excl)

    # Build horizontal operator search bands right beside every detected answer box
    gap_zones = np.zeros((h, w), dtype=np.uint8)
    for bx, by, bw, bh in box_bboxes:
        reach = max(24, int(round(bw * 0.90)))
        y1 = max(0, by + int(round(bh * 0.08)))
        y2 = min(h, by + bh - int(round(bh * 0.08)))
        gap_zones[y1:y2, max(0, bx - reach) : max(0, bx - 2)] = 1
        gap_zones[y1:y2, min(w, bx + bw + 2) : min(w, bx + bw + reach)] = 1

    cand_ink = crisp_outside_boxes & gap_zones
    if not np.any(cand_ink):
        return ops_mask

    # Group twin bars of '=' / '÷' vertically before component filtering
    max_bh = max(bh for _, _, _, bh in box_bboxes)
    v_join = max(3, min(11, int(round(max_bh * 0.16)) | 1))
    grouped = cv2.morphologyEx(
        cand_ink,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, v_join)),
    )
    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    for lbl in range(1, n_lbl):
        ox = int(stats[lbl, cv2.CC_STAT_LEFT])
        oy = int(stats[lbl, cv2.CC_STAT_TOP])
        ow = int(stats[lbl, cv2.CC_STAT_WIDTH])
        oh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        ocx = ox + ow * 0.5
        ocy = oy + oh * 0.5

        # Match against the nearest aligned answer box to validate compact operator scale
        aligned_bh: int | None = None
        for bx, by, bw, bh in box_bboxes:
            if by <= ocy <= by + bh:
                reach = max(24, int(round(bw * 0.90)))
                if (bx - reach <= ocx <= bx) or (bx + bw <= ocx <= bx + bw + reach):
                    aligned_bh = bh
                    break
        if aligned_bh is None:
            continue

        if ow < 5 or oh < 3:
            continue
        if ow > aligned_bh * 0.85 or oh > aligned_bh * 0.80:
            continue
        # Ensure the ink doesn't continue into a larger stroke outside the gap zone
        comp = lbl_map == lbl
        ops_mask[comp & (cand_ink > 0)] = 255

    if np.any(ops_mask):
        ops_mask = cv2.dilate(
            ops_mask,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
    return ops_mask


def refine_mask_detailed(
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 2,
    min_component_area: int | None = None,
    use_hysteresis: bool = True,
    image_bgr: np.ndarray | None = None,
    printed_mask: np.ndarray | None = None,
    color_ctx: PageColorContext | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Threshold Stage 3 probability map and also return detected answer-box wall barriers.

    Returns:
        Tuple ``(dilated_mask_u8, box_borders_u8 | None)``.
    """
    if prob_mask.dtype != np.uint8:
        raise ValueError(f"Expected uint8 probability mask, got {prob_mask.dtype}")
    if prob_mask.ndim != 2:
        raise ValueError(f"Expected single-channel 2D mask, got shape {prob_mask.shape}")
    if not (0.1 <= threshold <= 0.9):
        raise ValueError(f"threshold must be within [0.1, 0.9], got {threshold}")
    if dilation_iterations < 0:
        raise ValueError("dilation_iterations must be >= 0")

    h, w = prob_mask.shape
    prob_work = prob_mask.copy()

    protected_long: np.ndarray | None = None
    protected_strict: np.ndarray | None = None
    protected_rules: np.ndarray | None = None
    confident_printed: np.ndarray | None = None
    box_borders_u8: np.ndarray | None = None
    l_ch: np.ndarray | None = None
    chroma: np.ndarray | None = None
    ctx: PageColorContext | None = None

    if image_bgr is not None:
        ctx = (
            color_ctx
            if (color_ctx is not None and color_ctx.shape == (h, w))
            else PageColorContext.from_bgr(image_bgr)
        )
        l_ch = ctx.l_ch
        chroma = ctx.chroma

    if printed_mask is not None:
        # Protect glyphs where IS-Net says printed >= 0.45 and printed > handwriting
        confident_printed = (printed_mask >= 115) & (printed_mask > prob_mask)
        if l_ch is not None and chroma is not None:
            # On crisp neutral dark-black printed ink (never light pencil or colored pen),
            # also protect borderline IS-Net printed glyphs so printed text & symbols stay crisp.
            crisp_black_ink = (l_ch < 125.0) & (chroma < 12.0)
            confident_printed = confident_printed | (
                crisp_black_ink & (printed_mask >= 85) & (printed_mask >= (prob_mask * 0.80))
            )
        prob_work[confident_printed] = 0

    if image_bgr is not None and l_ch is not None and chroma is not None:
        long_rules_u8, box_borders_u8, box_bboxes = detect_printed_rules_detailed(
            image_bgr, color_ctx=ctx
        )
        circled_u8 = detect_printed_circled_numbers(image_bgr, color_ctx=ctx)
        ops_u8 = detect_printed_math_operators(image_bgr, box_bboxes, color_ctx=ctx)

        k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        long_guard = cv2.dilate(long_rules_u8, k3, iterations=1) > 0
        box_guard = cv2.dilate(box_borders_u8, k3, iterations=1) > 0

        colored_crossing = (chroma > 16.0) & (l_ch < 230.0)
        strong_hw_only = prob_mask > 225
        if printed_mask is not None:
            strong_hw_only = strong_hw_only & (printed_mask < 26)

        # Answer-box walls, circled question numbers, and math operators between boxes are
        # strictly protected against neutral-ink IS-Net false positives (pierced ONLY by
        # genuine colored pen crossings like red teacher checkmarks).
        protected_strict = (box_guard | (circled_u8 > 0) | (ops_u8 > 0)) & (~colored_crossing)
        protected_long = long_guard & (~colored_crossing) & (~strong_hw_only)
        protected_rules = protected_strict | protected_long
        prob_work[protected_rules] = 0

    high_cutoff = int(round(threshold * 255.0))
    strong = prob_work >= high_cutoff
    if not np.any(strong):
        return np.zeros_like(prob_mask, dtype=np.uint8), box_borders_u8

    if use_hysteresis:
        low_cutoff = int(round(max(0.14, threshold * 0.60) * 255.0))
        weak_u8 = (prob_work >= low_cutoff).astype(np.uint8)
        num_w, labels_w = cv2.connectedComponents(weak_u8, connectivity=8)
        if num_w > 1:
            seed_labels = np.unique(labels_w[strong])
            seed_labels = seed_labels[seed_labels > 0]
            binary = (np.isin(labels_w, seed_labels)).astype(np.uint8) * 255
        else:
            binary = strong.astype(np.uint8) * 255
    else:
        binary = strong.astype(np.uint8) * 255

    # On full-page scans (>= 500k px), drop isolated resolution-scaled dust specks
    if min_component_area is not None:
        min_area = min_component_area
    elif h * w >= 500_000:
        scale = max(w, h) / 1000.0
        min_area = max(14, int(round(16 * scale * scale)))
    else:
        min_area = 0

    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        filtered = np.zeros_like(binary)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == lbl] = 255
        binary = filtered

    if not np.any(binary):
        return np.ascontiguousarray(binary, dtype=np.uint8), box_borders_u8

    # Tight ink-aware stroke halo completion on large pages: absorb immediately adjacent
    # stroke fringe pixels within 2px while staying strictly out of printed rules, boxes & glyphs.
    grown = binary
    if l_ch is not None and dilation_iterations > 0 and max(h, w) >= 900:
        any_ink = l_ch < 210.0
        if protected_rules is not None:
            any_ink = any_ink & (~protected_rules)
        if confident_printed is not None:
            any_ink = any_ink & (~confident_printed)

        near_mask = (
            cv2.dilate(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                iterations=1,
            )
            > 0
        )
        local_ink = ((any_ink & near_mask) | (binary > 0)).astype(np.uint8)
        _, lbl_ink = cv2.connectedComponents(local_ink, connectivity=8)
        ink_seeds = np.unique(lbl_ink[binary > 0])
        ink_seeds = ink_seeds[ink_seeds > 0]
        grown = (np.isin(lbl_ink, ink_seeds)).astype(np.uint8) * 255

    if dilation_iterations == 0:
        return np.ascontiguousarray(grown, dtype=np.uint8), box_borders_u8

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(grown, kernel, iterations=dilation_iterations)

    if confident_printed is not None:
        dilated[confident_printed] = 0

    if protected_strict is not None:
        # Keep answer-box walls, circled question numbers, and printed operators strictly
        # separated from dilated interior handwriting so boxes are never erased or fused.
        dilated[protected_strict] = 0

    if protected_long is not None:
        # Allow dilation across a long underline ONLY right where strong handwriting crosses it
        rule_cross = (
            cv2.dilate(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                iterations=1,
            )
            > 0
        )
        dilated[protected_long & (~rule_cross)] = 0

    return np.ascontiguousarray(dilated, dtype=np.uint8), box_borders_u8


def refine_mask(
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 2,
    min_component_area: int | None = None,
    use_hysteresis: bool = True,
    image_bgr: np.ndarray | None = None,
    printed_mask: np.ndarray | None = None,
    color_ctx: PageColorContext | None = None,
) -> np.ndarray:
    """Threshold Stage 3 probability map with printed-rule/box/text guards, hysteresis, and dilation."""
    dilated, _ = refine_mask_detailed(
        prob_mask=prob_mask,
        threshold=threshold,
        dilation_iterations=dilation_iterations,
        min_component_area=min_component_area,
        use_hysteresis=use_hysteresis,
        image_bgr=image_bgr,
        printed_mask=printed_mask,
        color_ctx=color_ctx,
    )
    return dilated


def extract_mask_regions(
    dilated_mask: np.ndarray,
    keep_ids: set[int] | None = None,
    barrier_mask: np.ndarray | None = None,
) -> tuple[list[dict[str, object]], np.ndarray]:
    """Group nearby detected handwriting strokes into clickable worksheet sections.

    Uses a tight grouping radius and optional ``barrier_mask`` (e.g. detected answer-box walls)
    so strokes on opposite sides of a box border never merge into one region.
    """
    h, w = dilated_mask.shape[:2]
    if not np.any(dilated_mask):
        return [], np.zeros((h, w), dtype=np.uint16)

    keep_set = keep_ids or set()
    # Tight grouping radius: connects fragments of the same handwritten answer without
    # bridging across separate problems or diagrams.
    group_k = max(7, min(15, int(round(w * 0.008)) | 1))
    grouped = cv2.dilate(
        (dilated_mask > 127).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (group_k, group_k)),
        iterations=1,
    )
    if barrier_mask is not None and barrier_mask.shape[:2] == (h, w) and np.any(barrier_mask):
        barrier_wall = cv2.dilate(
            (barrier_mask > 0).astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )
        # Prevent grouping dilation from bridging across printed box borders, while never
        # erasing actual mask pixels that genuinely cross a barrier.
        grouped[(barrier_wall > 0) & (dilated_mask <= 127)] = 0

    num_labels, raw_labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    # Collect non-empty regions, ordered top-to-bottom then left-to-right for stable IDs
    raw_entries: list[tuple[int, int, int, int, int, int]] = []
    for lbl in range(1, num_labels):
        comp_pixels = (raw_labels == lbl) & (dilated_mask > 127)
        ys, xs = np.nonzero(comp_pixels)
        if ys.size == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw = x2 - x1 + 1
        bh = y2 - y1 + 1
        raw_entries.append((lbl, x1, y1, bw, bh, int(ys.size)))

    raw_entries.sort(key=lambda item: (item[2] // max(1, h // 12), item[1]))

    label_map = np.zeros((h, w), dtype=np.uint16)
    regions: list[dict[str, object]] = []
    for new_id, (orig_lbl, x, y, bw, bh, area) in enumerate(raw_entries, start=1):
        label_map[(raw_labels == orig_lbl) & (dilated_mask > 127)] = new_id
        regions.append(
            {
                "id": new_id,
                "x": x,
                "y": y,
                "width": bw,
                "height": bh,
                "area": area,
                "action": "keep" if new_id in keep_set else "erase",
            }
        )

    return regions, label_map


def apply_keep_regions(
    dilated_mask: np.ndarray,
    label_map: np.ndarray,
    keep_ids: set[int] | list[int],
) -> np.ndarray:
    """Zero out pixels belonging to user-selected ``keep_ids`` so they stay untouched."""
    keep_set = {int(rid) for rid in keep_ids}
    if not keep_set:
        return dilated_mask.copy()
    filtered = dilated_mask.copy()
    keep_pixels = np.isin(label_map, list(keep_set))
    filtered[keep_pixels] = 0
    return np.ascontiguousarray(filtered, dtype=np.uint8)


def composite_keep_regions(
    norm_bgr: np.ndarray,
    full_inpainted_bgr: np.ndarray,
    label_map: np.ndarray,
    keep_ids: set[int] | list[int],
) -> np.ndarray:
    """Instantly restore user-kept regions onto the cached full-inpainted image.

    Avoids re-running LaMa ONNX inference when toggling regions between ERASE and KEEP:
    pixels belonging to ``keep_ids`` are softly composited back from ``norm_bgr`` while all
    other regions retain their cached LaMa reconstruction.
    """
    keep_set = {int(rid) for rid in keep_ids}
    if not keep_set:
        return full_inpainted_bgr.copy()

    keep_core = np.isin(label_map, list(keep_set)).astype(np.uint8)
    if not np.any(keep_core):
        return full_inpainted_bgr.copy()

    still_erased = (label_map > 0) & (keep_core == 0)
    # Expand kept mask by 2px (strictly excluding still-erased strokes) to remove any edge seam
    keep_expanded = cv2.dilate(
        keep_core,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    keep_expanded[still_erased] = 0

    alpha = cv2.GaussianBlur(keep_expanded.astype(np.float32), (3, 3), 0)[:, :, None]
    alpha = np.where(keep_core[:, :, None] > 0, 1.0, alpha)
    blended = full_inpainted_bgr.astype(np.float32) * (1.0 - alpha) + norm_bgr.astype(np.float32) * alpha
    return np.ascontiguousarray(np.clip(np.round(blended), 0, 255), dtype=np.uint8)


class InpaintingBackend(ABC):
    """Abstract interface for worksheet background and line inpainting."""

    @abstractmethod
    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Reconstruct masked regions in ``image_bgr`` (HxWx3) using ``binary_mask`` (HxW)."""


def _fill_isolated_paper_strokes(
    image_bgr: np.ndarray,
    binary_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate masked components sitting purely on uniform paper or flat pastel banners.

    Strokes isolated on blank white paper OR uniform flat colored banners (low surrounding
    ring variance and no dark printed ink touching the ring) are filled directly with their
    local ring-median background color (preventing ink bleed/ghosts and avoiding redundant
    LaMa passes). Every stroke touching printed text, underlines, boxes, or color edges is
    returned in ``remaining_mask`` for structural LaMa reconstruction.
    """
    h, w = binary_mask.shape[:2]
    if max(h, w) < 600:
        return image_bgr.copy(), binary_mask.copy()

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    unmasked_dark = (l_ch < 185) & (binary_mask == 0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    remaining_mask = np.zeros_like(binary_mask)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    working = image_bgr.copy()

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        x1, y1 = max(0, x - 6), max(0, y - 6)
        x2, y2 = min(w, x + bw + 6), min(h, y + bh + 6)

        comp = (labels[y1:y2, x1:x2] == lbl).astype(np.uint8) * 255
        roi_mask = binary_mask[y1:y2, x1:x2]
        ring = (cv2.dilate(comp, ring_kernel, iterations=1) > 0) & (roi_mask == 0)
        if int(np.count_nonzero(ring)) < 12:
            remaining_mask[y1:y2, x1:x2][comp > 0] = 255
            continue

        dark_touch = int(np.count_nonzero(ring & unmasked_dark[y1:y2, x1:x2]))
        if dark_touch > 4:
            remaining_mask[y1:y2, x1:x2][comp > 0] = 255
            continue

        roi_img = working[y1:y2, x1:x2]
        ring_bgr = roi_img[ring].astype(np.float32)
        ring_l = l_ch[y1:y2, x1:x2][ring].astype(np.float32)
        ring_std_max = float(np.max(np.std(ring_bgr, axis=0)))
        ring_l_med = float(np.median(ring_l))

        # Accept both clean white paper AND uniform flat pastel panels (low color variance)
        if ring_l_med >= 145.0 and ring_std_max <= 15.0:
            fill_bgr = np.median(ring_bgr, axis=0).astype(np.float32)
            alpha = cv2.GaussianBlur(comp.astype(np.float32) / 255.0, (3, 3), 0)[:, :, None]
            alpha = np.where(comp[:, :, None] > 0, np.maximum(alpha, 0.85), alpha)
            blended = roi_img.astype(np.float32) * (1.0 - alpha) + fill_bgr[None, None, :] * alpha
            working[y1:y2, x1:x2] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
        else:
            remaining_mask[y1:y2, x1:x2][comp > 0] = 255

    return working, remaining_mask


def _cluster_mask_boxes(
    binary_mask: np.ndarray,
    tile_size: int = 512,
    context_pad: int = 40,
) -> list[tuple[int, int, int, int]]:
    """Group masked connected components into minimal covering native-resolution ROI boxes."""
    h, w = binary_mask.shape
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    raw_boxes: list[list[int]] = []
    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        x1 = max(0, x - context_pad)
        y1 = max(0, y - context_pad)
        x2 = min(w, x + bw + context_pad)
        y2 = min(h, y + bh + context_pad)
        raw_boxes.append([x1, y1, x2, y2])

    raw_boxes.sort(key=lambda b: (b[1] // (tile_size // 2), b[0]))
    clusters: list[list[int]] = []

    for box in raw_boxes:
        merged = False
        for cl in clusters:
            nx1 = min(cl[0], box[0])
            ny1 = min(cl[1], box[1])
            nx2 = max(cl[2], box[2])
            ny2 = max(cl[3], box[3])
            if (nx2 - nx1) <= tile_size and (ny2 - ny1) <= tile_size:
                cl[0], cl[1], cl[2], cl[3] = nx1, ny1, nx2, ny2
                merged = True
                break
        if not merged:
            clusters.append(box)

    return [(b[0], b[1], b[2], b[3]) for b in clusters]


class OnnxLamaBackend(InpaintingBackend):
    """Native-resolution LaMa ONNX inpainting (Carve/LaMa-ONNX 512x512 fp32)."""

    def __init__(
        self,
        model_path: str | Path,
        device: DeviceType = "auto",
        tile_size: int = 512,
        overlap: int = 64,
        intra_op_num_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"LaMa ONNX model not found: {self.model_path}")

        self.session = create_ort_session(
            self.model_path,
            device=device,
            intra_op_num_threads=intra_op_num_threads,
        )
        inputs = self.session.get_inputs()
        self.image_input_name = inputs[0].name
        self.mask_input_name = inputs[1].name
        self.output_name = self.session.get_outputs()[0].name
        self.tile_size = tile_size
        self.overlap = overlap

    def _run_tile(self, tile_bgr: np.ndarray, tile_mask: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_tensor = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

        mask_bin = (tile_mask > 127).astype(np.float32)[np.newaxis, np.newaxis, ...]
        output = self.session.run(
            [self.output_name],
            {
                self.image_input_name: img_tensor,
                self.mask_input_name: mask_bin,
            },
        )[0]

        out = np.asarray(output, dtype=np.float32)
        if out.ndim == 4:
            out = out[0]
        out_rgb = np.transpose(out, (1, 2, 0))
        if float(out_rgb.max()) <= 1.5:
            out_rgb = out_rgb * 255.0
        out_rgb = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def _inpaint_tiled_region(self, region_bgr: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
        padded_img, (orig_h, orig_w) = pad_to_min_tile_size(region_bgr, tile_size=self.tile_size)
        padded_mask, _ = pad_to_min_tile_size(region_mask, tile_size=self.tile_size)
        pad_h, pad_w = padded_img.shape[:2]

        window = create_blending_window(tile_size=self.tile_size, overlap=self.overlap)
        window_3c = window[:, :, np.newaxis]
        accum = np.zeros((pad_h, pad_w, 3), dtype=np.float32)
        weight_accum = np.zeros((pad_h, pad_w, 1), dtype=np.float32)

        y_starts = compute_tile_starts(pad_h, self.tile_size, self.overlap)
        x_starts = compute_tile_starts(pad_w, self.tile_size, self.overlap)

        for y in y_starts:
            for x in x_starts:
                tile_img = padded_img[y : y + self.tile_size, x : x + self.tile_size]
                tile_msk = padded_mask[y : y + self.tile_size, x : x + self.tile_size]
                tile_out = self._run_tile(tile_img, tile_msk) if np.any(tile_msk > 127) else tile_img

                accum[y : y + self.tile_size, x : x + self.tile_size] += (
                    tile_out.astype(np.float32) * window_3c
                )
                weight_accum[y : y + self.tile_size, x : x + self.tile_size] += window_3c

        blended = np.clip(accum / np.maximum(weight_accum, 1e-6), 0.0, 255.0).astype(np.uint8)
        return blended[:orig_h, :orig_w]

    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if not np.any(binary_mask):
            return image_bgr.copy()

        # Fill strokes sitting purely on blank white paper first, reserving LaMa for strokes
        # touching printed underlines, boxes, or text (ghost-free + faster on CPU).
        working_img, lama_mask = _fill_isolated_paper_strokes(image_bgr, binary_mask)
        if not np.any(lama_mask):
            mask_bool = (binary_mask > 127)[:, :, np.newaxis]
            return np.ascontiguousarray(np.where(mask_bool, working_img, image_bgr), dtype=np.uint8)

        orig_h, orig_w = working_img.shape[:2]
        if orig_h <= self.tile_size and orig_w <= self.tile_size:
            cropped = self._inpaint_tiled_region(working_img, lama_mask)
            mask_bool = (lama_mask > 127)[:, :, np.newaxis]
            final = np.where(mask_bool, cropped, working_img)
            return np.ascontiguousarray(final, dtype=np.uint8)

        y_starts = compute_tile_starts(orig_h, self.tile_size, self.overlap)
        x_starts = compute_tile_starts(orig_w, self.tile_size, self.overlap)
        non_empty_grid_tiles = sum(
            1
            for y in y_starts
            for x in x_starts
            if np.any(lama_mask[y : y + self.tile_size, x : x + self.tile_size] > 127)
        )

        clusters = _cluster_mask_boxes(lama_mask, tile_size=self.tile_size, context_pad=40)
        cluster_passes = sum(
            len(compute_tile_starts(max(self.tile_size, y2 - y1), self.tile_size, self.overlap))
            * len(compute_tile_starts(max(self.tile_size, x2 - x1), self.tile_size, self.overlap))
            for x1, y1, x2, y2 in clusters
        )

        if non_empty_grid_tiles <= cluster_passes:
            cropped = self._inpaint_tiled_region(working_img, lama_mask)
            mask_bool = (lama_mask > 127)[:, :, np.newaxis]
            return np.ascontiguousarray(np.where(mask_bool, cropped, working_img), dtype=np.uint8)

        canvas = working_img.copy()
        for x1, y1, x2, y2 in clusters:
            bw, bh = x2 - x1, y2 - y1
            if bw <= self.tile_size and bh <= self.tile_size:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                px1 = max(0, min(orig_w - self.tile_size, cx - self.tile_size // 2))
                py1 = max(0, min(orig_h - self.tile_size, cy - self.tile_size // 2))
                px2 = min(orig_w, px1 + self.tile_size)
                py2 = min(orig_h, py1 + self.tile_size)

                patch_img = canvas[py1:py2, px1:px2]
                patch_msk = lama_mask[py1:py2, px1:px2]
                inpainted_patch = self._inpaint_tiled_region(patch_img, patch_msk)

                sub_msk = (patch_msk > 127)[:, :, np.newaxis]
                canvas[py1:py2, px1:px2] = np.where(sub_msk, inpainted_patch, patch_img)
            else:
                roi_img = canvas[y1:y2, x1:x2]
                roi_msk = lama_mask[y1:y2, x1:x2]
                inpainted_roi = self._inpaint_tiled_region(roi_img, roi_msk)
                sub_msk = (roi_msk > 127)[:, :, np.newaxis]
                canvas[y1:y2, x1:x2] = np.where(sub_msk, inpainted_roi, roi_img)

        mask_bool = (lama_mask > 127)[:, :, np.newaxis]
        result = np.where(mask_bool, canvas, working_img)
        return np.ascontiguousarray(result, dtype=np.uint8)


class SimpleLamaBackend(InpaintingBackend):
    """Optional PyTorch simple-lama-inpainting backend."""

    def __init__(self) -> None:
        from simple_lama_inpainting import SimpleLama

        self.simple_lama = SimpleLama()

    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if not np.any(binary_mask):
            return image_bgr.copy()
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        out_pil = self.simple_lama(rgb, binary_mask)
        out_rgb = np.asarray(out_pil, dtype=np.uint8)[: image_bgr.shape[0], : image_bgr.shape[1]]
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        mask_bool = (binary_mask > 127)[:, :, np.newaxis]
        return np.ascontiguousarray(np.where(mask_bool, out_bgr, image_bgr), dtype=np.uint8)


class LinePreservingOpenCVBackend(InpaintingBackend):
    """Structure-aware OpenCV fallback inpainter when neural LaMa weights are unavailable."""

    def __init__(self, inpaint_radius: int = 3, max_line_gap: int = 36) -> None:
        self.inpaint_radius = inpaint_radius
        self.max_line_gap = max_line_gap

    def _bridge_axis_lines(
        self,
        original_bgr: np.ndarray,
        inpainted_bgr: np.ndarray,
        binary_mask: np.ndarray,
        axis: Literal["horizontal", "vertical"],
    ) -> np.ndarray:
        result = inpainted_bgr.copy()
        mask_bool = binary_mask > 127
        if axis == "vertical":
            orig_view = np.transpose(original_bgr, (1, 0, 2))
            res_view = np.transpose(result, (1, 0, 2))
            msk_view = mask_bool.T
        else:
            orig_view = original_bgr
            res_view = result
            msk_view = mask_bool

        _, cols = msk_view.shape
        active_rows = np.flatnonzero(msk_view.any(axis=1))
        for r in active_rows:
            row_mask = msk_view[r]
            padded = np.concatenate(([False], row_mask, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)

            for s, e in zip(starts, ends, strict=True):
                gap_len = e - s
                if gap_len > self.max_line_gap:
                    continue
                left_start = max(0, s - 6)
                right_end = min(cols, e + 6)
                if s - left_start < 3 or right_end - e < 3:
                    continue
                if np.any(row_mask[left_start:s]) or np.any(row_mask[e:right_end]):
                    continue

                left_seg = orig_view[r, left_start:s].astype(np.float32)
                right_seg = orig_view[r, e:right_end].astype(np.float32)
                left_mean = left_seg.mean(axis=0)
                right_mean = right_seg.mean(axis=0)

                left_luma = float(left_mean.mean())
                right_luma = float(right_mean.mean())
                if (
                    left_luma < 140.0
                    and right_luma < 140.0
                    and np.linalg.norm(left_mean - right_mean) < 45.0
                ):
                    if float(left_seg.std()) < 25.0 and float(right_seg.std()) < 25.0:
                        t = np.linspace(0.0, 1.0, gap_len, dtype=np.float32)[:, np.newaxis]
                        interp = (1.0 - t) * left_mean + t * right_mean
                        res_view[r, s:e] = np.clip(np.round(interp), 0, 255).astype(np.uint8)

        return result

    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if not np.any(binary_mask):
            return image_bgr.copy()

        working_img, rem_mask = _fill_isolated_paper_strokes(image_bgr, binary_mask)
        if not np.any(rem_mask):
            mask_bool = (binary_mask > 127)[:, :, np.newaxis]
            return np.ascontiguousarray(np.where(mask_bool, working_img, image_bgr), dtype=np.uint8)

        telea = cv2.inpaint(working_img, rem_mask, self.inpaint_radius, cv2.INPAINT_TELEA)
        reconstructed = self._bridge_axis_lines(working_img, telea, rem_mask, axis="horizontal")
        reconstructed = self._bridge_axis_lines(working_img, reconstructed, rem_mask, axis="vertical")

        mask_bool = (rem_mask > 127)[:, :, np.newaxis]
        return np.ascontiguousarray(np.where(mask_bool, reconstructed, working_img), dtype=np.uint8)


def load_inpainting_backend(
    model_path: str | Path | None = None,
    backend_preference: Literal["auto", "onnx", "simple_lama", "opencv"] = "auto",
    device: DeviceType = "auto",
    intra_op_num_threads: int = 0,
) -> InpaintingBackend:
    """Resolve and instantiate the LaMa ONNX, simple-lama, or OpenCV fallback backend."""
    if backend_preference == "opencv":
        return LinePreservingOpenCVBackend()

    if backend_preference in ("auto", "onnx") and model_path is not None:
        path = Path(model_path)
        if path.exists():
            return OnnxLamaBackend(path, device=device, intra_op_num_threads=intra_op_num_threads)
        if backend_preference == "onnx":
            raise FileNotFoundError(f"Requested ONNX LaMa weights not found: {path}")

    if backend_preference in ("auto", "simple_lama"):
        try:
            return SimpleLamaBackend()
        except ImportError:
            if backend_preference == "simple_lama":
                raise

    return LinePreservingOpenCVBackend()


def inpaint_worksheet(
    image: np.ndarray,
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 2,
    backend: InpaintingBackend | None = None,
    model_path: str | Path | None = None,
    backend_preference: Literal["auto", "onnx", "simple_lama", "opencv"] = "auto",
    device: DeviceType = "auto",
    mask_is_binary: bool = False,
    printed_mask: np.ndarray | None = None,
    color_ctx: PageColorContext | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate the Stage 3 mask and run LaMa inpainting to erase handwriting and restore lines."""
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")
    if prob_mask.shape[:2] != image.shape[:2]:
        raise ValueError(
            f"Mask shape {prob_mask.shape[:2]} does not match image shape {image.shape[:2]}"
        )

    if mask_is_binary:
        dilated_mask = np.where(prob_mask > 127, 255, 0).astype(np.uint8)
    else:
        dilated_mask = refine_mask(
            prob_mask,
            threshold=threshold,
            dilation_iterations=dilation_iterations,
            image_bgr=image,
            printed_mask=printed_mask,
            color_ctx=color_ctx,
        )

    active_backend = backend or load_inpainting_backend(
        model_path=model_path,
        backend_preference=backend_preference,
        device=device,
    )
    inpainted = active_backend.inpaint(image, dilated_mask)
    return np.ascontiguousarray(inpainted, dtype=np.uint8), dilated_mask
