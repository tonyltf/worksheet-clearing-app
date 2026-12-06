"""Stage 4: Mask refinement, rule protection, region extraction, and LaMa inpainting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.pipeline.s3_segment import (
    compute_tile_starts,
    create_blending_window,
    pad_to_min_tile_size,
)


def detect_printed_rules(image_bgr: np.ndarray) -> np.ndarray:
    """Detect thin, straight, neutral-black horizontal/vertical printed rules.

    Protects answer underlines, fill-in-the-blank box edges, section dividers, and table
    grids from being mistakenly erased during handwriting segmentation and hysteresis.
    """
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    neutral_dark = ((l_ch < 175.0) & (chroma < 14.0)).astype(np.uint8)

    h_len = max(35, int(round(w * 0.042)))
    v_len = max(45, int(round(h * 0.048)))

    h_lines = cv2.morphologyEx(
        neutral_dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)),
    )
    v_lines = cv2.morphologyEx(
        neutral_dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)),
    )
    # Exclude thick dark bars (> 9px thick) so printed rules are strictly thin lines
    thick_h = cv2.morphologyEx(
        neutral_dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 9)),
    )
    thick_v = cv2.morphologyEx(
        neutral_dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (9, v_len)),
    )
    rules = cv2.bitwise_or(cv2.subtract(h_lines, thick_h), cv2.subtract(v_lines, thick_v))
    return (rules > 0).astype(np.uint8) * 255


def refine_mask(
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 2,
    min_component_area: int | None = None,
    use_hysteresis: bool = True,
    image_bgr: np.ndarray | None = None,
    printed_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Threshold Stage 3 probability map with printed-rule protection, hysteresis, and dilation.

    1. Guards straight printed underlines/box edges before hysteresis so hysteresis never
       walks along an answer underline (while still allowing colored/crossing strokes at
       intersections).
    2. Uses dual-threshold hysteresis + optional ink-aware halo completion so detected
       handwriting strokes are completely enclosed without dark fringes.
    3. Protects high-confidence printed text glyphs from halo growth when IS-Net's printed
       class map is available.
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

    protected_rules: np.ndarray | None = None
    confident_printed: np.ndarray | None = None
    l_ch: np.ndarray | None = None

    if image_bgr is not None:
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_ch = lab[:, :, 0]
        chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

        rules_raw = detect_printed_rules(image_bgr)
        rules_guard = (
            cv2.dilate(
                rules_raw,
                cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
                iterations=1,
            )
            > 0
        )
        colored_crossing = (chroma > 15.0) & (l_ch < 230.0)
        strong_hw_only = prob_mask > 220
        if printed_mask is not None:
            strong_hw_only = strong_hw_only & (printed_mask < 26)
            confident_printed = (printed_mask > 184) & (prob_mask < 40)

        protected_rules = rules_guard & (~colored_crossing) & (~strong_hw_only)
        prob_work[protected_rules] = 0

    high_cutoff = int(round(threshold * 255.0))
    strong = prob_work >= high_cutoff
    if not np.any(strong):
        return np.zeros_like(prob_mask, dtype=np.uint8)

    if use_hysteresis:
        low_cutoff = int(round(max(0.12, threshold * 0.52) * 255.0))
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

    # On full-page scans (>= 500k px), drop isolated sub-12px dust specks
    min_area = min_component_area if min_component_area is not None else (12 if h * w >= 500_000 else 0)
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        filtered = np.zeros_like(binary)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == lbl] = 255
        binary = filtered

    if not np.any(binary):
        return np.ascontiguousarray(binary, dtype=np.uint8)

    # Ink-aware stroke halo completion on large pages: absorb immediately adjacent non-paper
    # stroke fringe pixels within 3px while staying strictly out of printed rules & glyphs.
    grown = binary
    if l_ch is not None and dilation_iterations > 0 and max(h, w) >= 900:
        any_ink = l_ch < 215.0
        if protected_rules is not None:
            any_ink = any_ink & (~protected_rules)
        if confident_printed is not None:
            any_ink = any_ink & (~confident_printed)

        near_mask = (
            cv2.dilate(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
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
        return np.ascontiguousarray(grown, dtype=np.uint8)

    effective_iters = dilation_iterations
    if max(h, w) >= 1200 and dilation_iterations >= 2:
        effective_iters = dilation_iterations + 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(grown, kernel, iterations=effective_iters)

    if confident_printed is not None:
        dilated[confident_printed] = 0

    if protected_rules is not None:
        # Allow dilation across a printed rule ONLY right where strong handwriting crosses it
        rule_cross = (
            cv2.dilate(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                iterations=1,
            )
            > 0
        )
        dilated[protected_rules & (~rule_cross)] = 0

    return np.ascontiguousarray(dilated, dtype=np.uint8)


def extract_mask_regions(
    dilated_mask: np.ndarray,
    keep_ids: set[int] | None = None,
) -> tuple[list[dict[str, object]], np.ndarray]:
    """Group nearby detected handwriting strokes into clickable worksheet sections.

    Returns:
        Tuple of ``(regions_list, label_map_uint16)`` where each region dict has keys
        ``id, x, y, width, height, area, action`` and ``label_map`` assigns every masked
        pixel to its integer ``region_id`` (``0`` for background).
    """
    h, w = dilated_mask.shape[:2]
    if not np.any(dilated_mask):
        return [], np.zeros((h, w), dtype=np.uint16)

    keep_set = keep_ids or set()
    # Group nearby strokes belonging to the same handwritten word/answer/circle
    group_k = max(15, min(33, int(round(w * 0.022)) | 1))
    grouped = cv2.dilate(
        (dilated_mask > 127).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (group_k, group_k)),
        iterations=1,
    )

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


class InpaintingBackend(ABC):
    """Abstract interface for worksheet background and line inpainting."""

    @abstractmethod
    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Reconstruct masked regions in ``image_bgr`` (HxWx3) using ``binary_mask`` (HxW)."""


def _fill_isolated_paper_strokes(
    image_bgr: np.ndarray,
    binary_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate masked components sitting purely on clean white paper from those touching print.

    Strokes isolated on blank paper are filled with smooth local paper background (preventing
    dark ink ghosts and avoiding redundant LaMa passes), while every stroke touching printed
    text, underlines, or boxes is returned in ``remaining_mask`` for LaMa reconstruction.
    """
    h, w = binary_mask.shape[:2]
    if max(h, w) < 600:
        return image_bgr.copy(), binary_mask.copy()

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    unmasked_dark = (lab[:, :, 0] < 185) & (binary_mask == 0)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    paper_fill_mask = np.zeros_like(binary_mask)
    remaining_mask = np.zeros_like(binary_mask)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        x1, y1 = max(0, x - 4), max(0, y - 4)
        x2, y2 = min(w, x + bw + 4), min(h, y + bh + 4)

        comp = (labels[y1:y2, x1:x2] == lbl).astype(np.uint8) * 255
        ring = (cv2.dilate(comp, ring_kernel, iterations=1) > 0) & (comp == 0)
        dark_touch = int(np.count_nonzero(ring & unmasked_dark[y1:y2, x1:x2]))
        if dark_touch <= 4:
            paper_fill_mask[y1:y2, x1:x2][comp > 0] = 255
        else:
            remaining_mask[y1:y2, x1:x2][comp > 0] = 255

    working = image_bgr.copy()
    if np.any(paper_fill_mask):
        bg_est = cv2.medianBlur(cv2.dilate(working, np.ones((9, 9), dtype=np.uint8)), 31)
        alpha = cv2.GaussianBlur(paper_fill_mask.astype(np.float32) / 255.0, (3, 3), 0)[:, :, None]
        blended = working.astype(np.float32) * (1.0 - alpha) + bg_est.astype(np.float32) * alpha
        working = np.clip(np.round(blended), 0, 255).astype(np.uint8)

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
        device: Literal["cpu", "cuda"] = "cpu",
        tile_size: int = 512,
        overlap: int = 64,
        intra_op_num_threads: int = 0,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"LaMa ONNX model not found: {self.model_path}")

        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_num_threads
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_opts, providers=providers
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
    device: Literal["cpu", "cuda"] = "cpu",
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
    device: Literal["cpu", "cuda"] = "cpu",
    mask_is_binary: bool = False,
    printed_mask: np.ndarray | None = None,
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
        )

    active_backend = backend or load_inpainting_backend(
        model_path=model_path,
        backend_preference=backend_preference,
        device=device,
    )
    inpainted = active_backend.inpaint(image, dilated_mask)
    return np.ascontiguousarray(inpainted, dtype=np.uint8), dilated_mask
