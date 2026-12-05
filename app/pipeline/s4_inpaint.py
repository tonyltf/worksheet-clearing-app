"""Stage 4: Mask dilation and LaMa generative inpainting for line & background reconstruction."""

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


def refine_mask(
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 2,
    min_component_area: int | None = None,
    use_hysteresis: bool = True,
) -> np.ndarray:
    """Threshold Stage 3 probability map with hysteresis stroke completion and 3x3 dilation.

    Uses dual-threshold hysteresis so partially detected handwritten strokes (e.g. thick
    pencil or Chinese characters whose core exceeds ``threshold`` while adjacent edges sit
    around ``0.55 * threshold``) are fully enclosed without adding isolated false positives
    on printed text.
    """
    if prob_mask.dtype != np.uint8:
        raise ValueError(f"Expected uint8 probability mask, got {prob_mask.dtype}")
    if prob_mask.ndim != 2:
        raise ValueError(f"Expected single-channel 2D mask, got shape {prob_mask.shape}")
    if not (0.1 <= threshold <= 0.9):
        raise ValueError(f"threshold must be within [0.1, 0.9], got {threshold}")
    if dilation_iterations < 0:
        raise ValueError("dilation_iterations must be >= 0")

    high_cutoff = int(round(threshold * 255.0))
    strong = prob_mask >= high_cutoff

    if not np.any(strong):
        return np.zeros_like(prob_mask, dtype=np.uint8)

    if use_hysteresis:
        low_cutoff = int(round(max(0.12, threshold * 0.55) * 255.0))
        weak_u8 = (prob_mask >= low_cutoff).astype(np.uint8)
        num_w, labels_w = cv2.connectedComponents(weak_u8, connectivity=8)
        if num_w > 1:
            # Keep only weak components that contain at least one confident strong pixel
            seed_labels = np.unique(labels_w[strong])
            seed_labels = seed_labels[seed_labels > 0]
            binary = (np.isin(labels_w, seed_labels)).astype(np.uint8) * 255
        else:
            binary = strong.astype(np.uint8) * 255
    else:
        binary = strong.astype(np.uint8) * 255

    # On full-page scans (>= 500k px), drop isolated sub-12px noise specks so empty margins
    # don't waste LaMa inference passes or erase punctuation dots.
    h, w = binary.shape
    min_area = min_component_area if min_component_area is not None else (12 if h * w >= 500_000 else 0)
    if min_area > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        filtered = np.zeros_like(binary)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
                filtered[labels == lbl] = 255
        binary = filtered

    if dilation_iterations == 0 or not np.any(binary):
        return np.ascontiguousarray(binary, dtype=np.uint8)

    # On high-res scans (>= 1200px) where pencil/pen strokes are wider (6-12px), scale effective
    # dilation slightly so dark anti-aliased stroke rims don't leak past the mask border.
    effective_iters = dilation_iterations
    if max(h, w) >= 1200 and dilation_iterations >= 2:
        effective_iters = dilation_iterations + 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(binary, kernel, iterations=effective_iters)
    return np.ascontiguousarray(dilated, dtype=np.uint8)


class InpaintingBackend(ABC):
    """Abstract interface for worksheet background and line inpainting."""

    @abstractmethod
    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Reconstruct masked regions in ``image_bgr`` (HxWx3) using ``binary_mask`` (HxW)."""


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

    # Sort top-to-bottom, left-to-right and greedily pack nearby strokes into 512x512 windows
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
    """Native-resolution LaMa ONNX inpainting (Carve/LaMa-ONNX 512x512 fp32).

    Never downscales high-resolution worksheets:
    - Packs sparse handwriting strokes into minimal 512x512 native-resolution patches (or
      overlapping 512x512 tiles for clusters larger than 512px) so CPU inference is fast while
      keeping every pixel at 1:1 native resolution.
    - Composites strictly inside the mask so unmasked printed text stays pixel-exact.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: Literal["cpu", "cuda"] = "cpu",
        tile_size: int = 512,
        overlap: int = 64,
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

        orig_h, orig_w = image_bgr.shape[:2]
        if orig_h <= self.tile_size and orig_w <= self.tile_size:
            cropped = self._inpaint_tiled_region(image_bgr, binary_mask)
            mask_bool = (binary_mask > 127)[:, :, np.newaxis]
            return np.ascontiguousarray(np.where(mask_bool, cropped, image_bgr), dtype=np.uint8)

        # Count how many 512x512 passes a tight grid vs clustered ROI patches would require
        y_starts = compute_tile_starts(orig_h, self.tile_size, self.overlap)
        x_starts = compute_tile_starts(orig_w, self.tile_size, self.overlap)
        non_empty_grid_tiles = sum(
            1
            for y in y_starts
            for x in x_starts
            if np.any(binary_mask[y : y + self.tile_size, x : x + self.tile_size] > 127)
        )

        clusters = _cluster_mask_boxes(binary_mask, tile_size=self.tile_size, context_pad=40)
        cluster_passes = sum(
            len(compute_tile_starts(max(self.tile_size, y2 - y1), self.tile_size, self.overlap))
            * len(compute_tile_starts(max(self.tile_size, x2 - x1), self.tile_size, self.overlap))
            for x1, y1, x2, y2 in clusters
        )

        if non_empty_grid_tiles <= cluster_passes:
            cropped = self._inpaint_tiled_region(image_bgr, binary_mask)
            mask_bool = (binary_mask > 127)[:, :, np.newaxis]
            return np.ascontiguousarray(np.where(mask_bool, cropped, image_bgr), dtype=np.uint8)

        canvas = image_bgr.copy()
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
                patch_msk = binary_mask[py1:py2, px1:px2]
                inpainted_patch = self._inpaint_tiled_region(patch_img, patch_msk)

                sub_msk = (patch_msk > 127)[:, :, np.newaxis]
                canvas[py1:py2, px1:px2] = np.where(sub_msk, inpainted_patch, patch_img)
            else:
                roi_img = canvas[y1:y2, x1:x2]
                roi_msk = binary_mask[y1:y2, x1:x2]
                inpainted_roi = self._inpaint_tiled_region(roi_img, roi_msk)
                sub_msk = (roi_msk > 127)[:, :, np.newaxis]
                canvas[y1:y2, x1:x2] = np.where(sub_msk, inpainted_roi, roi_img)

        mask_bool = (binary_mask > 127)[:, :, np.newaxis]
        result = np.where(mask_bool, canvas, image_bgr)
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
    """Structure-aware OpenCV fallback inpainter when neural LaMa weights are unavailable.

    Runs OpenCV Telea inpainting and then bridges broken horizontal/vertical printed lines
    (such as answer underlines and table grids) across narrow masked crossings.
    """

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
        """Restore continuous straight printed lines broken by a narrow crossing mask."""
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

        telea = cv2.inpaint(image_bgr, binary_mask, self.inpaint_radius, cv2.INPAINT_TELEA)
        reconstructed = self._bridge_axis_lines(image_bgr, telea, binary_mask, axis="horizontal")
        reconstructed = self._bridge_axis_lines(image_bgr, reconstructed, binary_mask, axis="vertical")

        mask_bool = (binary_mask > 127)[:, :, np.newaxis]
        return np.ascontiguousarray(np.where(mask_bool, reconstructed, image_bgr), dtype=np.uint8)


def load_inpainting_backend(
    model_path: str | Path | None = None,
    backend_preference: Literal["auto", "onnx", "simple_lama", "opencv"] = "auto",
    device: Literal["cpu", "cuda"] = "cpu",
) -> InpaintingBackend:
    """Resolve and instantiate the LaMa ONNX, simple-lama, or OpenCV fallback backend."""
    if backend_preference == "opencv":
        return LinePreservingOpenCVBackend()

    if backend_preference in ("auto", "onnx") and model_path is not None:
        path = Path(model_path)
        if path.exists():
            return OnnxLamaBackend(path, device=device)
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
        )

    active_backend = backend or load_inpainting_backend(
        model_path=model_path,
        backend_preference=backend_preference,
        device=device,
    )
    inpainted = active_backend.inpaint(image, dilated_mask)
    return np.ascontiguousarray(inpainted, dtype=np.uint8), dilated_mask
