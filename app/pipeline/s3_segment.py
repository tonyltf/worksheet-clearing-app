"""Stage 3: Tile-based semantic handwriting segmentation (IS-Net ONNX / PyTorch / Heuristic)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.pipeline.runtime import DeviceType, create_ort_session


def detect_printed_graphic_zones(image_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Detect printed colored illustrations and uniform pastel shaded panels.

    Returns:
        Tuple ``(solid_illustration_u8, pastel_panel_u8)`` of 2D uint8 masks (0/255):
        - ``solid_illustration_u8``: Thick solid colored artwork (e.g. cartoons, icons,
          juice boxes, milk cartons, colored charts/diagrams) and their enclosed internal
          details. Thin handwritten pen strokes vanish under the morphological opening.
        - ``pastel_panel_u8``: Large uniform pastel shaded container panels (e.g. light-blue
          or light-green boxes, cyan equation banners), with pure-white answer-box cutouts
          excluded so handwriting inside answer boxes is unaffected.
    """
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    scale = max(w, h) / 1000.0
    k_panel = max(15, int(round(19 * scale)) | 1)
    k_fill = max(9, int(round(11 * scale)) | 1)
    k_close_ill = max(21, int(round(27 * scale)) | 1)
    k_close_pan = max(15, int(round(21 * scale)) | 1)
    k_dil = max(7, int(round(11 * scale)) | 1)

    # (A) Large uniform pastel tinted panels (e.g. light-green/blue panels, cyan banners)
    tinted = ((chroma > 6.0) & (l_ch > 145.0)).astype(np.uint8)
    panels = cv2.morphologyEx(
        tinted,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_panel, k_panel)),
    )
    min_panel_area = int(round(900 * scale * scale))
    n_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(panels, connectivity=8)
    clean_panels = np.zeros_like(panels)
    for idx in range(1, n_p):
        if stats_p[idx, cv2.CC_STAT_AREA] >= min_panel_area:
            clean_panels[lbl_p == idx] = 1

    # (B) Thick solid colored illustration shapes (too wide to be thin pen strokes)
    saturated = (chroma > 13.0).astype(np.uint8)
    solid_shapes = cv2.morphologyEx(
        saturated,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fill, k_fill)),
    )
    min_shape_area = int(round(80 * scale * scale))
    n_s, lbl_s, stats_s, _ = cv2.connectedComponentsWithStats(solid_shapes, connectivity=8)
    clean_shapes = np.zeros_like(solid_shapes)
    for idx in range(1, n_s):
        if stats_s[idx, cv2.CC_STAT_AREA] >= min_shape_area:
            clean_shapes[lbl_s == idx] = 1

    if np.any(clean_shapes):
        shape_enclosure = cv2.morphologyEx(
            clean_shapes,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_ill, k_close_ill)),
        )
        shape_enclosure = cv2.dilate(
            shape_enclosure,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)),
            iterations=1,
        )
    else:
        shape_enclosure = clean_shapes

    if np.any(clean_panels):
        # Punch out large pure-white cutouts (white answer boxes inside cyan banners) from panels
        white_cutout = ((l_ch > 232.0) & (chroma < 5.5)).astype(np.uint8)
        k_box_cut = max(9, int(round(13 * scale)) | 1)
        big_white = cv2.morphologyEx(
            white_cutout,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (k_box_cut, k_box_cut)),
        )
        big_white = cv2.dilate(
            big_white, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1
        )
        panel_dil = cv2.dilate(
            clean_panels,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil, k_dil)),
            iterations=1,
        )
        panel_filled = cv2.morphologyEx(
            panel_dil,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close_pan, k_close_pan)),
        )
        panel_filled[big_white > 0] = 0
    else:
        panel_filled = clean_panels

    return (shape_enclosure * 255).astype(np.uint8), (panel_filled * 255).astype(np.uint8)


def _detect_chromatic_pen_strokes(
    tile_bgr: np.ndarray,
    printed_prob: np.ndarray | None = None,
) -> np.ndarray:
    """Estimate smooth probability [0, 1] for thin colored pen/grading strokes (red, blue, green).

    Protects solid colored illustrations, pastel panels, and IS-Net printed glyphs so colored
    diagrams and printed colored headers remain intact per Color-Mode Preservation constraints.
    """
    lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    a_ch = lab[:, :, 1] - 128.0
    b_ch = lab[:, :, 2] - 128.0
    chroma = np.hypot(a_ch, b_ch)

    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    raw_color = np.clip((chroma - 11.0) / 24.0, 0.0, 1.0)
    ink_visibility = np.clip(((255.0 - val) + 0.55 * sat) / 105.0, 0.0, 1.0)
    color_response = raw_color * ink_visibility

    # Distinguish solid colored diagram fills & pastel panels from thin pen strokes
    solid_ill, pastel_panel = detect_printed_graphic_zones(tile_bgr)
    if np.any(solid_ill):
        color_response = color_response * (solid_ill == 0).astype(np.float32)
    if np.any(pastel_panel):
        # Allow only strong contrasting pen strokes (e.g. red checkmark over light-green panel)
        k_med = 13
        bg_lab = cv2.medianBlur(cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB), k_med).astype(np.float32)
        ab_diff = np.hypot(lab[:, :, 1] - bg_lab[:, :, 1], lab[:, :, 2] - bg_lab[:, :, 2])
        suppress_panel = (pastel_panel > 127) & (ab_diff < 32.0)
        color_response[suppress_panel] = 0.0

    if printed_prob is not None:
        # Never override colored printed text/arrows/icons that IS-Net classified as printed
        color_response[printed_prob > 0.30] = 0.0

    return np.clip(color_response, 0.0, 1.0).astype(np.float32)


class SegmentationBackend(ABC):
    """Abstract interface for per-tile handwriting probability estimation."""

    @abstractmethod
    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        """Predict foreground handwriting probability in [0.0, 1.0] for a BGR uint8 tile.

        Args:
            tile_bgr: Array of shape (H, W, 3), dtype uint8 (BGR).

        Returns:
            Float32 array of shape (H, W) with values in [0.0, 1.0], where 1.0 indicates
            handwritten strokes or teacher grading marks and 0.0 indicates paper, printed
            text, printed lines, or colored illustrations.
        """


class OnnxSegmentationBackend(SegmentationBackend):
    """ONNX Runtime inference backend for IS-Net / DeepLabv3+ / U-Net de-handwriting weights.

    Supports both:
    - 4-class IS-Net (``guoguo27/handwriting-segmenter`` fine-tuned from
      ``Inoob/DIS-Handwriting-Remover``): input ``rgb/255 - 0.5``, logits ``[N, 4, H, W]``
      with classes ``{0: bg, 1: printed, 2: handwriting, 3: overlap}`` -> ``p[2] + p[3]``.
    - Standard 1-class / 2-class binary segmentation ONNX models.
    """

    def __init__(
        self,
        model_path: str | Path,
        device: DeviceType = "auto",
        normalize_mode: Literal["auto", "isnet", "zero_one", "imagenet"] = "auto",
        fuse_chromatic_pen: bool = True,
        intra_op_num_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Segmentation ONNX model not found: {self.model_path}")

        self.session = create_ort_session(
            self.model_path,
            device=device,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.input_meta = self.session.get_inputs()[0]
        self.output_meta = self.session.get_outputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.output_meta.name
        self.fuse_chromatic_pen = fuse_chromatic_pen

        # Auto-detect IS-Net normalization (pixel/255 - 0.5)
        if normalize_mode == "auto":
            is_isnet_name = "isnet" in self.model_path.name.lower() or self.output_name == "logits"
            self.normalize_mode: Literal["isnet", "zero_one", "imagenet"] = (
                "isnet" if is_isnet_name else "zero_one"
            )
        else:
            self.normalize_mode = normalize_mode

        shape = self.input_meta.shape
        self.fixed_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self.fixed_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None

    def predict_tile_with_printed(self, tile_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Predict both handwriting probability [0, 1] and optional printed-text probability [0, 1]."""
        orig_h, orig_w = tile_bgr.shape[:2]
        rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)

        if self.fixed_h and self.fixed_w and (orig_h != self.fixed_h or orig_w != self.fixed_w):
            inp_rgb = cv2.resize(rgb, (self.fixed_w, self.fixed_h), interpolation=cv2.INTER_LINEAR)
        else:
            inp_rgb = rgb

        tensor = inp_rgb.astype(np.float32) / 255.0
        if self.normalize_mode == "isnet":
            tensor = tensor - 0.5
        elif self.normalize_mode == "imagenet":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = (tensor - mean) / std

        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]

        prob = np.asarray(raw_out, dtype=np.float32)
        printed_prob: np.ndarray | None = None

        if prob.ndim == 4:
            num_classes = prob.shape[1]
            if num_classes == 4:
                # 4-class IS-Net: {0: bg, 1: printed, 2: handwriting, 3: handwriting-over-print}
                logits = prob[0]
                logits = logits - np.max(logits, axis=0, keepdims=True)
                exp_l = np.exp(logits)
                softmax = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-6)
                printed_prob = np.clip(softmax[1], 0.0, 1.0)
                prob = softmax[2] + softmax[3]
            elif num_classes == 1:
                prob = prob[0, 0]
                if float(prob.min()) < -0.05 or float(prob.max()) > 1.05:
                    prob = 1.0 / (1.0 + np.exp(-np.clip(prob, -20.0, 20.0)))
            else:
                logits = prob[0]
                logits = logits - np.max(logits, axis=0, keepdims=True)
                exp_l = np.exp(logits)
                prob = exp_l[1] / np.maximum(np.sum(exp_l, axis=0), 1e-6)
        elif prob.ndim == 3:
            prob = prob[0]
            if float(prob.min()) < -0.05 or float(prob.max()) > 1.05:
                prob = 1.0 / (1.0 + np.exp(-np.clip(prob, -20.0, 20.0)))

        prob = np.clip(prob, 0.0, 1.0)
        if prob.shape != (orig_h, orig_w):
            prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        if printed_prob is not None and printed_prob.shape != (orig_h, orig_w):
            printed_prob = cv2.resize(printed_prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        if self.fuse_chromatic_pen:
            color_prob = _detect_chromatic_pen_strokes(tile_bgr, printed_prob=printed_prob)
            # Calibrated chromatic boost: catch faint colored pen marks without overriding
            # high user sensitivity thresholds (e.g. 0.80) when IS-Net itself disagrees.
            chromatic_boost = np.where(prob >= 0.25, color_prob, color_prob * 0.65)
            prob = np.maximum(prob, chromatic_boost)

        return (
            np.clip(prob, 0.0, 1.0).astype(np.float32),
            printed_prob.astype(np.float32) if printed_prob is not None else None,
        )

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        prob, _ = self.predict_tile_with_printed(tile_bgr)
        return prob


class TorchSegmentationBackend(SegmentationBackend):
    """PyTorch / TorchScript backend for IS-Net or DeepLabv3+ handwriting weights."""

    def __init__(
        self,
        model_path: str | Path,
        device: DeviceType = "auto",
    ) -> None:
        import torch

        self.torch = torch
        use_gpu = device in ("auto", "cuda", "rocm", "migraphx") and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_gpu else "cpu")
        self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        torch = self.torch
        rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(tensor)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if out.ndim == 4:
                if out.shape[1] == 4:
                    probs = torch.softmax(out, dim=1)
                    out = probs[:, 2] + probs[:, 3]
                elif out.shape[1] == 1:
                    out = out[:, 0]
                else:
                    out = torch.softmax(out, dim=1)[:, 1]
            if float(out.min()) < -0.05 or float(out.max()) > 1.05:
                out = torch.sigmoid(out)
            prob = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return np.clip(prob, 0.0, 1.0)


class HeuristicHandwritingBackend(SegmentationBackend):
    """Chromatic & stroke-width handwriting detector fallback when neural weights are absent.

    Separates colored pen/grading strokes (red, blue, green, magenta) and medium-gray
    graphite pencil strokes from black printed text, horizontal/vertical printed lines,
    and large solid colored illustrations/diagrams without global binary thresholding.
    """

    def __init__(self) -> None:
        self.halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.horiz_line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
        self.vert_line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31))

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        color_prob = _detect_chromatic_pen_strokes(tile_bgr)

        lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_ch = lab[:, :, 0]
        chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

        # Graphite / gray pencil handwriting (neutral chroma, intermediate lightness)
        neutral_mask = chroma < 14.0
        printed_dark_core = ((l_ch < 75.0) & neutral_mask).astype(np.uint8)
        printed_protected = cv2.dilate(printed_dark_core, self.halo_kernel, iterations=1)

        neutral_ink = ((l_ch < 218.0) & neutral_mask).astype(np.uint8)
        horiz_lines = cv2.morphologyEx(neutral_ink, cv2.MORPH_OPEN, self.horiz_line_kernel)
        vert_lines = cv2.morphologyEx(neutral_ink, cv2.MORPH_OPEN, self.vert_line_kernel)
        straight_lines = cv2.dilate(
            cv2.bitwise_or(horiz_lines, vert_lines),
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )

        low_ramp = np.clip((l_ch - 75.0) / 35.0, 0.0, 1.0)
        high_ramp = np.clip((222.0 - l_ch) / 35.0, 0.0, 1.0)
        pencil_prob = (
            low_ramp
            * high_ramp
            * neutral_mask.astype(np.float32)
            * (1.0 - printed_protected.astype(np.float32))
            * (1.0 - straight_lines.astype(np.float32))
            * 0.85
        )
        pencil_prob = (
            cv2.medianBlur((pencil_prob * 255.0).astype(np.uint8), 3).astype(np.float32) / 255.0
        )

        combined = np.maximum(color_prob, pencil_prob)
        return np.clip(combined, 0.0, 1.0).astype(np.float32)


def create_blending_window(tile_size: int, overlap: int) -> np.ndarray:
    """Build a 2D separable Hann-tapered blending weight map to prevent tile seam artifacts."""
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0 or overlap * 2 >= tile_size:
        raise ValueError(f"overlap ({overlap}) must satisfy 0 <= 2 * overlap < tile_size ({tile_size})")

    weights_1d = np.ones(tile_size, dtype=np.float32)
    if overlap > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap, dtype=np.float32)))
        ramp = 0.05 + 0.95 * ramp
        weights_1d[:overlap] = ramp
        weights_1d[-overlap:] = ramp[::-1]

    return np.outer(weights_1d, weights_1d).astype(np.float32)


def compute_tile_starts(dim: int, tile_size: int, overlap: int) -> list[int]:
    """Compute minimal overlapping tile start positions covering [0, dim) without gaps."""
    if dim <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, dim - tile_size + 1, stride))
    if starts[-1] != dim - tile_size:
        starts.append(dim - tile_size)
    return starts


def pad_to_min_tile_size(image: np.ndarray, tile_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad image only if smaller than tile_size so every tile has exact (tile_size, tile_size)."""
    height, width = image.shape[:2]
    pad_bottom = max(0, tile_size - height)
    pad_right = max(0, tile_size - width)

    if pad_bottom == 0 and pad_right == 0:
        return image, (height, width)

    border_mode = (
        cv2.BORDER_REFLECT_101 if pad_bottom < height and pad_right < width else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=border_mode,
    )
    return padded, (height, width)


def pad_to_tile_multiple(image: np.ndarray, tile_size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Pad image on bottom/right to exact multiples of tile_size without any downscaling."""
    height, width = image.shape[:2]
    padded_h = max(tile_size, int(math.ceil(height / tile_size)) * tile_size)
    padded_w = max(tile_size, int(math.ceil(width / tile_size)) * tile_size)

    pad_bottom = padded_h - height
    pad_right = padded_w - width

    if pad_bottom == 0 and pad_right == 0:
        return image, (height, width)

    border_mode = (
        cv2.BORDER_REFLECT_101 if pad_bottom < height and pad_right < width else cv2.BORDER_REPLICATE
    )
    padded = cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_bottom,
        left=0,
        right=pad_right,
        borderType=border_mode,
    )
    return padded, (height, width)


def load_segmentation_backend(
    model_path: str | Path | None = None,
    device: DeviceType = "auto",
    intra_op_num_threads: int = 0,
) -> SegmentationBackend:
    """Instantiate the appropriate segmentation backend based on available model weights."""
    if model_path is not None:
        path = Path(model_path)
        if path.exists():
            suffix = path.suffix.lower()
            if suffix == ".onnx":
                return OnnxSegmentationBackend(
                    path, device=device, intra_op_num_threads=intra_op_num_threads
                )
            if suffix in {".pt", ".pth"}:
                return TorchSegmentationBackend(path, device=device)
    return HeuristicHandwritingBackend()


def segment_handwriting_detailed(
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    threshold: float = 0.45,
    backend: SegmentationBackend | None = None,
    model_path: str | Path | None = None,
    device: DeviceType = "auto",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run tiled segmentation and return ``(handwriting_prob_u8, printed_prob_u8 | None)``."""
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")
    if not (0.1 <= threshold <= 0.9):
        raise ValueError(f"threshold must be within [0.1, 0.9], got {threshold}")

    active_backend = backend or load_segmentation_backend(model_path=model_path, device=device)

    effective_tile = tile_size
    if (
        isinstance(active_backend, OnnxSegmentationBackend)
        and active_backend.fixed_h is None
        and tile_size == 512
        and min(image.shape[:2]) >= 1024
    ):
        effective_tile = 1024

    padded, (orig_h, orig_w) = pad_to_min_tile_size(image, tile_size=effective_tile)
    pad_h, pad_w = padded.shape[:2]

    window = create_blending_window(tile_size=effective_tile, overlap=overlap)
    prob_accum = np.zeros((pad_h, pad_w), dtype=np.float32)
    printed_accum: np.ndarray | None = None
    weight_accum = np.zeros((pad_h, pad_w), dtype=np.float32)

    y_starts = compute_tile_starts(pad_h, effective_tile, overlap)
    x_starts = compute_tile_starts(pad_w, effective_tile, overlap)

    for y in y_starts:
        for x in x_starts:
            tile = padded[y : y + effective_tile, x : x + effective_tile]
            if isinstance(active_backend, OnnxSegmentationBackend):
                tile_prob, tile_printed = active_backend.predict_tile_with_printed(tile)
            else:
                tile_prob, tile_printed = active_backend.predict_tile(tile), None

            if tile_prob.shape != (effective_tile, effective_tile):
                raise RuntimeError(
                    f"Segmentation backend returned shape {tile_prob.shape}, "
                    f"expected {(effective_tile, effective_tile)}"
                )
            prob_accum[y : y + effective_tile, x : x + effective_tile] += tile_prob * window
            if tile_printed is not None:
                if printed_accum is None:
                    printed_accum = np.zeros((pad_h, pad_w), dtype=np.float32)
                printed_accum[y : y + effective_tile, x : x + effective_tile] += tile_printed * window
            weight_accum[y : y + effective_tile, x : x + effective_tile] += window

    denom = np.maximum(weight_accum, 1e-6)
    cropped = np.clip((prob_accum / denom)[:orig_h, :orig_w], 0.0, 1.0)
    prob_u8 = np.ascontiguousarray(np.round(cropped * 255.0).astype(np.uint8), dtype=np.uint8)

    printed_u8: np.ndarray | None = None
    if printed_accum is not None:
        cropped_prt = np.clip((printed_accum / denom)[:orig_h, :orig_w], 0.0, 1.0)
        printed_u8 = np.ascontiguousarray(np.round(cropped_prt * 255.0).astype(np.uint8), dtype=np.uint8)

    # Full-page printed colored graphic & pastel panel protection:
    # Prevents IS-Net from mistaking colored cartoon illustrations (milk cartons, juice boxes,
    # icons) or pastel shaded graphic panels/banners for colored pen or highlighter marks.
    solid_ill, pastel_panel = detect_printed_graphic_zones(image)
    if np.any(solid_ill) or np.any(pastel_panel):
        prob_u8 = prob_u8.copy()
        if np.any(solid_ill):
            prob_u8[solid_ill > 127] = 0
        if np.any(pastel_panel):
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
            l_ch = lab[:, :, 0]
            scale = max(orig_w, orig_h) / 1000.0
            k_med = max(11, min(31, int(round(17 * scale)) | 1))
            bg_lab = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), k_med).astype(np.float32)
            local_l_drop = bg_lab[:, :, 0] - l_ch
            local_ab_diff = np.hypot(lab[:, :, 1] - bg_lab[:, :, 1], lab[:, :, 2] - bg_lab[:, :, 2])

            # Inside pastel panels, suppress flat pastel fill and printed panel borders/arrows,
            # while still letting high-contrast thin strokes (e.g. red checkmarks / dark pencil)
            # drawn across a pastel panel pass through.
            panel_bool = pastel_panel > 127
            panel_edge = (
                cv2.morphologyEx(
                    pastel_panel,
                    cv2.MORPH_GRADIENT,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                )
                > 0
            )
            flat_or_same_hue = panel_bool & (local_ab_diff < 32.0) & (local_l_drop < 24.0)
            panel_border_outline = panel_edge & (local_ab_diff < 36.0) & (local_l_drop < 52.0)
            prob_u8[flat_or_same_hue | panel_border_outline] = 0
            if printed_u8 is not None:
                prob_u8[panel_bool & (printed_u8 > 55)] = 0

    return prob_u8, printed_u8


def segment_handwriting(
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    threshold: float = 0.45,
    backend: SegmentationBackend | None = None,
    model_path: str | Path | None = None,
    device: DeviceType = "auto",
    return_binary: bool = False,
) -> np.ndarray:
    """Run native-resolution overlapping tiled handwriting segmentation.

    Never downscales the full image. Slices into overlapping ``tile_size`` tiles
    (512 or 1024 px, ``overlap = 64`` px) with Hann blending weights and stitches back
    to exact original ``(H, W)`` dimensions.
    """
    prob_u8, _ = segment_handwriting_detailed(
        image=image,
        tile_size=tile_size,
        overlap=overlap,
        threshold=threshold,
        backend=backend,
        model_path=model_path,
        device=device,
    )
    if return_binary:
        cutoff = int(round(threshold * 255.0))
        return np.where(prob_u8 >= cutoff, 255, 0).astype(np.uint8)

    return prob_u8
