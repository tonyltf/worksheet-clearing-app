"""Stage 3: Tile-based semantic handwriting segmentation (ONNX / PyTorch / Heuristic backends)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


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
    """ONNX Runtime inference backend for IS-Net / DeepLabv3+ / U-Net de-handwriting weights."""

    def __init__(
        self,
        model_path: str | Path,
        device: Literal["cpu", "cuda"] = "cpu",
        normalize_imagenet: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Segmentation ONNX model not found: {self.model_path}")

        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_meta = self.session.get_inputs()[0]
        self.input_name = self.input_meta.name
        self.output_name = self.session.get_outputs()[0].name
        self.normalize_imagenet = normalize_imagenet

        # Determine whether the ONNX model expects a fixed spatial size
        shape = self.input_meta.shape
        self.fixed_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        self.fixed_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        orig_h, orig_w = tile_bgr.shape[:2]
        rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)

        if self.fixed_h and self.fixed_w and (orig_h != self.fixed_h or orig_w != self.fixed_w):
            inp_rgb = cv2.resize(rgb, (self.fixed_w, self.fixed_h), interpolation=cv2.INTER_LINEAR)
        else:
            inp_rgb = rgb

        tensor = inp_rgb.astype(np.float32) / 255.0
        if self.normalize_imagenet:
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            tensor = (tensor - mean) / std

        # HWC -> NCHW
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]

        # Normalize output shape to (H, W)
        prob = np.asarray(raw_out, dtype=np.float32)
        if prob.ndim == 4:
            if prob.shape[1] == 1:
                prob = prob[0, 0]
            else:
                # Multi-class logits: softmax foreground class 1
                logits = prob[0]
                logits = logits - np.max(logits, axis=0, keepdims=True)
                exp_l = np.exp(logits)
                prob = exp_l[1] / np.maximum(np.sum(exp_l, axis=0), 1e-6)
        elif prob.ndim == 3:
            prob = prob[0]

        # If model outputs raw logits outside [0, 1], apply sigmoid
        if float(prob.min()) < -0.05 or float(prob.max()) > 1.05:
            prob = 1.0 / (1.0 + np.exp(-np.clip(prob, -20.0, 20.0)))

        prob = np.clip(prob, 0.0, 1.0)
        if prob.shape != (orig_h, orig_w):
            prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return prob.astype(np.float32)


class TorchSegmentationBackend(SegmentationBackend):
    """PyTorch / TorchScript backend for IS-Net or DeepLabv3+ handwriting weights."""

    def __init__(
        self,
        model_path: str | Path,
        device: Literal["cpu", "cuda"] = "cpu",
    ) -> None:
        import torch

        self.torch = torch
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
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
                out = out[:, 0] if out.shape[1] == 1 else torch.softmax(out, dim=1)[:, 1]
            if float(out.min()) < -0.05 or float(out.max()) > 1.05:
                out = torch.sigmoid(out)
            prob = out.squeeze(0).detach().cpu().numpy().astype(np.float32)
        return np.clip(prob, 0.0, 1.0)


class HeuristicHandwritingBackend(SegmentationBackend):
    """Chromatic & stroke-width handwriting detector for CPU/weightless operation.

    Separates colored pen/grading strokes (red, blue, green, magenta) and medium-gray
    graphite pencil strokes from black printed text, horizontal/vertical printed lines,
    and large solid colored illustrations/diagrams without global binary thresholding.
    """

    def __init__(self, max_stroke_width: int = 23) -> None:
        self.solid_region_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max_stroke_width, max_stroke_width)
        )
        self.halo_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.horiz_line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (31, 1))
        self.vert_line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 31))

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

        l_ch = lab[:, :, 0]
        a_ch = lab[:, :, 1] - 128.0
        b_ch = lab[:, :, 2] - 128.0
        chroma = np.hypot(a_ch, b_ch)

        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        # 1. Colored ink (red teacher marks, blue/green/purple pen)
        # Soft chroma activation in [0, 1]
        raw_color = np.clip((chroma - 10.0) / 28.0, 0.0, 1.0)
        # Suppress very faint paper cast while keeping vivid pen strokes
        ink_visibility = np.clip(((255.0 - val) + 0.55 * sat) / 110.0, 0.0, 1.0)
        color_response = raw_color * ink_visibility

        # Distinguish large solid colored diagram fills / banners from thin-medium pen strokes.
        # Opening with a large disk isolates regions thicker than ~23 px (illustrations/headers).
        solid_color_mask = cv2.morphologyEx(
            (color_response > 0.25).astype(np.uint8),
            cv2.MORPH_OPEN,
            self.solid_region_kernel,
        )
        if np.any(solid_color_mask):
            solid_color_mask = cv2.dilate(
                solid_color_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                iterations=1,
            )
            color_prob = color_response * (1.0 - solid_color_mask.astype(np.float32))
        else:
            color_prob = color_response

        # 2. Graphite / gray pencil handwriting (neutral chroma, intermediate lightness)
        neutral_mask = chroma < 14.0
        # Crisp black printed ink cores (printed fonts, dark answer underlines, tables)
        printed_dark_core = ((l_ch < 75.0) & neutral_mask).astype(np.uint8)
        printed_protected = cv2.dilate(printed_dark_core, self.halo_kernel, iterations=1)

        # Also protect straight printed horizontal/vertical lines (including lighter gray grids)
        neutral_ink = ((l_ch < 218.0) & neutral_mask).astype(np.uint8)
        horiz_lines = cv2.morphologyEx(neutral_ink, cv2.MORPH_OPEN, self.horiz_line_kernel)
        vert_lines = cv2.morphologyEx(neutral_ink, cv2.MORPH_OPEN, self.vert_line_kernel)
        straight_lines = cv2.dilate(
            cv2.bitwise_or(horiz_lines, vert_lines),
            cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            iterations=1,
        )

        # Smooth triangular response centered on graphite pencil luminance (~145 in OpenCV LAB L)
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

        # Avoid flagging tiny single-pixel compression noise in graphite pass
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
        # Half-Hann cosine taper over the overlap margin, floored at 0.05 for outer border stability
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap, dtype=np.float32)))
        ramp = 0.05 + 0.95 * ramp
        weights_1d[:overlap] = ramp
        weights_1d[-overlap:] = ramp[::-1]

    window_2d = np.outer(weights_1d, weights_1d).astype(np.float32)
    return window_2d


def compute_tile_starts(padded_dim: int, tile_size: int, overlap: int) -> list[int]:
    """Compute overlapping tile start positions covering [0, padded_dim) without gaps."""
    if padded_dim <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, padded_dim - tile_size + 1, stride))
    if starts[-1] != padded_dim - tile_size:
        starts.append(padded_dim - tile_size)
    return starts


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
    device: Literal["cpu", "cuda"] = "cpu",
) -> SegmentationBackend:
    """Instantiate the appropriate segmentation backend based on available model weights."""
    if model_path is not None:
        path = Path(model_path)
        if path.exists():
            suffix = path.suffix.lower()
            if suffix == ".onnx":
                return OnnxSegmentationBackend(path, device=device)
            if suffix in {".pt", ".pth"}:
                return TorchSegmentationBackend(path, device=device)
    return HeuristicHandwritingBackend()


def segment_handwriting(
    image: np.ndarray,
    tile_size: int = 512,
    overlap: int = 64,
    threshold: float = 0.45,
    backend: SegmentationBackend | None = None,
    model_path: str | Path | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
    return_binary: bool = False,
) -> np.ndarray:
    """Run native-resolution overlapping tiled handwriting segmentation.

    Never downscales the full image. Pads to multiples of ``tile_size`` (512 or 1024 px),
    slices with ``overlap`` (64 px) and Hann blending weights, and stitches back to exact
    original ``(H, W)`` dimensions.

    Args:
        image: Stage 2 normalized BGR uint8 image ``(H, W, 3)``.
        tile_size: Tile size in pixels (default 512; e.g. 512 or 1024).
        overlap: Overlap between adjacent tiles in pixels (default 64).
        threshold: Sensitivity threshold in ``[0.1, 0.9]`` (default 0.45). Used when
            ``return_binary=True`` and validated for downstream Stage 4.
        backend: Optional pre-initialized ``SegmentationBackend``.
        model_path: Optional path to ``.onnx`` or ``.pth`` weights.
        device: Inference device (``"cpu"`` or ``"cuda"``).
        return_binary: If True, returns thresholded binary mask (0 or 255); otherwise returns
            a continuous single-channel probability mask (0-255, uint8).

    Returns:
        Single-channel uint8 array of shape ``(H, W)``.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image, got {image.dtype}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel BGR image, got shape {image.shape}")
    if not (0.1 <= threshold <= 0.9):
        raise ValueError(f"threshold must be within [0.1, 0.9], got {threshold}")

    active_backend = backend or load_segmentation_backend(model_path=model_path, device=device)
    padded, (orig_h, orig_w) = pad_to_tile_multiple(image, tile_size=tile_size)
    pad_h, pad_w = padded.shape[:2]

    window = create_blending_window(tile_size=tile_size, overlap=overlap)
    prob_accum = np.zeros((pad_h, pad_w), dtype=np.float32)
    weight_accum = np.zeros((pad_h, pad_w), dtype=np.float32)

    y_starts = compute_tile_starts(pad_h, tile_size, overlap)
    x_starts = compute_tile_starts(pad_w, tile_size, overlap)

    for y in y_starts:
        for x in x_starts:
            tile = padded[y : y + tile_size, x : x + tile_size]
            tile_prob = active_backend.predict_tile(tile)
            if tile_prob.shape != (tile_size, tile_size):
                raise RuntimeError(
                    f"Segmentation backend returned shape {tile_prob.shape}, "
                    f"expected {(tile_size, tile_size)}"
                )
            prob_accum[y : y + tile_size, x : x + tile_size] += tile_prob * window
            weight_accum[y : y + tile_size, x : x + tile_size] += window

    stitched = prob_accum / np.maximum(weight_accum, 1e-6)
    cropped = np.clip(stitched[:orig_h, :orig_w], 0.0, 1.0)
    prob_u8 = np.round(cropped * 255.0).astype(np.uint8)

    if return_binary:
        cutoff = int(round(threshold * 255.0))
        return np.where(prob_u8 >= cutoff, 255, 0).astype(np.uint8)

    return np.ascontiguousarray(prob_u8, dtype=np.uint8)
