"""Stage 4: Mask dilation and LaMa generative inpainting for line & background reconstruction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from app.pipeline.s3_segment import compute_tile_starts, create_blending_window, pad_to_tile_multiple


def refine_mask(
    prob_mask: np.ndarray,
    threshold: float = 0.45,
    dilation_iterations: int = 1,
) -> np.ndarray:
    """Threshold Stage 3 probability map and dilate with a 3x3 elliptical kernel.

    Captures faint pencil/ink halos around segmented handwriting strokes prior to inpainting.
    """
    if prob_mask.dtype != np.uint8:
        raise ValueError(f"Expected uint8 probability mask, got {prob_mask.dtype}")
    if prob_mask.ndim != 2:
        raise ValueError(f"Expected single-channel 2D mask, got shape {prob_mask.shape}")
    if not (0.1 <= threshold <= 0.9):
        raise ValueError(f"threshold must be within [0.1, 0.9], got {threshold}")
    if dilation_iterations < 0:
        raise ValueError("dilation_iterations must be >= 0")

    cutoff = int(round(threshold * 255.0))
    binary = np.where(prob_mask >= cutoff, 255, 0).astype(np.uint8)

    if dilation_iterations == 0 or not np.any(binary):
        return np.ascontiguousarray(binary, dtype=np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(binary, kernel, iterations=dilation_iterations)
    return np.ascontiguousarray(dilated, dtype=np.uint8)


class InpaintingBackend(ABC):
    """Abstract interface for worksheet background and line inpainting."""

    @abstractmethod
    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        """Reconstruct masked regions in ``image_bgr`` (HxWx3) using ``binary_mask`` (HxW)."""


class OnnxLamaBackend(InpaintingBackend):
    """Native-resolution tiled LaMa ONNX inpainting (Carve/LaMa-ONNX 512x512 fp32).

    Never downscales high-resolution worksheets: slices large pages into 512x512 overlapping
    tiles and runs LaMa ONLY on tiles containing masked handwriting pixels, blending results
    and compositing strictly inside the mask so unmasked printed text stays pixel-exact.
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

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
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
        # NCHW -> HWC
        out_rgb = np.transpose(out, (1, 2, 0))
        if float(out_rgb.max()) <= 1.5:
            out_rgb = out_rgb * 255.0
        out_rgb = np.clip(out_rgb, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)

    def inpaint(self, image_bgr: np.ndarray, binary_mask: np.ndarray) -> np.ndarray:
        if not np.any(binary_mask):
            return image_bgr.copy()

        padded_img, (orig_h, orig_w) = pad_to_tile_multiple(image_bgr, tile_size=self.tile_size)
        padded_mask, _ = pad_to_tile_multiple(binary_mask, tile_size=self.tile_size)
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
                if np.any(tile_msk > 127):
                    tile_out = self._run_tile(tile_img, tile_msk)
                else:
                    tile_out = tile_img

                accum[y : y + self.tile_size, x : x + self.tile_size] += (
                    tile_out.astype(np.float32) * window_3c
                )
                weight_accum[y : y + self.tile_size, x : x + self.tile_size] += window_3c

        blended = np.clip(accum / np.maximum(weight_accum, 1e-6), 0.0, 255.0).astype(np.uint8)
        cropped = blended[:orig_h, :orig_w]

        # Composite strictly within masked regions to guarantee unmasked text/lines stay intact
        mask_bool = (binary_mask > 127)[:, :, np.newaxis]
        result = np.where(mask_bool, cropped, image_bgr)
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

        rows, cols = msk_view.shape
        # Identify rows that actually have masked pixels
        active_rows = np.flatnonzero(msk_view.any(axis=1))
        for r in active_rows:
            row_mask = msk_view[r]
            # Find contiguous masked spans along this row
            padded = np.concatenate(([False], row_mask, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)

            for s, e in zip(starts, ends, strict=True):
                gap_len = e - s
                if gap_len > self.max_line_gap:
                    continue
                # Need unmasked anchor segments of at least 4 px on both left and right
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

                # Confirm both sides belong to a consistent dark printed line (not bright paper)
                left_luma = float(left_mean.mean())
                right_luma = float(right_mean.mean())
                if (
                    left_luma < 140.0
                    and right_luma < 140.0
                    and np.linalg.norm(left_mean - right_mean) < 45.0
                ):
                    # Also check the line is locally consistent (low variance along anchor segments)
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
    dilation_iterations: int = 1,
    backend: InpaintingBackend | None = None,
    model_path: str | Path | None = None,
    backend_preference: Literal["auto", "onnx", "simple_lama", "opencv"] = "auto",
    device: Literal["cpu", "cuda"] = "cpu",
    mask_is_binary: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Dilate the Stage 3 mask and run LaMa inpainting to erase handwriting and restore lines.

    Args:
        image: Stage 2 normalized BGR uint8 image ``(H, W, 3)``.
        prob_mask: Stage 3 probability map ``(H, W)`` uint8 (or pre-dilated binary mask if
            ``mask_is_binary=True``).
        threshold: Sensitivity threshold in ``[0.1, 0.9]`` (default 0.45).
        dilation_iterations: Number of 3x3 elliptical dilation passes (1 or 2).
        backend: Optional pre-initialized ``InpaintingBackend``.
        model_path: Optional path to ``lama_fp32.onnx``.
        backend_preference: Backend selection policy (``"auto"``, ``"onnx"``, ``"simple_lama"``,
            or ``"opencv"``).
        device: Inference device (``"cpu"`` or ``"cuda"``).
        mask_is_binary: If True, skips thresholding/dilation and treats ``prob_mask`` as ready.

    Returns:
        Tuple of ``(inpainted_bgr_uint8, dilated_binary_mask_uint8)``.
    """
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
