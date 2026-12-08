"""Optional ONNX semantic document layout prior (DocLayout-YOLO compatible).

When ``models/layout_doc.onnx`` (or ``doclayout_yolo.onnx``) is present, detects semantic
``figure`` and ``title`` regions once per page so Stage 3 can protect B&W/grayscale cartoons,
3D geometry diagrams, charts, and colored printed headings without brittle chroma heuristics.
Gracefully disabled with zero overhead when no layout model is present.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.pipeline.runtime import DeviceType, create_ort_session

# Standard DocLayout-YOLO DocStructBench class IDs
_FIGURE_CLASS_IDS = {3}  # figure
_TITLE_CLASS_IDS = {0, 4, 6}  # title, figure_caption, table_caption


@dataclass(frozen=True)
class LayoutMasks:
    """Semantic page-level layout prior masks (0/255 uint8) aligned to full native resolution."""

    figure_mask: np.ndarray
    title_mask: np.ndarray


class DocLayoutPrior:
    """Base interface for semantic page layout priors."""

    def predict_masks(self, image_bgr: np.ndarray) -> LayoutMasks:
        """Return ``LayoutMasks(figure_mask, title_mask)`` aligned to ``image_bgr``."""
        raise NotImplementedError


class OnnxDocLayoutPrior(DocLayoutPrior):
    """ONNX Runtime runner for DocLayout-YOLO (YOLOv10/YOLO layout models)."""

    def __init__(
        self,
        model_path: str | Path,
        device: DeviceType = "auto",
        conf_threshold: float = 0.25,
        intra_op_num_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Layout ONNX model not found: {self.model_path}")
        self.conf_threshold = float(conf_threshold)
        self.session = create_ort_session(
            self.model_path,
            device=device,
            intra_op_num_threads=intra_op_num_threads,
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 1024
        self.input_w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 1024

    def _letterbox(self, rgb: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        orig_h, orig_w = rgb.shape[:2]
        scale = min(self.input_w / max(1, orig_w), self.input_h / max(1, orig_h))
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pad_x = (self.input_w - new_w) // 2
        pad_y = (self.input_h - new_h) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, scale, pad_x, pad_y

    def _parse_detections(
        self,
        raw: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: int,
        pad_y: int,
    ) -> list[tuple[int, int, int, int, float, int]]:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            return []

        boxes: list[tuple[int, int, int, int, float, int]] = []
        # Format A: post-NMS YOLOv10 output [N, 6] -> (x1, y1, x2, y2, score, cls_id)
        if arr.shape[1] == 6:
            for row in arr:
                score = float(row[4])
                if score < self.conf_threshold:
                    continue
                cls_id = int(round(float(row[5])))
                x1 = int(round(max(0.0, (float(row[0]) - pad_x) / scale)))
                y1 = int(round(max(0.0, (float(row[1]) - pad_y) / scale)))
                x2 = int(round(min(float(orig_w), (float(row[2]) - pad_x) / scale)))
                y2 = int(round(min(float(orig_h), (float(row[3]) - pad_y) / scale)))
                if x2 > x1 + 4 and y2 > y1 + 4:
                    boxes.append((x1, y1, x2, y2, score, cls_id))
            return boxes

        # Format B: raw YOLO output [4+C, N] or [N, 4+C] (cx, cy, w, h, class_scores...)
        if arr.shape[0] < arr.shape[1] and arr.shape[0] >= 5:
            arr = arr.T
        if arr.shape[1] >= 5:
            cls_scores = arr[:, 4:]
            cls_ids = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(arr)), cls_ids]
            keep = scores >= self.conf_threshold
            for row, sc, cid in zip(arr[keep], scores[keep], cls_ids[keep], strict=True):
                cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                x1 = int(round(max(0.0, (cx - bw * 0.5 - pad_x) / scale)))
                y1 = int(round(max(0.0, (cy - bh * 0.5 - pad_y) / scale)))
                x2 = int(round(min(float(orig_w), (cx + bw * 0.5 - pad_x) / scale)))
                y2 = int(round(min(float(orig_h), (cy + bh * 0.5 - pad_y) / scale)))
                if x2 > x1 + 4 and y2 > y1 + 4:
                    boxes.append((x1, y1, x2, y2, float(sc), int(cid)))
        return boxes

    def predict_masks(self, image_bgr: np.ndarray) -> LayoutMasks:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        canvas, scale, pad_x, pad_y = self._letterbox(rgb)
        tensor = np.transpose(canvas.astype(np.float32) / 255.0, (2, 0, 1))[np.newaxis, ...]
        raw = self.session.run(None, {self.input_name: tensor})[0]

        figure_mask = np.zeros((h, w), dtype=np.uint8)
        title_mask = np.zeros((h, w), dtype=np.uint8)
        for x1, y1, x2, y2, _score, cls_id in self._parse_detections(
            raw, orig_w=w, orig_h=h, scale=scale, pad_x=pad_x, pad_y=pad_y
        ):
            if cls_id in _FIGURE_CLASS_IDS:
                figure_mask[y1:y2, x1:x2] = 255
            elif cls_id in _TITLE_CLASS_IDS:
                title_mask[y1:y2, x1:x2] = 255
        return LayoutMasks(figure_mask=figure_mask, title_mask=title_mask)


def load_layout_prior(
    model_path: str | Path | None = None,
    device: DeviceType = "auto",
    intra_op_num_threads: int = 0,
) -> DocLayoutPrior | None:
    """Load optional ONNX document layout prior when weights are present, else return None."""
    if model_path is None:
        return None
    path = Path(model_path)
    if not path.exists():
        return None
    return OnnxDocLayoutPrior(path, device=device, intra_op_num_threads=intra_op_num_threads)
