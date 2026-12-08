"""Isolated unit tests for Stage 3: Tile-based semantic handwriting segmentation."""

from __future__ import annotations

import numpy as np
import pytest

from app.pipeline.s2_illumination import normalize_illumination
from app.pipeline.s3_segment import (
    SegmentationBackend,
    create_blending_window,
    segment_handwriting,
)


class _RecordingBackend(SegmentationBackend):
    """Test backend that records every tile shape and returns a smooth constant field."""

    def __init__(self, fill_value: float = 0.6) -> None:
        self.fill_value = fill_value
        self.seen_shapes: list[tuple[int, int, int]] = []

    def predict_tile(self, tile_bgr: np.ndarray) -> np.ndarray:
        self.seen_shapes.append(tile_bgr.shape)
        return np.full(tile_bgr.shape[:2], self.fill_value, dtype=np.float32)


def test_tiled_inference_preserves_resolution_and_has_no_seams() -> None:
    # Non-multiple dimensions spanning multiple 512x512 tiles with 64px overlap
    img = np.full((740, 680, 3), 240, dtype=np.uint8)
    backend = _RecordingBackend(fill_value=0.72)

    mask = segment_handwriting(img, tile_size=512, overlap=64, backend=backend)

    assert mask.shape == (740, 680)
    assert mask.dtype == np.uint8
    assert mask.ndim == 2
    # Must invoke tiled inference strictly at 512x512 (never downscaled full image)
    assert len(backend.seen_shapes) >= 4
    assert all(shape == (512, 512, 3) for shape in backend.seen_shapes)
    # Hann overlap blending of a uniform field must be completely seam-free
    expected = int(round(0.72 * 255))
    assert np.all(np.abs(mask.astype(np.int16) - expected) <= 1)


def test_segmentation_detects_handwriting_and_preserves_printed_elements(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    shadowed = synthetic_worksheet_bundle["shadowed"]
    gt_mask = synthetic_worksheet_bundle["gt_mask"]
    regions = synthetic_worksheet_bundle["regions"]
    assert isinstance(shadowed, np.ndarray)
    assert isinstance(gt_mask, np.ndarray)
    assert isinstance(regions, dict)

    normalized = normalize_illumination(shadowed)
    prob_mask = segment_handwriting(normalized, tile_size=512, overlap=64, threshold=0.45)

    assert prob_mask.shape == normalized.shape[:2]
    assert prob_mask.dtype == np.uint8
    assert prob_mask.ndim == 2

    # Handwritten strokes (blue pen, red teacher marks, graphite pencil) should be strongly detected
    gt_pixels = prob_mask[gt_mask > 0]
    assert float((gt_pixels >= 115).mean()) > 0.75

    # Printed black text region (no handwriting) should remain overwhelmingly background (< 3% FP)
    px1, py1, px2, py2 = regions["printed_text"]
    printed_crop = prob_mask[py1:py2, px1:px2]
    assert float((printed_crop >= 115).mean()) < 0.03

    # Solid colored diagram interior must NOT be mistakenly erased as handwriting
    gx1, gy1, gx2, gy2 = regions["green_block"]
    diagram_interior = prob_mask[gy1 + 15 : gy2 - 15, gx1 + 15 : gx2 - 15]
    assert float((diagram_interior >= 115).mean()) < 0.05


def test_sensitivity_threshold_controls_binary_mask_aggressiveness(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    annotated = synthetic_worksheet_bundle["annotated"]
    assert isinstance(annotated, np.ndarray)

    aggressive = segment_handwriting(annotated, threshold=0.2, return_binary=True)
    conservative = segment_handwriting(annotated, threshold=0.8, return_binary=True)

    assert aggressive.dtype == np.uint8 and conservative.dtype == np.uint8
    assert int(np.count_nonzero(aggressive)) >= int(np.count_nonzero(conservative))

    with pytest.raises(ValueError):
        segment_handwriting(annotated, threshold=0.95)


def test_blending_window_symmetry() -> None:
    win = create_blending_window(tile_size=512, overlap=64)
    assert win.shape == (512, 512)
    assert win.dtype == np.float32
    assert float(win[256, 256]) == pytest.approx(1.0)
    assert float(win[0, 0]) > 0.0
    assert np.allclose(win, win[::-1, :], atol=1e-5)
    assert np.allclose(win, win[:, ::-1], atol=1e-5)


def test_isnet_onnx_segments_handwriting_and_preserves_printed_text(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    from pathlib import Path

    from app.pipeline.s3_segment import OnnxSegmentationBackend

    model_path = Path(__file__).resolve().parent.parent / "models" / "segment_isnet.onnx"
    if not model_path.exists():
        pytest.skip("models/segment_isnet.onnx not downloaded")

    shadowed = synthetic_worksheet_bundle["shadowed"]
    gt_mask = synthetic_worksheet_bundle["gt_mask"]
    regions = synthetic_worksheet_bundle["regions"]
    assert isinstance(shadowed, np.ndarray)
    assert isinstance(gt_mask, np.ndarray)
    assert isinstance(regions, dict)

    normalized = normalize_illumination(shadowed)
    backend = OnnxSegmentationBackend(model_path, device="cpu")
    prob_mask = segment_handwriting(normalized, tile_size=512, overlap=64, backend=backend)

    assert prob_mask.shape == normalized.shape[:2]
    assert prob_mask.dtype == np.uint8
    assert prob_mask.ndim == 2

    # Handwritten strokes should be strongly detected while printed text remains preserved
    gt_pixels = prob_mask[gt_mask > 0]
    assert float((gt_pixels >= 115).mean()) > 0.70

    px1, py1, px2, py2 = regions["printed_text"]
    printed_crop = prob_mask[py1:py2, px1:px2]
    assert float((printed_crop >= 115).mean()) < 0.05


def test_printed_graphic_zones_protect_colored_illustrations_and_pastel_panels() -> None:
    import cv2

    from app.pipeline.s3_segment import detect_printed_graphic_zones

    img = np.full((600, 600, 3), 252, dtype=np.uint8)
    # Light-green pastel container panel with a solid red cartoon block inside
    cv2.rectangle(img, (40, 40), (320, 260), (218, 240, 218), thickness=-1)
    cv2.rectangle(img, (90, 90), (170, 180), (45, 55, 200), thickness=-1)
    # White answer box cutout inside a cyan equation banner
    cv2.rectangle(img, (40, 310), (540, 410), (235, 232, 205), thickness=-1)
    cv2.rectangle(img, (80, 330), (180, 390), (255, 255, 255), thickness=-1)
    # Thin red teacher checkmark on white paper (must NOT be flagged as solid illustration)
    cv2.line(img, (380, 500), (420, 540), (40, 40, 220), thickness=3)
    cv2.line(img, (420, 540), (510, 440), (40, 40, 220), thickness=3)

    solid_ill, pastel_panel = detect_printed_graphic_zones(img)
    assert solid_ill[135, 130] == 255, "Solid red illustration block must be protected"
    assert pastel_panel[60, 60] == 255, "Pastel green panel must be detected"
    assert pastel_panel[360, 130] == 0, "White answer box cutout inside cyan banner must stay open"
    assert solid_ill[520, 400] == 0, "Thin red teacher checkmark must NOT be treated as solid artwork"
    assert pastel_panel[520, 400] == 0


def test_printed_dotted_dividers_suppressed_and_crossing_pen_over_shape_detected() -> None:
    import cv2

    from app.pipeline.s3_segment import HeuristicHandwritingBackend, segment_handwriting_detailed

    img = np.full((700, 700, 3), 248, dtype=np.uint8)
    # 1. Collinear vertical orange printed dotted divider (14 uniform dots)
    for dy in range(80, 600, 36):
        cv2.circle(img, (350, dy), 4, (40, 145, 210), -1)

    # 2. Solid yellow geometric shape crossed continuously by a bright red pen stroke
    cv2.rectangle(img, (460, 200), (600, 460), (45, 170, 210), -1)
    cv2.line(img, (410, 440), (650, 220), (25, 25, 225), 4)

    prob, _ = segment_handwriting_detailed(
        img,
        tile_size=512,
        overlap=64,
        threshold=0.45,
        backend=HeuristicHandwritingBackend(),
    )

    # Printed vertical dotted divider must be suppressed
    dot_hits = [int(prob[dy, 350] >= 100) for dy in range(80, 600, 36)]
    assert sum(dot_hits) == 0, f"Printed orange dotted divider should be suppressed, hits={dot_hits}"

    # Solid yellow prism interior away from the red stroke must stay protected
    assert int(prob[240, 500]) == 0, "Unmarked yellow illustration fill must remain protected"

    # Bright red pen line crossing straight across the yellow prism must still be detected
    assert int(prob[330, 530]) >= 100, "Red pen line crossing colored prism should be detected"


def test_optional_layout_prior_protects_grayscale_figure_and_preserves_crossing_pen() -> None:
    import cv2

    from app.pipeline.color_context import PageColorContext
    from app.pipeline.layout_prior import DocLayoutPrior, LayoutMasks
    from app.pipeline.s3_segment import HeuristicHandwritingBackend, segment_handwriting_detailed

    class _StubLayoutPrior(DocLayoutPrior):
        def predict_masks(self, image_bgr: np.ndarray) -> LayoutMasks:
            h, w = image_bgr.shape[:2]
            fig = np.zeros((h, w), dtype=np.uint8)
            title = np.zeros((h, w), dtype=np.uint8)
            fig[180:460, 180:460] = 255
            return LayoutMasks(figure_mask=fig, title_mask=title)

    img = np.full((640, 640, 3), 248, dtype=np.uint8)
    # Grayscale shaded figure with internal hatching (no saturation) + red pen crossing from outside
    cv2.rectangle(img, (200, 200), (440, 440), (165, 165, 165), -1)
    cv2.line(img, (130, 380), (500, 240), (20, 20, 225), 4)

    ctx = PageColorContext.from_bgr(img)
    prob, _ = segment_handwriting_detailed(
        img,
        tile_size=512,
        overlap=64,
        threshold=0.45,
        backend=HeuristicHandwritingBackend(),
        color_ctx=ctx,
        layout_prior=_StubLayoutPrior(),
    )
    assert prob.shape == (640, 640) and prob.dtype == np.uint8
    # Unmarked interior of grayscale figure protected by semantic layout prior
    assert int(prob[230, 230]) == 0
    # Red pen crossing continuously from outside into the figure still detected
    assert int(prob[310, 315]) >= 100
