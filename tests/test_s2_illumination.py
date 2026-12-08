"""Isolated unit tests for Stage 2: Illumination & shadow normalization."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.s2_illumination import normalize_illumination


def test_illumination_removes_shadow_and_yellow_tint(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    shadowed = synthetic_worksheet_bundle["shadowed"]
    assert isinstance(shadowed, np.ndarray)

    normalized = normalize_illumination(shadowed)

    # Verify contract invariants: exact dimensions, uint8, 3-channel BGR
    assert normalized.shape == shadowed.shape
    assert normalized.dtype == np.uint8
    assert normalized.ndim == 3 and normalized.shape[2] == 3

    # Compare bright top-left paper margin vs shadowed bottom-right paper margin
    # Before normalization there is a strong brightness drop and yellow tint
    orig_tl = shadowed[15:30, 15:35].mean(axis=(0, 1))
    orig_br = shadowed[-35:-15, -35:-15].mean(axis=(0, 1))
    assert float(orig_tl.mean() - orig_br.mean()) > 60.0

    norm_tl = normalized[15:30, 15:35].mean(axis=(0, 1))
    norm_br = normalized[-35:-15, -35:-15].mean(axis=(0, 1))
    # After shadow normalization, both corners should be evenly bright white paper
    assert abs(float(norm_tl.mean() - norm_br.mean())) < 15.0
    assert float(norm_br.mean()) > 235.0
    # Yellow tint removed: Blue and Red channels on white paper should be nearly balanced
    assert abs(float(norm_br[2] - norm_br[0])) < 12.0


def test_illumination_preserves_colored_diagrams(
    synthetic_worksheet_bundle: dict[str, object],
) -> None:
    shadowed = synthetic_worksheet_bundle["shadowed"]
    regions = synthetic_worksheet_bundle["regions"]
    assert isinstance(shadowed, np.ndarray)
    assert isinstance(regions, dict)

    normalized = normalize_illumination(shadowed)
    x1, y1, x2, y2 = regions["green_block"]
    crop_hsv = cv2.cvtColor(normalized[y1 + 10 : y2 - 10, x1 + 10 : x2 - 10], cv2.COLOR_BGR2HSV)

    # Colored diagram block must remain genuinely saturated (not thresholded to B&W)
    mean_saturation = float(crop_hsv[:, :, 1].mean())
    assert mean_saturation > 80.0


def test_illumination_preserves_grayscale_shaded_diagram() -> None:
    h, w = 800, 700
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    # Compact interior gray-shaded 3D geometry block (L ~ 155, zero chroma)
    cv2.rectangle(img, (220, 260), (440, 480), (155, 155, 155), -1)
    cv2.rectangle(img, (220, 260), (440, 480), (40, 40, 40), 2)

    normalized = normalize_illumination(img)
    assert normalized.shape == img.shape
    assert normalized.dtype == np.uint8

    # Interior gray-shaded diagram must NOT be bleached toward pure white paper (>220)
    gray_block_mean = float(normalized[300:440, 260:400].mean())
    assert gray_block_mean < 195.0, f"Shaded gray diagram bleached to {gray_block_mean}"
    assert float(normalized[20:50, 20:50].mean()) > 240.0
