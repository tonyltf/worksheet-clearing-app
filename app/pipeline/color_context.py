"""Shared CIELAB page color context to avoid redundant full-page color conversions."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PageColorContext:
    """Precomputed float32 CIELAB lightness, opponent channels, and chroma for a BGR page."""

    shape: tuple[int, int]
    l_ch: np.ndarray
    a_ch: np.ndarray
    b_ch: np.ndarray
    chroma: np.ndarray

    @classmethod
    def from_bgr(cls, image_bgr: np.ndarray) -> PageColorContext:
        """Convert a BGR uint8 page to float32 CIELAB channels and chroma once."""
        h, w = image_bgr.shape[:2]
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_ch = lab[:, :, 0]
        a_ch = lab[:, :, 1] - 128.0
        b_ch = lab[:, :, 2] - 128.0
        chroma = np.hypot(a_ch, b_ch)
        return cls(shape=(h, w), l_ch=l_ch, a_ch=a_ch, b_ch=b_ch, chroma=chroma)
