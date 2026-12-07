"""Unit tests for persistent Keep/Erase feedback learning and cross-page pattern matching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.pipeline.feedback import (
    FeedbackProfileStore,
    extract_region_features,
    predict_auto_keep_regions,
)
from app.schemas import DetectedRegion


def _make_synthetic_page(
    *,
    teal_label: str = "(1B)",
    teal_offset: tuple[int, int] = (40, 910),
    pencil_y: int = 380,
    red_y: int = 520,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[DetectedRegion]]:
    """Create a synthetic normalized page with 3 distinct regions:
    1. Teal printed page-badge near bottom-left margin (user wants to KEEP)
    2. Neutral gray pencil handwriting in center (user wants to ERASE)
    3. Bright red teacher grading checkmark in center-right (user wants to ERASE)
    """
    h, w = 1000, 800
    bgr = np.full((h, w, 3), 248, dtype=np.uint8)
    prob = np.zeros((h, w), dtype=np.uint8)
    printed = np.zeros((h, w), dtype=np.uint8)
    labels = np.zeros((h, w), dtype=np.uint16)

    # Region 1: Teal printed badge (1B) / (2B) at bottom-left margin
    tx, ty = teal_offset
    cv2.putText(bgr, teal_label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (145, 130, 35), 3)
    teal_roi = np.any(bgr[ty - 40 : ty + 15, tx - 5 : tx + 110] < 230, axis=2)
    labels[ty - 40 : ty + 15, tx - 5 : tx + 110][teal_roi] = 1
    prob[ty - 40 : ty + 15, tx - 5 : tx + 110][teal_roi] = 165
    printed[ty - 40 : ty + 15, tx - 5 : tx + 110][teal_roi] = 110

    # Region 2: Gray pencil handwriting in the center
    cv2.putText(
        bgr, "42 + 18 = 60", (220, pencil_y), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.1, (115, 115, 115), 2
    )
    pencil_roi = np.any(bgr[pencil_y - 45 : pencil_y + 20, 210:560] < 230, axis=2)
    labels[pencil_y - 45 : pencil_y + 20, 210:560][pencil_roi] = 2
    prob[pencil_y - 45 : pencil_y + 20, 210:560][pencil_roi] = 242
    printed[pencil_y - 45 : pencil_y + 20, 210:560][pencil_roi] = 10

    # Region 3: Red teacher checkmark
    cv2.line(bgr, (560, red_y), (595, red_y + 38), (30, 35, 220), 4)
    cv2.line(bgr, (595, red_y + 38), (675, red_y - 42), (30, 35, 220), 4)
    red_roi = np.any(bgr[red_y - 50 : red_y + 45, 550:685] < 230, axis=2)
    labels[red_y - 50 : red_y + 45, 550:685][red_roi] = 3
    prob[red_y - 50 : red_y + 45, 550:685][red_roi] = 248
    printed[red_y - 50 : red_y + 45, 550:685][red_roi] = 5

    regions: list[DetectedRegion] = []
    for rid in (1, 2, 3):
        ys, xs = np.where(labels == rid)
        assert ys.size > 0
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        regions.append(
            DetectedRegion(
                id=rid,
                x=x1,
                y=y1,
                width=max(1, x2 - x1 + 1),
                height=max(1, y2 - y1 + 1),
                area=int(ys.size),
                action="erase",
            )
        )
    return bgr, prob, printed, labels, regions


def test_extract_region_features_and_contrastive_matching() -> None:
    p1_bgr, p1_prob, p1_prt, p1_lbl, p1_regs = _make_synthetic_page(teal_label="(1B)")
    p1_desc = extract_region_features(p1_bgr, p1_prob, p1_lbl, p1_regs, printed_mask=p1_prt)

    assert set(p1_desc.keys()) == {1, 2, 3}
    for desc in p1_desc.values():
        feats = desc["features"]
        assert isinstance(feats, list)
        assert len(feats) == 14

    # User keeps Region 1 (teal printed badge) and erases Regions 2 & 3 (pencil & red checkmark)
    keep_samples = [p1_desc[1]]
    erase_samples = [p1_desc[2], p1_desc[3]]

    # On Page 2, a slightly different teal badge "(2B)" appears along with pencil & red marks
    p2_bgr, p2_prob, p2_prt, p2_lbl, p2_regs = _make_synthetic_page(
        teal_label="(2B)",
        teal_offset=(42, 912),
        pencil_y=410,
        red_y=560,
    )
    p2_desc = extract_region_features(p2_bgr, p2_prob, p2_lbl, p2_regs, printed_mask=p2_prt)
    matched = predict_auto_keep_regions(p2_desc, keep_samples=keep_samples, erase_samples=erase_samples)

    assert matched == [1], f"Expected only teal badge region 1 to auto-keep, got {matched}"


def test_high_confidence_handwriting_guard_blocks_loose_keep() -> None:
    # A pure high-confidence handwriting candidate (hw_p90=0.98, prt_p90=0.05) should not match
    # a moderately distant KEEP sample (0.28 < d_keep <= 0.44)
    keep_feat = [0.45, 0.50, 0.0, 0.0, 0.05, 0.02, 0.85, 0.90, 0.10, 0.12, 0.30, 0.30, 0.50, 0.0]
    hw_cand = list(keep_feat)
    hw_cand[6] = 0.94  # hw_mean
    hw_cand[7] = 0.98  # hw_p90 > 0.92
    hw_cand[9] = 0.05  # prt_p90 < 0.15
    hw_cand[10] = 0.55  # slightly different stroke width -> d_keep around ~0.35

    matched = predict_auto_keep_regions(
        candidate_descriptors={7: {"features": hw_cand, "cx": 0.5, "cy": 0.5}},
        keep_samples=[{"features": keep_feat, "cx": 0.5, "cy": 0.5}],
        erase_samples=[],
    )
    assert matched == []


def test_feedback_profile_store_persistence_dedupe_and_clear(tmp_path: Path) -> None:
    store = FeedbackProfileStore(tmp_path)
    assert store.stats()["keep_count"] == 0
    assert store.stats()["erase_count"] == 0

    p1_bgr, p1_prob, p1_prt, p1_lbl, p1_regs = _make_synthetic_page(teal_label="(1B)")
    p1_desc = extract_region_features(p1_bgr, p1_prob, p1_lbl, p1_regs, printed_mask=p1_prt)

    stats1 = store.record_page_feedback("job-1", 1, p1_desc, keep_ids={1})
    assert stats1["keep_count"] == 1
    assert stats1["erase_count"] == 2
    assert (tmp_path / "clearsheet.db").exists()
    assert not (tmp_path / "feedback_profile.json").exists()

    # Re-recording the same (job-1, page 1) must replace previous samples rather than duplicate
    stats2 = store.record_page_feedback("job-1", 1, p1_desc, keep_ids={1})
    assert stats2["keep_count"] == 1
    assert stats2["erase_count"] == 2

    # Reload from disk on a fresh store instance and predict on Page 2
    store_reloaded = FeedbackProfileStore(tmp_path)
    p2_bgr, p2_prob, p2_prt, p2_lbl, p2_regs = _make_synthetic_page(teal_label="(2B)")
    p2_desc = extract_region_features(p2_bgr, p2_prob, p2_lbl, p2_regs, printed_mask=p2_prt)
    assert store_reloaded.predict_auto_keep(p2_desc) == [1]

    # Clear wipes all learned samples in SQLite and resets counts
    cleared = store_reloaded.clear()
    assert cleared["keep_count"] == 0
    assert cleared["erase_count"] == 0
    assert store_reloaded.load()["keep_samples"] == []
    assert store_reloaded.load()["erase_samples"] == []


def test_margin_zone_recurring_bonus() -> None:
    # Feature distance ~0.48 (just above max_keep_dist=0.44): should match in same bottom-left
    # margin corner (0.48 * 0.82 = 0.39 <= 0.44) but NOT in the middle of the page.
    base_feat = [0.40, 0.45, -0.25, 0.15, 0.35, 0.08, 0.65, 0.72, 0.40, 0.45, 0.30, 0.35, 0.40, 0.0]
    shifted_feat = list(base_feat)
    shifted_feat[2] = -0.07  # delta a_mean = 0.18 -> weighted distance = 0.18 * 2.60 = 0.468

    keep_samples = [{"features": base_feat, "cx": 0.06, "cy": 0.94}]
    candidates = {
        1: {"features": shifted_feat, "cx": 0.07, "cy": 0.93},  # Same bottom-left corner
        2: {"features": shifted_feat, "cx": 0.50, "cy": 0.50},  # Center of page
    }
    matched = predict_auto_keep_regions(candidates, keep_samples=keep_samples, erase_samples=[])
    assert matched == [1]
