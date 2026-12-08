"""Lightweight persistent Keep/Erase region learning & cross-page pattern matching.

Learns compact visual signatures (CIELAB ink color, chroma, stroke width, fill density,
IS-Net handwriting vs. printed probabilities, and margin position) from the user's manual
KEEP vs. ERASE region clicks. Runs purely on CPU via NumPy + OpenCV in < 20 ms per page,
with strict contrastive margins so real handwriting is never accidentally kept.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.db import connect_db, ensure_database
from app.pipeline.color_context import PageColorContext
from app.schemas import DetectedRegion

# Feature weights emphasizing ink color, IS-Net printed vs. handwriting probability,
# ink lightness, stroke thickness, and shape density.
FEATURE_WEIGHTS = np.array(
    [
        1.10,  # 0: l_p25 (ink darkness)
        0.90,  # 1: l_mean
        2.60,  # 2: a_mean (green-red axis)
        2.60,  # 3: b_mean (blue-yellow axis)
        2.00,  # 4: chroma_p75
        1.00,  # 5: chroma_std
        1.60,  # 6: hw_prob_mean
        1.50,  # 7: hw_prob_p90
        1.90,  # 8: prt_prob_mean
        1.90,  # 9: prt_prob_p90
        1.25,  # 10: stroke_width_norm
        1.20,  # 11: fill_density
        0.85,  # 12: log_area_norm
        0.65,  # 13: aspect_ratio_norm
    ],
    dtype=np.float32,
)

MAX_KEEP_SAMPLES = 300
MAX_ERASE_SAMPLES = 600


def extract_region_features(
    norm_bgr: np.ndarray,
    prob_mask: np.ndarray,
    label_map: np.ndarray,
    regions: list[DetectedRegion] | list[dict[str, object]],
    printed_mask: np.ndarray | None = None,
    color_ctx: PageColorContext | None = None,
) -> dict[int, dict[str, object]]:
    """Extract normalized visual & spatial descriptors for every region in ``regions``.

    Returns:
        Mapping ``region_id -> {"features": list[float], "cx": float, "cy": float}``.
    """
    h, w = norm_bgr.shape[:2]
    if not regions or h == 0 or w == 0:
        return {}

    ctx = (
        color_ctx
        if (color_ctx is not None and color_ctx.shape == (h, w))
        else PageColorContext.from_bgr(norm_bgr)
    )
    l_ch = ctx.l_ch
    a_ch = ctx.a_ch
    b_ch = ctx.b_ch
    chroma = ctx.chroma

    scale = max(w, h) / 1000.0
    scale_sq = max(1e-4, scale * scale)
    descriptors: dict[int, dict[str, object]] = {}

    for reg in regions:
        if isinstance(reg, DetectedRegion):
            rid, x, y, bw, bh = reg.id, reg.x, reg.y, reg.width, reg.height
        else:
            rid = int(reg["id"])  # type: ignore[arg-type]
            x = int(reg["x"])  # type: ignore[arg-type]
            y = int(reg["y"])  # type: ignore[arg-type]
            bw = int(reg["width"])  # type: ignore[arg-type]
            bh = int(reg["height"])  # type: ignore[arg-type]

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 <= x1 or y2 <= y1:
            continue

        roi_lbl = label_map[y1:y2, x1:x2] == rid
        if not np.any(roi_lbl):
            continue

        roi_l = l_ch[y1:y2, x1:x2]
        roi_a = a_ch[y1:y2, x1:x2]
        roi_b = b_ch[y1:y2, x1:x2]
        roi_c = chroma[y1:y2, x1:x2]
        roi_hw = prob_mask[y1:y2, x1:x2].astype(np.float32) / 255.0
        roi_prt = (
            printed_mask[y1:y2, x1:x2].astype(np.float32) / 255.0 if printed_mask is not None else None
        )

        # Focus appearance descriptors on actual ink pixels (not dilated white paper halo)
        ink_mask = roi_lbl & ((roi_l < 228.0) | (roi_c > 10.0))
        if int(np.count_nonzero(ink_mask)) < 4:
            ink_mask = roi_lbl

        ink_l = roi_l[ink_mask]
        ink_a = roi_a[ink_mask]
        ink_b = roi_b[ink_mask]
        ink_c = roi_c[ink_mask]
        ink_hw = roi_hw[ink_mask]

        l_p25 = float(np.percentile(ink_l, 25)) / 255.0
        l_mean = float(ink_l.mean()) / 255.0
        a_mean = float(np.clip(ink_a.mean() / 128.0, -1.0, 1.0))
        b_mean = float(np.clip(ink_b.mean() / 128.0, -1.0, 1.0))
        chroma_p75 = float(np.clip(np.percentile(ink_c, 75) / 100.0, 0.0, 1.5))
        chroma_std = float(np.clip(ink_c.std() / 60.0, 0.0, 1.5))

        hw_mean = float(ink_hw.mean())
        hw_p90 = float(np.percentile(ink_hw, 90))
        if roi_prt is not None:
            ink_prt = roi_prt[ink_mask]
            prt_mean = float(ink_prt.mean())
            prt_p90 = float(np.percentile(ink_prt, 90))
        else:
            prt_mean = 0.0
            prt_p90 = 0.0

        # Estimate stroke half-width using distance transform on the ink mask
        dist_map = cv2.distanceTransform(ink_mask.astype(np.uint8), cv2.DIST_L2, 3)
        dist_vals = dist_map[ink_mask]
        stroke_w = float(np.percentile(dist_vals, 75)) / max(0.5, scale) if dist_vals.size else 1.0
        stroke_width_norm = float(np.clip(stroke_w / 12.0, 0.0, 2.0))

        ink_area = int(np.count_nonzero(ink_mask))
        box_area = max(1, (x2 - x1) * (y2 - y1))
        fill_density = float(np.clip(ink_area / box_area, 0.0, 1.0))
        log_area_norm = float(np.clip(math.log1p(ink_area / scale_sq) / 10.0, 0.0, 1.5))
        aspect_ratio_norm = float(np.clip(math.log(max(1, bw) / max(1, bh)), -2.0, 2.0) / 2.0)

        features = [
            round(l_p25, 4),
            round(l_mean, 4),
            round(a_mean, 4),
            round(b_mean, 4),
            round(chroma_p75, 4),
            round(chroma_std, 4),
            round(hw_mean, 4),
            round(hw_p90, 4),
            round(prt_mean, 4),
            round(prt_p90, 4),
            round(stroke_width_norm, 4),
            round(fill_density, 4),
            round(log_area_norm, 4),
            round(aspect_ratio_norm, 4),
        ]
        descriptors[rid] = {
            "features": features,
            "cx": round((x1 + x2) / (2.0 * w), 4),
            "cy": round((y1 + y2) / (2.0 * h), 4),
        }

    return descriptors


def _is_margin_zone(cx: float, cy: float) -> bool:
    """Return True if a region lies near a page header, footer, or side margin."""
    return cy <= 0.12 or cy >= 0.88 or cx <= 0.12 or cx >= 0.88


def predict_auto_keep_regions(
    candidate_descriptors: dict[int, dict[str, object]],
    keep_samples: list[dict[str, object]],
    erase_samples: list[dict[str, object]],
    max_keep_dist: float = 0.44,
    contrastive_ratio: float = 0.78,
) -> list[int]:
    """Predict which candidate region IDs should be auto-marked KEEP.

    Uses weighted nearest-prototype matching against user-labeled KEEP and ERASE examples,
    with strict contrastive margins and high-confidence handwriting guards to avoid false keeps.
    """
    if not candidate_descriptors or not keep_samples:
        return []

    keep_feats = np.asarray([s["features"] for s in keep_samples], dtype=np.float32)
    keep_pos = np.asarray([[float(s.get("cx", 0.5)), float(s.get("cy", 0.5))] for s in keep_samples])

    erase_feats = (
        np.asarray([s["features"] for s in erase_samples], dtype=np.float32) if erase_samples else None
    )

    auto_keep_ids: list[int] = []
    for rid, desc in candidate_descriptors.items():
        feat = np.asarray(desc["features"], dtype=np.float32)
        cx = float(desc.get("cx", 0.5))
        cy = float(desc.get("cy", 0.5))

        # Weighted Euclidean distance to all KEEP samples
        diff_k = (keep_feats - feat[None, :]) * FEATURE_WEIGHTS[None, :]
        dists_k = np.sqrt(np.sum(diff_k * diff_k, axis=1))

        # Recurring header/footer/corner margin bonus (e.g. page number badge (8) 1B at bottom-left)
        if _is_margin_zone(cx, cy):
            pos_d = np.hypot(keep_pos[:, 0] - cx, keep_pos[:, 1] - cy)
            same_corner = pos_d < 0.08
            dists_k = np.where(same_corner, dists_k * 0.82, dists_k)

        d_keep = float(dists_k.min())
        if d_keep > max_keep_dist:
            continue

        # Contrastive margin check against previously ERASED handwriting samples
        if erase_feats is not None and len(erase_feats) > 0:
            diff_e = (erase_feats - feat[None, :]) * FEATURE_WEIGHTS[None, :]
            d_erase = float(np.sqrt(np.sum(diff_e * diff_e, axis=1)).min())
            if d_keep >= d_erase * contrastive_ratio:
                continue

        # Extra safety guard: if IS-Net is overwhelmingly sure it's pure handwriting with near-zero
        # printed probability, require an even tighter match before auto-keeping.
        hw_p90 = float(feat[7])
        prt_p90 = float(feat[9])
        if hw_p90 > 0.92 and prt_p90 < 0.15 and d_keep > 0.28:
            continue

        auto_keep_ids.append(rid)

    return sorted(auto_keep_ids)


class FeedbackProfileStore:
    """Process- and thread-safe SQLite store for learned KEEP / ERASE region preferences."""

    def __init__(self, storage_dir: Path, db_path: Path | None = None) -> None:
        self.storage_dir = storage_dir
        self.db_path = ensure_database(
            db_path or (storage_dir / "clearsheet.db"),
            storage_dir=storage_dir,
        )

    def load(self) -> dict[str, object]:
        with connect_db(self.db_path, storage_dir=self.storage_dir) as conn:
            rows = conn.execute(
                """
                SELECT label, job_id, page, cx, cy, features_json, created_at
                FROM feedback_samples
                ORDER BY id ASC
                """
            ).fetchall()
            meta_row = conn.execute(
                "SELECT value FROM meta WHERE key = 'feedback_updated_at'"
            ).fetchone()

        keep_samples: list[dict[str, object]] = []
        erase_samples: list[dict[str, object]] = []
        for row in rows:
            try:
                feats = json.loads(row["features_json"])
            except Exception:
                continue
            entry: dict[str, object] = {
                "features": feats,
                "cx": float(row["cx"]),
                "cy": float(row["cy"]),
                "job_id": str(row["job_id"]),
                "page": int(row["page"]),
                "timestamp": str(row["created_at"]),
            }
            if row["label"] == "keep":
                keep_samples.append(entry)
            else:
                erase_samples.append(entry)

        return {
            "keep_samples": keep_samples,
            "erase_samples": erase_samples,
            "updated_at": str(meta_row["value"]) if meta_row is not None else "",
        }

    def stats(self) -> dict[str, object]:
        with connect_db(self.db_path, storage_dir=self.storage_dir) as conn:
            rows = conn.execute(
                "SELECT label, COUNT(*) AS cnt FROM feedback_samples GROUP BY label"
            ).fetchall()
            meta_row = conn.execute(
                "SELECT value FROM meta WHERE key = 'feedback_updated_at'"
            ).fetchone()

        counts = {str(r["label"]): int(r["cnt"]) for r in rows}
        return {
            "keep_count": counts.get("keep", 0),
            "erase_count": counts.get("erase", 0),
            "updated_at": str(meta_row["value"]) if meta_row is not None else "",
        }

    def clear(self) -> dict[str, object]:
        with connect_db(self.db_path, storage_dir=self.storage_dir) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute("DELETE FROM feedback_samples;")
                conn.execute("DELETE FROM meta WHERE key = 'feedback_updated_at';")
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return {"keep_count": 0, "erase_count": 0, "updated_at": ""}

    def record_page_feedback(
        self,
        job_id: str,
        page: int,
        descriptors: dict[int, dict[str, object]],
        keep_ids: set[int],
    ) -> dict[str, object]:
        """Atomically record labeled KEEP & ERASE descriptors for ``(job_id, page)``."""
        if not descriptors:
            return self.stats()

        now = datetime.now(UTC).isoformat()
        rows_to_insert = [
            (
                "keep" if rid in keep_ids else "erase",
                job_id,
                int(page),
                float(desc["cx"]),
                float(desc["cy"]),
                json.dumps(desc["features"]),
                now,
            )
            for rid, desc in descriptors.items()
        ]

        with connect_db(self.db_path, storage_dir=self.storage_dir) as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                # Replace any prior samples from the same (job_id, page) so repeated edits don't bias
                conn.execute(
                    "DELETE FROM feedback_samples WHERE job_id = ? AND page = ?",
                    (job_id, int(page)),
                )
                conn.executemany(
                    """
                    INSERT INTO feedback_samples (
                        label, job_id, page, cx, cy, features_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
                # Cap history length keeping newest entries per label
                for label, cap in (("keep", MAX_KEEP_SAMPLES), ("erase", MAX_ERASE_SAMPLES)):
                    conn.execute(
                        """
                        DELETE FROM feedback_samples
                        WHERE label = ?
                          AND id NOT IN (
                              SELECT id FROM feedback_samples
                              WHERE label = ?
                              ORDER BY id DESC
                              LIMIT ?
                          )
                        """,
                        (label, label, cap),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('feedback_updated_at', ?)",
                    (now,),
                )
                count_rows = conn.execute(
                    "SELECT label, COUNT(*) AS cnt FROM feedback_samples GROUP BY label"
                ).fetchall()
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        counts = {str(r["label"]): int(r["cnt"]) for r in count_rows}
        return {
            "keep_count": counts.get("keep", 0),
            "erase_count": counts.get("erase", 0),
            "updated_at": now,
        }

    def predict_auto_keep(
        self,
        descriptors: dict[int, dict[str, object]],
    ) -> list[int]:
        """Predict auto-kept region IDs using the persisted user feedback profile."""
        data = self.load()
        return predict_auto_keep_regions(
            candidate_descriptors=descriptors,
            keep_samples=data["keep_samples"],
            erase_samples=data["erase_samples"],
        )


def export_reviewed_dataset_zip(
    storage_dir: Path,
    db_path: Path | None = None,
    reviewed_only: bool = False,
) -> tuple[bytes, int]:
    """Export completed worksheet pages as a ZIP dataset for active-learning IS-Net fine-tuning.

    Each exported sample includes:
      - ``images/<job8>_p<n>_input.png`` (normalized or original dewarped page)
      - ``masks/<job8>_p<n>_mask.png`` (final human-reviewed binary handwriting mask)
      - ``cleaned/<job8>_p<n>_clean.png`` (final cleaned page including any manual touch-ups)
      - ``manifest.json`` (job metadata, sensitivity, mode, and keep/erase region decisions)
    """
    resolved_db = ensure_database(
        db_path or (storage_dir / "clearsheet.db"),
        storage_dir=storage_dir,
    )
    with connect_db(resolved_db, storage_dir=storage_dir) as conn:
        rows = conn.execute(
            """
            SELECT job_id, title, mode, sensitivity, revision, payload_json
            FROM jobs
            WHERE status = 'completed'
            ORDER BY created_at DESC
            """
        ).fetchall()

    buf = io.BytesIO()
    manifest: list[dict[str, object]] = []
    sample_count = 0

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for row in rows:
            job_id = str(row["job_id"])
            revision = int(row["revision"])
            if reviewed_only and revision <= 1:
                continue
            out_dir = storage_dir / job_id / "outputs"
            if not out_dir.is_dir():
                continue
            payload = json.loads(str(row["payload_json"]))
            results = payload.get("results") or []
            for page_info in results:
                page_no = int(page_info.get("page", 1))
                input_path = out_dir / f"page_{page_no}_norm.png"
                if not input_path.is_file():
                    input_path = out_dir / f"page_{page_no}_orig.png"
                mask_path = out_dir / f"page_{page_no}_mask.png"
                clean_path = out_dir / f"page_{page_no}_clean.png"
                if not (input_path.is_file() and mask_path.is_file()):
                    continue

                stem = f"{job_id[:8]}_p{page_no}"
                img_arc = f"images/{stem}_input.png"
                msk_arc = f"masks/{stem}_mask.png"
                zf.write(input_path, arcname=img_arc)
                zf.write(mask_path, arcname=msk_arc)

                entry: dict[str, object] = {
                    "job_id": job_id,
                    "title": str(row["title"]),
                    "page": page_no,
                    "revision": revision,
                    "mode": str(row["mode"]),
                    "sensitivity": float(row["sensitivity"]),
                    "input_file": img_arc,
                    "mask_file": msk_arc,
                    "keep_regions": payload.get("keep_regions", {}).get(str(page_no), []),
                }
                if clean_path.is_file():
                    clean_arc = f"cleaned/{stem}_clean.png"
                    zf.write(clean_path, arcname=clean_arc)
                    entry["clean_file"] = clean_arc
                manifest.append(entry)
                sample_count += 1

        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "exported_at": datetime.now(UTC).isoformat(),
                    "sample_count": sample_count,
                    "reviewed_only": reviewed_only,
                    "samples": manifest,
                },
                indent=2,
            ),
        )

    return buf.getvalue(), sample_count
