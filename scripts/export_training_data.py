#!/usr/bin/env python3
"""Export reviewed ClearSheet worksheet masks and normalized scans for IS-Net fine-tuning.

Usage:
    python scripts/export_training_data.py --out training_dataset.zip
    python scripts/export_training_data.py --out dataset_dir --unzip
"""

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

from app.config import get_settings
from app.pipeline.feedback import export_reviewed_dataset_zip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("clearsheet_training_dataset.zip"),
        help="Output ZIP file path (or directory when --unzip is set).",
    )
    parser.add_argument(
        "--reviewed-only",
        action="store_true",
        help="Export only jobs whose revision > 1 (manually reviewed Keep/Erase or touch-up).",
    )
    parser.add_argument(
        "--unzip",
        action="store_true",
        help="Extract exported dataset files directly into the --out directory.",
    )
    args = parser.parse_args()

    settings = get_settings()
    zip_bytes, count = export_reviewed_dataset_zip(
        storage_dir=settings.storage_dir,
        db_path=settings.resolve_database_path(),
        reviewed_only=args.reviewed_only,
    )
    if count == 0:
        print("No completed worksheet pages with masks found to export.")
        return 0

    if args.unzip:
        args.out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            zf.extractall(args.out)
        print(f"Exported {count} page sample(s) into {args.out}")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(zip_bytes)
        print(f"Exported {count} page sample(s) to {args.out} ({len(zip_bytes) / (1024 * 1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
