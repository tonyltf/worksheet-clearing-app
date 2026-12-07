#!/usr/bin/env python3
"""Download pretrained ONNX weights for the worksheet clearing pipeline."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "segment": {
        "filename": "segment_isnet.onnx",
        "url": "https://huggingface.co/guoguo27/handwriting-segmenter/resolve/main/finetuned_e.onnx",
        "description": "4-class IS-Net handwriting segmentation ONNX weights (Apache-2.0, ~168 MB)",
    },
    "lama": {
        "filename": "lama_fp32.onnx",
        "url": "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx",
        "description": "LaMa big-lama 512x512 ONNX inpainting weights (~198 MB)",
    },
}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        if block_num % 256 == 0 or downloaded >= total_size:
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(f"  {mb_done:.1f} / {mb_total:.1f} MB ({pct:.1f}%)", flush=True)

    urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
    tmp_path.chmod(0o644)
    tmp_path.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained ONNX model weights.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Target directory for model weights (default: models/)",
    )
    parser.add_argument(
        "--only",
        choices=list(MODELS.keys()),
        default=None,
        help="Download only a specific model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the target file already exists.",
    )
    args = parser.parse_args()

    selected = [args.only] if args.only else list(MODELS.keys())
    for key in selected:
        info = MODELS[key]
        target = args.models_dir / info["filename"]
        if target.exists() and not args.force:
            print(f"Already exists: {target} ({target.stat().st_size / (1024 * 1024):.1f} MB)")
            continue
        download_file(info["url"], target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
