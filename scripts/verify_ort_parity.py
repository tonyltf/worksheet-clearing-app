#!/usr/bin/env python3
"""Verify numerical parity between active GPU ONNX Runtime EP (ROCm/MIGraphX/CUDA/DML) and CPU.

Usage:
    python scripts/verify_ort_parity.py
    DEVICE=rocm python scripts/verify_ort_parity.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.pipeline.runtime import create_ort_session, get_available_ort_providers


def _compare_model(model_path: Path, feeds: dict[str, np.ndarray], device: str) -> None:
    if not model_path.exists():
        print(f"[SKIP] {model_path} not found")
        return

    t0 = time.perf_counter()
    cpu_sess = create_ort_session(model_path, device="cpu")
    cpu_out = np.asarray(cpu_sess.run(None, feeds)[0], dtype=np.float32)
    cpu_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    gpu_sess = create_ort_session(model_path, device=device)  # type: ignore[arg-type]
    gpu_providers = gpu_sess.get_providers()
    gpu_out = np.asarray(gpu_sess.run(None, feeds)[0], dtype=np.float32)
    gpu_ms = (time.perf_counter() - t1) * 1000.0

    diff = np.abs(cpu_out - gpu_out)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    has_nan = bool(np.isnan(gpu_out).any() or np.isinf(gpu_out).any())
    status = "OK" if (not has_nan and mean_diff < 1e-2) else "MISMATCH"

    print(
        f"[{status}] {model_path.name} | gpu_ep={gpu_providers[0]} | "
        f"mean_abs_diff={mean_diff:.6f} max_abs_diff={max_diff:.6f} nan/inf={has_nan} | "
        f"cpu={cpu_ms:.0f}ms gpu={gpu_ms:.0f}ms"
    )


def main() -> None:
    settings = get_settings()
    device = os.environ.get("DEVICE", settings.device)
    print("Available ORT providers:", get_available_ort_providers())
    print(f"Testing configured device={device!r} against CPUExecutionProvider...")

    rng = np.random.default_rng(42)
    isnet_path = settings.resolve_segment_model()
    if isnet_path is not None:
        x = rng.uniform(0.0, 1.0, size=(1, 3, 512, 512)).astype(np.float32) - 0.5
        _compare_model(isnet_path, {"input": x}, device=device)

    lama_path = settings.resolve_lama_model()
    if lama_path is not None:
        img = rng.uniform(0.0, 1.0, size=(1, 3, 512, 512)).astype(np.float32)
        msk = np.zeros((1, 1, 512, 512), dtype=np.float32)
        msk[:, :, 200:260, 200:260] = 1.0
        _compare_model(lama_path, {"image": img, "mask": msk}, device=device)


if __name__ == "__main__":
    main()
