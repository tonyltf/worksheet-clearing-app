#!/usr/bin/env python3
"""Verify numerical parity and latency between GPU ONNX Runtime EP (ROCm/MIGraphX/CUDA/DML) and CPU.

Usage:
    python scripts/verify_ort_parity.py
    DEVICE=rocm python scripts/verify_ort_parity.py --clear-cache
    python scripts/verify_ort_parity.py --model isnet --isnet-size 1024
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.pipeline.runtime import create_ort_session, get_available_ort_providers


def _print_environment_info() -> None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", "")
            arch_str = f" ({arch})" if arch else ""
            print(
                f"GPU detected via PyTorch {torch.__version__}: {props.name}{arch_str}",
                flush=True,
            )
        else:
            print(f"PyTorch {torch.__version__}: torch.cuda.is_available() == False", flush=True)
    except Exception:
        pass

    env_keys = (
        "DEVICE",
        "SEGMENT_DEVICE",
        "LAMA_DEVICE",
        "HOME",
        "XDG_CACHE_HOME",
        "MIGRAPHX_CACHE_DIR",
        "MIOPEN_CUSTOM_CACHE_DIR",
        "MIOPEN_USER_DB_PATH",
        "MIOPEN_FIND_MODE",
        "HSA_OVERRIDE_GFX_VERSION",
    )
    print("Runtime env:", flush=True)
    for key in env_keys:
        val = os.environ.get(key)
        if val is None:
            continue
        extra = ""
        if key in {
            "HOME",
            "XDG_CACHE_HOME",
            "MIGRAPHX_CACHE_DIR",
            "MIOPEN_CUSTOM_CACHE_DIR",
            "MIOPEN_USER_DB_PATH",
        }:
            p = Path(val)
            writable = p.exists() and os.access(p, os.W_OK)
            extra = f" (exists={p.exists()}, writable={writable})"
        print(f"  {key}={val!r}{extra}", flush=True)


def _softmax_4class(logits_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (hw_prob, prt_prob) from 4-class IS-Net logits [1, 4, H, W]."""
    logits = logits_nchw[0]
    shifted = logits - np.max(logits, axis=0, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.maximum(np.sum(exp_l, axis=0, keepdims=True), 1e-6)
    prt_prob = np.clip(probs[1], 0.0, 1.0)
    hw_prob = np.clip(probs[2] + probs[3], 0.0, 1.0)
    return hw_prob, prt_prob


def _compare_model(
    model_path: Path,
    feeds: dict[str, np.ndarray],
    device: str,
    kind: str,
) -> bool:
    if not model_path.exists():
        print(f"[SKIP] {model_path} not found", flush=True)
        return True

    shapes_desc = ", ".join(f"{k}={tuple(v.shape)}" for k, v in feeds.items())
    print(f"\n--- Testing {model_path.name} ({shapes_desc}) ---", flush=True)

    t0 = time.perf_counter()
    cpu_sess = create_ort_session(model_path, device="cpu")
    t_cpu_loaded = time.perf_counter()
    cpu_out = np.asarray(cpu_sess.run(None, feeds)[0], dtype=np.float32)
    t_cpu_done = time.perf_counter()
    cpu_load_ms = (t_cpu_loaded - t0) * 1000.0
    cpu_run_ms = (t_cpu_done - t_cpu_loaded) * 1000.0
    print(
        f"  CPU ready: load={cpu_load_ms:.0f}ms run={cpu_run_ms:.0f}ms "
        f"out_shape={tuple(cpu_out.shape)} range=[{cpu_out.min():.3f}, {cpu_out.max():.3f}]",
        flush=True,
    )

    t1 = time.perf_counter()
    gpu_sess = create_ort_session(model_path, device=device)  # type: ignore[arg-type]
    gpu_providers = gpu_sess.get_providers()
    gpu_out = np.asarray(gpu_sess.run(None, feeds)[0], dtype=np.float32)
    t_gpu_cold = time.perf_counter()
    gpu_out_warm = np.asarray(gpu_sess.run(None, feeds)[0], dtype=np.float32)
    t_gpu_warm = time.perf_counter()

    gpu_cold_ms = (t_gpu_cold - t1) * 1000.0
    gpu_warm_ms = (t_gpu_warm - t_gpu_cold) * 1000.0

    diff = np.abs(cpu_out - gpu_out)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())
    has_nan = bool(np.isnan(gpu_out).any() or np.isinf(gpu_out).any())
    warm_delta = float(np.abs(gpu_out - gpu_out_warm).max())

    if kind == "isnet" and cpu_out.ndim == 4 and cpu_out.shape[1] == 4:
        cpu_hw, cpu_prt = _softmax_4class(cpu_out)
        gpu_hw, gpu_prt = _softmax_4class(gpu_out)
        hw_diff = np.abs(cpu_hw - gpu_hw)
        prt_diff = np.abs(cpu_prt - gpu_prt)
        hw_mae = float(hw_diff.mean())
        hw_max = float(hw_diff.max())
        prt_mae = float(prt_diff.mean())
        bad_pct = float(np.mean(hw_diff > 0.10) * 100.0)
        ok = (not has_nan) and hw_mae < 0.01 and prt_mae < 0.01
        status = "OK" if ok else "MISMATCH"
        print(
            f"[{status}] {model_path.name} | gpu_ep={gpu_providers[0]} | "
            f"hw_prob_mae={hw_mae:.5f} hw_prob_max={hw_max:.4f} prt_prob_mae={prt_mae:.5f} "
            f"pixels>0.1={bad_pct:.2f}% | "
            f"logit_mae={mean_diff:.4f} logit_max={max_diff:.4f} warm_delta={warm_delta:.5f} "
            f"nan/inf={has_nan} | cpu={cpu_run_ms:.0f}ms gpu_cold={gpu_cold_ms:.0f}ms "
            f"gpu_warm={gpu_warm_ms:.0f}ms",
            flush=True,
        )
        return ok

    if kind == "lama":
        scale = 255.0 if float(np.nanmax(np.abs(cpu_out))) <= 1.5 else 1.0
        px_diff = diff * scale
        px_mae = float(px_diff.mean())
        px_max = float(px_diff.max())
        ok = (not has_nan) and px_mae < 1.5
        status = "OK" if ok else "MISMATCH"
        print(
            f"[{status}] {model_path.name} | gpu_ep={gpu_providers[0]} | "
            f"px_mae={px_mae:.4f}/255 px_max={px_max:.2f}/255 warm_delta={warm_delta:.5f} "
            f"nan/inf={has_nan} | cpu={cpu_run_ms:.0f}ms gpu_cold={gpu_cold_ms:.0f}ms "
            f"gpu_warm={gpu_warm_ms:.0f}ms",
            flush=True,
        )
        return ok

    ok = (not has_nan) and mean_diff < 1e-2
    status = "OK" if ok else "MISMATCH"
    print(
        f"[{status}] {model_path.name} | gpu_ep={gpu_providers[0]} | "
        f"mean_abs_diff={mean_diff:.6f} max_abs_diff={max_diff:.6f} nan/inf={has_nan} | "
        f"cpu={cpu_run_ms:.0f}ms gpu_cold={gpu_cold_ms:.0f}ms gpu_warm={gpu_warm_ms:.0f}ms",
        flush=True,
    )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default=None,
        help="Target GPU device to test against CPU (defaults to DEVICE env / Settings.device).",
    )
    parser.add_argument(
        "--isnet-size",
        type=int,
        default=512,
        help="Square input tile size for segment_isnet.onnx (default: 512).",
    )
    parser.add_argument(
        "--model",
        choices=("all", "isnet", "lama"),
        default="all",
        help="Which ONNX model(s) to verify (default: all).",
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear MIGRAPHX_CACHE_DIR before running so graphs compile cleanly from scratch.",
    )
    args = parser.parse_args()

    settings = get_settings()
    device = args.device or os.environ.get("DEVICE", settings.device)

    _print_environment_info()
    if args.clear_cache:
        cache_dir = os.environ.get("MIGRAPHX_CACHE_DIR", "").strip()
        if cache_dir and Path(cache_dir).is_dir():
            for child in Path(cache_dir).iterdir():
                if child.name.startswith("."):
                    continue
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
            print(f"Cleared cached MIGraphX graphs under {cache_dir}", flush=True)

    print("Available ORT providers:", get_available_ort_providers(), flush=True)
    print(f"Testing configured device={device!r} against CPUExecutionProvider...", flush=True)

    rng = np.random.default_rng(42)
    results: dict[str, bool] = {}

    if args.model in {"all", "isnet"}:
        isnet_path = settings.resolve_segment_model()
        if isnet_path is not None:
            s = args.isnet_size
            x = rng.uniform(0.0, 1.0, size=(1, 3, s, s)).astype(np.float32) - 0.5
            results["isnet"] = _compare_model(isnet_path, {"input": x}, device=device, kind="isnet")

    if args.model in {"all", "lama"}:
        lama_path = settings.resolve_lama_model()
        if lama_path is not None:
            img = rng.uniform(0.0, 1.0, size=(1, 3, 512, 512)).astype(np.float32)
            msk = np.zeros((1, 1, 512, 512), dtype=np.float32)
            msk[:, :, 200:260, 200:260] = 1.0
            results["lama"] = _compare_model(
                lama_path, {"image": img, "mask": msk}, device=device, kind="lama"
            )

    print("\n=== Summary ===", flush=True)
    isnet_ok = results.get("isnet", True)
    lama_ok = results.get("lama", True)
    if isnet_ok and lama_ok:
        print("All tested models matched CPU cleanly! Full GPU acceleration is safe.", flush=True)
        return 0
    if not isnet_ok and lama_ok:
        print(
            "Recommendation: IS-Net mismatched on GPU while LaMa passed. "
            "Set SEGMENT_DEVICE=cpu (and keep DEVICE=rocm) in .env.",
            flush=True,
        )
        return 1
    if isnet_ok and not lama_ok:
        print(
            "Recommendation: LaMa mismatched on GPU while IS-Net passed. "
            "Set LAMA_DEVICE=cpu (and keep DEVICE=rocm) in .env.",
            flush=True,
        )
        return 1
    print(
        "Recommendation: Both models mismatched on GPU. Set DEVICE=cpu in .env for clean output.",
        flush=True,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
