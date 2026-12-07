"""ONNX Runtime execution provider resolution for CPU, NVIDIA CUDA, and AMD ROCm/MIGraphX/DirectML."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from app.schemas import DeviceType

logger = logging.getLogger(__name__)

_AUTO_PRIORITY = (
    "CUDAExecutionProvider",
    "ROCMExecutionProvider",
    "MIGraphXExecutionProvider",
    "DmlExecutionProvider",
)

_PROVIDER_LABELS = {
    "CUDAExecutionProvider": "cuda",
    "ROCMExecutionProvider": "rocm",
    "MIGraphXExecutionProvider": "migraphx",
    "DmlExecutionProvider": "dml",
    "CPUExecutionProvider": "cpu",
}


def get_available_ort_providers() -> list[str]:
    """Return ONNX Runtime providers available in the current environment."""
    try:
        import onnxruntime as ort
    except Exception:
        return []

    # Optional registration for newer AMD MIGraphX EP plugin wheels (ROCm 10+ / ORT 1.24+)
    try:
        import onnxruntime_ep_migraphx as migx_ep  # type: ignore[import-not-found]

        if hasattr(ort, "register_execution_provider_library"):
            if hasattr(migx_ep, "get_ep_names") and hasattr(migx_ep, "get_library_paths"):
                for ep_name, lib_path in zip(
                    migx_ep.get_ep_names(),
                    migx_ep.get_library_paths(),
                    strict=False,
                ):
                    ort.register_execution_provider_library(ep_name, lib_path)
            elif hasattr(migx_ep, "get_library_path"):
                ort.register_execution_provider_library(
                    "MIGraphXExecutionProvider",
                    migx_ep.get_library_path(),
                )
    except Exception:
        pass

    return list(ort.get_available_providers())


def resolve_ort_providers(
    device: DeviceType = "cpu",
    available: list[str] | None = None,
) -> list[str]:
    """Build ordered ONNX Runtime provider list for the requested device with CPU fallback."""
    avail = list(available) if available is not None else get_available_ort_providers()
    avail_set = set(avail)

    requested: list[str] = []
    if device == "cpu":
        requested = []
    elif device == "cuda":
        requested = ["CUDAExecutionProvider"]
    elif device == "rocm":
        requested = ["ROCMExecutionProvider", "MIGraphXExecutionProvider"]
    elif device == "migraphx":
        requested = ["MIGraphXExecutionProvider", "ROCMExecutionProvider"]
    elif device == "dml":
        requested = ["DmlExecutionProvider"]
    elif device == "auto":
        requested = list(_AUTO_PRIORITY)

    providers = [ep for ep in requested if ep in avail_set]
    if "CPUExecutionProvider" in avail_set or not providers:
        providers.append("CPUExecutionProvider")
    return providers


def _build_provider_specs(
    providers: list[str],
    migraphx_cache_dir: str | Path | None = None,
    model_path: str | Path | None = None,
) -> list[str | tuple[str, dict[str, str]]]:
    """Attach optional provider options (such as isolated per-model MIGraphX .mxr cache & FP32)."""
    cache_raw = (
        str(migraphx_cache_dir)
        if migraphx_cache_dir is not None
        else os.environ.get("MIGRAPHX_CACHE_DIR", "").strip()
    )
    specs: list[str | tuple[str, dict[str, str]]] = []
    for ep in providers:
        if ep == "MIGraphXExecutionProvider":
            opts: dict[str, str] = {"migraphx_fp16_enable": "0"}
            if cache_raw:
                cache_path = Path(cache_raw)
                if model_path is not None:
                    cache_path = cache_path / Path(model_path).stem
                try:
                    cache_path.mkdir(parents=True, exist_ok=True)
                    opts["migraphx_model_cache_dir"] = str(cache_path)
                except OSError as exc:
                    logger.warning("Could not create MIGraphX cache dir %s: %s", cache_path, exc)
            specs.append((ep, opts))
            continue
        specs.append(ep)
    return specs


def describe_active_device(
    device: DeviceType = "cpu",
    available: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Return (active_short_label, ordered_providers) for healthcheck and UI display."""
    providers = resolve_ort_providers(device=device, available=available)
    primary = providers[0] if providers else "CPUExecutionProvider"
    return _PROVIDER_LABELS.get(primary, primary.lower()), providers


def create_ort_session(
    model_path: str | Path,
    device: DeviceType = "cpu",
    intra_op_num_threads: int = 0,
):
    """Create an ONNX Runtime InferenceSession with graceful fallback to CPU on GPU EP errors."""
    import onnxruntime as ort

    providers = resolve_ort_providers(device=device)
    provider_specs = _build_provider_specs(providers, model_path=model_path)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if "DmlExecutionProvider" in providers:
        # DirectML requires disabling memory pattern and using sequential execution
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    if intra_op_num_threads > 0:
        sess_opts.intra_op_num_threads = intra_op_num_threads

    if "MIGraphXExecutionProvider" in providers:
        logger.info(
            "Creating ONNX session for %s with providers=%s "
            "(first run on MIGraphX compiles GPU kernels and may take 30-120s)...",
            Path(model_path).name,
            providers,
        )

    try:
        session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=provider_specs)
        logger.info(
            "Loaded ONNX model %s with active providers=%s",
            Path(model_path).name,
            session.get_providers(),
        )
        return session
    except Exception as exc:
        last_exc: Exception = exc
        # If provider options (e.g. migraphx_model_cache_dir) were rejected, retry plain GPU EP
        if provider_specs != providers:
            try:
                session = ort.InferenceSession(
                    str(model_path), sess_options=sess_opts, providers=providers
                )
                logger.info(
                    "Loaded ONNX model %s with active providers=%s",
                    Path(model_path).name,
                    session.get_providers(),
                )
                return session
            except Exception as retry_exc:
                last_exc = retry_exc

        if providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "Failed initializing ONNX session %s with providers %s (%s); "
            "falling back to CPUExecutionProvider.",
            model_path,
            providers,
            last_exc,
        )
        cpu_opts = ort.SessionOptions()
        cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_num_threads > 0:
            cpu_opts.intra_op_num_threads = intra_op_num_threads
        return ort.InferenceSession(
            str(model_path),
            sess_options=cpu_opts,
            providers=["CPUExecutionProvider"],
        )
