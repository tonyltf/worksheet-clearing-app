"""ONNX Runtime execution provider resolution for CPU, NVIDIA CUDA, and AMD ROCm/MIGraphX/DirectML."""

from __future__ import annotations

import logging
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

    # Optional registration for newer AMD MIGraphX EP plugin wheels if installed
    try:
        import onnxruntime_ep_migraphx  # type: ignore[import-not-found]

        if hasattr(onnxruntime_ep_migraphx, "get_library_path") and hasattr(
            ort, "register_execution_provider_library"
        ):
            ort.register_execution_provider_library(
                "MIGraphXExecutionProvider",
                onnxruntime_ep_migraphx.get_library_path(),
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
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if "DmlExecutionProvider" in providers:
        # DirectML requires disabling memory pattern and using sequential execution
        sess_opts.enable_mem_pattern = False
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    if intra_op_num_threads > 0:
        sess_opts.intra_op_num_threads = intra_op_num_threads

    try:
        return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)
    except Exception as exc:
        if providers == ["CPUExecutionProvider"]:
            raise
        logger.warning(
            "Failed initializing ONNX session %s with providers %s (%s); "
            "falling back to CPUExecutionProvider.",
            model_path,
            providers,
            exc,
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
