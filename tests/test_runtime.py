"""Unit tests for ONNX Runtime device & execution provider resolution (CPU/CUDA/ROCm/MIGraphX/DML)."""

from __future__ import annotations

from pathlib import Path

from app.pipeline.runtime import (
    _build_provider_specs,
    describe_active_device,
    resolve_ort_providers,
)


def test_resolve_providers_cpu_always_uses_cpu() -> None:
    avail = ["ROCMExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    assert resolve_ort_providers("cpu", available=avail) == ["CPUExecutionProvider"]
    label, providers = describe_active_device("cpu", available=avail)
    assert label == "cpu"
    assert providers == ["CPUExecutionProvider"]


def test_resolve_providers_rocm_and_migraphx_for_amd_gpu() -> None:
    rocm_avail = ["ROCMExecutionProvider", "MIGraphXExecutionProvider", "CPUExecutionProvider"]
    assert resolve_ort_providers("rocm", available=rocm_avail) == [
        "ROCMExecutionProvider",
        "MIGraphXExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert resolve_ort_providers("migraphx", available=rocm_avail) == [
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert describe_active_device("rocm", available=rocm_avail)[0] == "rocm"
    assert describe_active_device("migraphx", available=rocm_avail)[0] == "migraphx"

    # If only MIGraphX is installed, DEVICE=rocm still activates MIGraphX with CPU fallback
    migraphx_only = ["MIGraphXExecutionProvider", "CPUExecutionProvider"]
    assert resolve_ort_providers("rocm", available=migraphx_only) == [
        "MIGraphXExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert describe_active_device("rocm", available=migraphx_only)[0] == "migraphx"


def test_resolve_providers_auto_picks_best_available_gpu() -> None:
    assert describe_active_device("auto", available=["CPUExecutionProvider"])[0] == "cpu"
    assert (
        describe_active_device("auto", available=["ROCMExecutionProvider", "CPUExecutionProvider"])[0]
        == "rocm"
    )
    assert (
        describe_active_device("auto", available=["DmlExecutionProvider", "CPUExecutionProvider"])[0]
        == "dml"
    )
    assert (
        describe_active_device(
            "auto",
            available=["CUDAExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"],
        )[0]
        == "cuda"
    )


def test_resolve_providers_falls_back_cleanly_when_gpu_ep_missing() -> None:
    cpu_only = ["CPUExecutionProvider"]
    for dev in ("cuda", "rocm", "migraphx", "dml", "auto"):
        assert resolve_ort_providers(dev, available=cpu_only) == ["CPUExecutionProvider"]
        assert describe_active_device(dev, available=cpu_only)[0] == "cpu"


def test_migraphx_cache_dir_provider_options(tmp_path: Path) -> None:
    providers = ["MIGraphXExecutionProvider", "CPUExecutionProvider"]
    assert _build_provider_specs(providers, migraphx_cache_dir="") == [
        ("MIGraphXExecutionProvider", {"migraphx_fp16_enable": "0"}),
        "CPUExecutionProvider",
    ]

    cache_dir = tmp_path / ".migraphx_cache"
    specs = _build_provider_specs(
        providers,
        migraphx_cache_dir=cache_dir,
        model_path=Path("models/segment_isnet.onnx"),
    )
    expected_subdir = cache_dir / "segment_isnet"
    assert expected_subdir.is_dir()
    assert specs == [
        (
            "MIGraphXExecutionProvider",
            {
                "migraphx_fp16_enable": "0",
                "migraphx_model_cache_dir": str(expected_subdir),
            },
        ),
        "CPUExecutionProvider",
    ]


def test_per_stage_device_overrides_in_settings() -> None:
    from app.config import Settings

    inherited = Settings(device="rocm", segment_device="", lama_device="  ")  # type: ignore[arg-type]
    assert inherited.segment_device is None
    assert inherited.lama_device is None
    assert inherited.resolve_segment_device() == "rocm"
    assert inherited.resolve_lama_device() == "rocm"

    split = Settings(device="rocm", segment_device="cpu", lama_device="rocm")
    assert split.resolve_segment_device() == "cpu"
    assert split.resolve_lama_device() == "rocm"
