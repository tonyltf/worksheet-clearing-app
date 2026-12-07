"""Install ClearSheet dependencies inside a ROCm ONNX Runtime container image.

Preserves AMD's pre-installed ``onnxruntime-migraphx`` (or ``onnxruntime-rocm``) and
pins the base image's existing ``numpy`` version as a pip constraint so packages like
``opencv-python-headless`` and ``scikit-image`` never overwrite AMD's GPU wheel or
break NumPy ABI compatibility.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


def build_install_plan(pyproject_path: Path) -> tuple[list[str], str | None]:
    """Return ``(filtered_dependencies, numpy_constraint_or_none)``."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps: list[str] = list(data["project"]["dependencies"])

    numpy_constraint: str | None = None
    try:
        numpy_constraint = f"numpy=={md.version('numpy')}"
    except md.PackageNotFoundError:
        numpy_constraint = None

    filtered: list[str] = []
    for dep in raw_deps:
        lowered = dep.strip().lower()
        if lowered.startswith("onnxruntime"):
            continue
        if numpy_constraint and lowered.startswith("numpy"):
            continue
        filtered.append(dep)
    return filtered, numpy_constraint


def verify_rocm_imports() -> list[str]:
    """Verify core runtime imports and confirm an AMD GPU ONNX Runtime EP is present."""
    import cv2  # noqa: F401
    import fastapi  # noqa: F401
    import onnxruntime as ort

    providers = list(ort.get_available_providers())
    print("Verified ROCm ORT providers:", providers, flush=True)
    if "MIGraphXExecutionProvider" not in providers and "ROCMExecutionProvider" not in providers:
        raise RuntimeError(f"Expected MIGraphX or ROCm ExecutionProvider, got: {providers}")
    return providers


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    parser.add_argument("--dry-run", action="store_true", help="Print install plan without installing.")
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip verifying AMD GPU ONNX Runtime providers after installation.",
    )
    args = parser.parse_args()

    deps, numpy_constraint = build_install_plan(args.pyproject)
    if args.dry_run:
        print("NumPy constraint:", numpy_constraint)
        print("Filtered deps:", deps)
        return 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir"]
        if numpy_constraint:
            cfile = Path(tmp_dir) / "rocm-base-constraints.txt"
            cfile.write_text(f"{numpy_constraint}\n", encoding="utf-8")
            cmd.extend(["-c", str(cfile)])
        cmd.extend(deps)
        subprocess.check_call(cmd)

    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", "."])

    if not args.skip_verify:
        verify_rocm_imports()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
