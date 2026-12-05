# Project Rules & Architectural Invariants

## Core Stack & Conventions
- **Backend API:** Python 3.11+ with FastAPI, Pydantic v2, and Uvicorn.
- **Async Job Queue:** Redis + BullMQ (or Celery) for decoupling image upload from GPU/CPU CV inference.
- **CV & ML Runtime:** OpenCV (`opencv-python-headless`), NumPy, PyTorch / ONNX Runtime, and `simple-lama-inpainting` (or `iopaint`).
- **Frontend (Optional Web UI):** TypeScript + React (Vite) with HTML5 Canvas for manual brush touch-ups and A4 print layout packing.
- **Containerization:** Rootless Podman / Docker compatible `Containerfile` with multi-stage builds and healthchecks.

## Strict Engineering Constraints
1. **No Destructive Downscaling:** Never resize full-page worksheet scans below 300 DPI (`~2480x3508` px for A4) prior to handwriting segmentation. Always use overlapping tile inference (`512x512` or `1024x1024` with 64px overlap) to preserve small printed fonts and thin grid lines.
2. **Color-Mode Preservation:** Do not apply global binary thresholding (`cv2.threshold`) before segmentation and inpainting. Preserve colored diagrams, illustrations, and highlights unless the user explicitly requests `bw_print` mode in post-processing.
3. **Deterministic Pipeline Order:** Every image MUST pass through `Dewarp -> Shadow Normalization -> Tile Segmentation -> Mask Dilation -> LaMa Inpainting -> Post-Processing` in strict sequence.
4. **Testing & Verification:** Every pipeline stage in `app/pipeline/` must have an isolated unit test in `tests/` using synthetic or fixture images, verifying output dimensions, dtype (`uint8`), and channel count (`BGR`/`RGB`).
