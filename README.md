# ClearSheet — AI Worksheet & Homework Clearing Service

> [!NOTE]
> **AI Authorship Disclosure:** This project — including its architecture, 5-stage CV/ML pipeline, FastAPI backend, React/TypeScript Web Studio, automated test suite, and documentation — was fully developed by **Gemini** via **Antigravity**.

Self-hosted web service and REST API for restoring photographed or scanned school worksheets to print-ready 300 DPI A4 pages. Upload single/multiple images (`JPG`, `PNG`, `WebP`, `HEIC`) or **multi-page PDFs**, and ClearSheet automatically flattens perspective, removes uneven shadows, segments handwriting & red grading marks via tiled **4-class IS-Net ONNX**, protects printed underlines/boxes, reconstructs crossings via **LaMa ONNX inpainting**, and exports lossless PNGs or multi-page A4 PDFs.

## Key Features

- **Deterministic 5-Stage CV/ML Pipeline (`app/pipeline/`):**
  1. **Dewarp (`s1_dewarp.py`):** EXIF auto-orientation, multi-page PDF rasterization at full **300 DPI** (`pypdfium2`), Canny + 4-point contour detection, native-resolution perspective rectification.
  2. **Illumination Normalization (`s2_illumination.py`):** Per-channel `7×7` dilation + large-kernel median illumination removal while protecting solid colored diagrams/illustrations (no pre-segmentation binary thresholding).
  3. **Tiled Semantic Handwriting Segmentation (`s3_segment.py`):** Native-resolution overlapping tiled inference (`512×512` or `1024×1024`, `64 px` Hann-blended overlap) using 4-class **IS-Net ONNX** (`guoguo27/handwriting-segmenter`, Apache-2.0), calibrated chromatic pen detection, and **printed colored illustration & pastel panel protection** (preserves cartoons, milk/juice diagrams, pastel equation banners, and colored printed labels).
  4. **Rule- & Box-Protected Mask Refinement & Hybrid LaMa Inpainting (`s4_inpaint.py`):** Morphological printed-rule & small rectangular fill-in-the-blank answer-box (`[ ]`) guard, stronger IS-Net printed-text protection, tight hysteresis + halo completion, clean non-overlapping section extraction, local paper fill for isolated blank-paper strokes, and native-resolution **LaMa ONNX** (`Carve/LaMa-ONNX`) reconstruction for strokes crossing printed lines/text.
  5. **Print Post-Processing & A4 Export (`s5_postprocess.py`):** `color_clean` (snaps `L > 240` paper to `#FFFFFF` while preserving colors), `bw_print`, 300 DPI A4 canvas packing (`2480×3508` px with configurable extra border — defaults to `0 mm` Full A4 so already-A4 scans don't shrink, with `5 / 10 / 15 mm` presets for cropped camera captures), lossless PNG, and multi-page A4 PDF (`img2pdf`).
- **Persistent Records & Session History:** Every uploaded worksheet is saved on disk under `storage/<job_id>/` and listed in the **Recent Worksheets** panel (survives browser refreshes and server restarts; active jobs also sync with `?job=<id>` in the URL).
- **Instant Keep/Erase Compositing & Fast Re-Tuning:** Toggling detected sections between **ERASE** and **KEEP** or switching **Color Clean / B&W Print** composites directly against cached Stage 4 outputs in **< 0.2 s** (zero LaMa re-inference, lazy multi-page PDF rebuild). Adjusting **Sensitivity** (`0.10–0.90`) re-runs only Stages 4 & 5 on **This Page** or **All Pages**.
- **Interactive Per-Section Erase / Keep Selector & Cross-Page Pattern Propagation:** Click any tightly grouped region box, its `#ID ERASE/KEEP` headline badge, or any row in the synchronized side list (with an optional **Show exact mask** pixel overlay) to toggle between **ERASE** and **KEEP**. On multi-page workbooks, click **Apply Pattern to All Pages** to learn from the current page's KEEP/ERASE selections and instantly auto-keep matching printed elements across all remaining pages via cached compositing.
- **Persistent Learned Keep/Erase Profile (`storage/feedback_profile.json`):** Selective KEEP/ERASE clicks automatically teach a lightweight visual + spatial matcher (CIELAB ink color, chroma, stroke thickness, fill density, IS-Net probabilities, and margin corner position) that auto-protects matching recurring printed elements (`AUTO` badge) on future uploads — controllable via the upload **Learned Profile** toggle and **Reset** button.
- **4-Tool Manual Touch-Up & Draw Studio:** HTML5 Canvas tools (`White Eraser`, `Restore Original`, `Draw Pen` with ink colors, and `Add Text`) with true-to-scale circular brush cursor preview, `[` / `]` resize shortcuts, and Undo/Redo/Reset; edits persist across page switches and are included in multi-page A4 PDF exports.

---

## Quick Start (Local Development)

### Prerequisites
- Python 3.11+ (`uv` recommended)
- Node.js 22+
- System libraries (Linux/Ubuntu): `libgl1`, `libglib2.0-0`, `libheif-dev`, and optionally `redis-server`

### Setup & Run

```bash
# 1. Create virtualenv and install Python dependencies
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# 2. Download pretrained ONNX weights (IS-Net segmentation + LaMa inpainting, ~366 MB total)
.venv/bin/python scripts/download_models.py

# 3. Build the React + TypeScript Web UI
npm --prefix frontend ci
npm --prefix frontend run build

# 4. Start the API + Web UI server
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open the Web UI at `http://localhost:8000` (API docs at `http://localhost:8000/docs`).

### Containerized Deployment (Rootless Podman / Docker)

Download model weights into `./models/` first (mounted read-only into containers):
```bash
python3 scripts/download_models.py
```

**Option 1 — Podman Compose (Redis + API + horizontally scalable workers):**
```bash
# Start Redis + API + 1 Worker (works with podman compose, podman-compose, or docker compose)
podman compose up --build

# Scale horizontally across multiple pages of the same multi-page PDF
podman compose up --build --scale worker=4
```

**Option 2 — Single Rootless Podman Container (no Redis or Compose needed):**
```bash
podman build -t localhost/clearsheet:latest -f Containerfile .

# Run with a named volume for persistent worksheet history
podman run --rm -p 8000:8000 \
  -v ./models:/app/models:ro \
  -v clearsheet_storage:/data/storage \
  -e PAGE_CONCURRENCY=4 \
  localhost/clearsheet:latest
```
*(Want to bind-mount `./storage` directly on the host with rootless Podman? Pass `-v ./storage:/data/storage:U`. On SELinux hosts like Fedora/RHEL, append `:Z` to host bind mounts, e.g. `-v ./models:/app/models:ro,Z`.)*

---

## Configuration & Performance Options

Configure via environment variables or `.env` (see [`Settings`](app/config.py)):

| Variable | Default | Description |
| --- | --- | --- |
| `DEVICE` | `auto` | Inference device: `auto` (picks first available GPU EP, else CPU), `cpu`, `cuda` (NVIDIA), `rocm` / `migraphx` (AMD ROCm on Linux), or `dml` (Windows DirectML) |
| `INPAINT_BACKEND` | `auto` | `auto` (uses LaMa ONNX if present), `onnx`, `simple_lama`, or `opencv` (fast ~1–2 s CPU fallback with line bridging) |
| `QUEUE_MODE` | `inline` | `inline` (single-process multi-page thread pool) or `redis` (horizontal page-level fan-out/fan-in across workers) |
| `PAGE_CONCURRENCY` | `2` | Pages processed concurrently inside `uvicorn` when `QUEUE_MODE=inline` (shares 1 ONNX model copy in RAM) |
| `ORT_INTRA_OP_NUM_THREADS` | `0` | ONNX Runtime CPU threads per session (`0` = auto-balanced across `PAGE_CONCURRENCY` in inline mode) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URI when `QUEUE_MODE=redis` |
| `TILE_SIZE` | `512` | Base tile size (`512` or `1024`; dynamic IS-Net auto-uses `1024` on pages `>= 1024 px`) |
| `TILE_OVERLAP` | `64` | Overlap in pixels between adjacent tiles |
| `PDF_RENDER_DPI` | `300.0` | Rasterization DPI for uploaded multi-page PDFs |
| `MAX_PDF_PAGES` | `30` | Maximum pages expanded per upload batch |
| `MAX_PDF_UPLOAD_BYTES` | `52428800` | Max PDF upload size (50 MB; images are capped at 20 MB each) |

**AMD Radeon GPU Acceleration (ROCm 7.2+ / MIGraphX — Fedora & Ubuntu):**

*Option A — Rootless Podman Compose (recommended for ROCm 7.2+ hosts):*
```bash
# 1. Ensure your host user belongs to video & render groups (`groups`)
# 2. Build Containerfile.rocm (official rocm/onnxruntime ROCm 7.2.2 + MIGraphX) & attach /dev/kfd + /dev/dri:
podman compose -f docker-compose.yml -f compose.rocm.yml up --build
```
*(In ROCm 7.2 / ONNX Runtime 1.23+, AMD uses `MIGraphXExecutionProvider`; `DEVICE=rocm` activates it automatically and caches compiled `.mxr` graphs under `/data/storage/.migraphx_cache` so restarts stay fast. Optional `HSA_OVERRIDE_GFX_VERSION=...` in `.env` is forwarded automatically. `compose.rocm.yml` uses the OCI annotation `run.oci.keep_original_groups=1` so it works cleanly with both `docker-compose` on Podman's socket and `podman-compose`.)*

*Option B — Native host `.venv`:*
```bash
# Replace CPU onnxruntime with AMD's ROCm/MIGraphX wheel matching your host ROCm release:
#   ROCm 7.2+: onnxruntime-migraphx (rocm-rel-7.2.2/)
#   ROCm 6.4:  onnxruntime-rocm (rocm-rel-6.4.2/)
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python onnxruntime-migraphx -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/

# Verify provider detection and launch (DEVICE=rocm or DEVICE=auto in .env)
.venv/bin/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
DEVICE=rocm .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(If a GPU op fails to initialize, ClearSheet logs a warning and falls back safely to `CPUExecutionProvider`. Check `/health` or hover the header status pill to see the active execution provider.)*

**Horizontal scaling for multi-page PDFs (`QUEUE_MODE=redis`):**
```bash
# Scale to 4 parallel workers across pages of the same multi-page PDF
podman compose up --build --scale worker=4
```

**Fast CPU-only mode** (keeps full IS-Net ONNX segmentation, runs ~50× faster Stage 4 on CPU):
```bash
INPAINT_BACKEND=opencv PAGE_CONCURRENCY=4 .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## REST API Summary

| Method & Endpoint | Description |
| --- | --- |
| `GET /health` | Service status, active resolved `device` / `active_provider` / `available_providers`, and loaded ONNX model flags |
| `GET /api/v1/feedback` | Inspect learned Keep/Erase sample counts stored in `storage/feedback_profile.json` |
| `DELETE /api/v1/feedback` | Reset and clear all learned Keep/Erase preferences |
| `GET /api/v1/jobs` | List saved worksheet records from disk (`storage/*/job.json`), newest first, with thumbnails and metadata |
| `POST /api/v1/jobs` | Upload images (`jpg/png/webp/heic`) and/or multi-page `.pdf` via `multipart/form-data` (`files[]` or `files`, optional `use_learned_profile=true`). Returns `202 Accepted` |
| `GET /api/v1/jobs/{job_id}` | Poll status, progress (`0–100`), active stage, `revision`, artifact URLs, and per-page detected `regions` |
| `DELETE /api/v1/jobs/{job_id}` | Permanently delete a saved worksheet record and all its stored files |
| `POST /api/v1/jobs/{job_id}/reprocess` | Re-apply `sensitivity`, `mode`, and/or `keep_regions` (single `page` or all pages) using cached Stage 2 & 3 intermediates and optionally learn selective Keep/Erase feedback |
| `POST /api/v1/jobs/{job_id}/pages/{page}/propagate-keep` | Learn KEEP/ERASE signatures from one page and instantly auto-keep matching printed elements across all remaining pages via cached compositing |
| `POST /api/v1/jobs/{job_id}/pages/{page}/touchup` | Save manual HTML5 Canvas edits for a page so multi-page PDF exports include them |
| `GET /api/v1/jobs/{job_id}/files/{filename}` | Download an individual PNG or PDF artifact |
| `GET /api/v1/jobs/{job_id}/result` | Download final cleaned page PNG or multi-page A4 PDF (`?format=png|pdf&page=1&fit_a4=true&margin_mm=0`) |
| `POST /api/v1/export/a4` | Pack any uploaded PNG canvas onto a 300 DPI A4 (`2480×3508` px) PNG or PDF with configurable `margin_mm` (default `0.0`) |

---

## Testing & Linting

```bash
# Run all 42 unit & integration tests (Stages 1–5, feedback learning, runtime providers, IS-Net ONNX, LaMa ONNX, API, favicon, history, PDF, Redis worker)
.venv/bin/pytest -v

# Lint Python code
.venv/bin/ruff check app tests scripts

# Type-check and build frontend
npm --prefix frontend run build
```

See [SPEC.md](./SPEC.md), [AGENTS.md](./AGENTS.md), and [frontend/README.md](./frontend/README.md) for detailed architecture and engineering invariants.
