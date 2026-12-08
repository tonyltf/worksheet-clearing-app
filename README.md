# ClearSheet — AI Worksheet & Homework Clearing Service

> [!NOTE]
> **AI Authorship Disclosure:** This project — including its architecture, 5-stage CV/ML pipeline, FastAPI backend, React/TypeScript Web Studio, automated test suite, and documentation — was fully developed by **Gemini** via **Antigravity**.

Self-hosted web service and REST API for restoring photographed or scanned school worksheets to print-ready 300 DPI A4 pages. Upload single/multiple images (`JPG`, `PNG`, `WebP`, `HEIC`) or **multi-page PDFs**, and ClearSheet automatically flattens perspective, removes uneven shadows, segments handwriting & red grading marks via tiled **4-class IS-Net ONNX**, protects printed underlines/boxes, reconstructs crossings via **LaMa ONNX inpainting**, and exports lossless PNGs or multi-page A4 PDFs.

## Key Features

- **Deterministic 5-Stage CV/ML Pipeline (`app/pipeline/`):**
  1. **Dewarp & Scanner Deskew (`s1_dewarp.py`):** EXIF auto-orientation, multi-page PDF rasterization at full **300 DPI** (`pypdfium2`), Canny + 4-point homography rectification, **automatic fine scanner deskew (`±0.25°–6°`)** via horizontal Hough consensus + projection-profile sharpness (straightens skewed flatbed scans without outer desk borders), and an optional **UVDoc ONNX** curved-page unwarp plugin (`models/uvdoc.onnx`).
  2. **Illumination Normalization (`s2_illumination.py`):** Per-channel `7×7` dilation + large-kernel median & bilateral illumination removal with bounded luminance-anchored white balance, protecting **both** saturated colored diagrams **and** compact interior grayscale shaded diagrams (no pre-segmentation binary thresholding).
  3. **Tiled Semantic Handwriting Segmentation (`s3_segment.py`, `layout_prior.py`):** Native-resolution overlapping tiled inference (`512×512` or `1024×1024`, `64 px` Hann-blended overlap; static `1024×1024` on MIGraphX) using 4-class **IS-Net ONNX** (`guoguo27/handwriting-segmenter`, Apache-2.0) + **dual-scale global context prior**, optional **DocLayout-YOLO ONNX** (`models/layout_doc.onnx`) figure/title prior, calibrated chromatic pen detection, and **colored illustration, pastel banner & dotted-divider protection** (while preserving crossing pen strokes).
  4. **Rule-, Box-, Circled-Number & Operator-Protected Mask Refinement + Hybrid LaMa Inpainting (`s4_inpaint.py`):** Skew-tolerant (`±2°`) printed-rule & 4-wall rectangular fill-in-the-blank answer-box (`[ ]`) wall separation, **box-barrier-aware clickable region isolation**, printed circled question number (`①–⑳`) and math operator (`+`, `-`, `=`, `×`, `÷`, `→`) guards, crisp-black printed-text protection, tight hysteresis + halo completion, local ring-median fill for isolated strokes on white paper **and** uniform flat pastel banners, and native-resolution **LaMa ONNX** (`Carve/LaMa-ONNX`) reconstruction for strokes crossing printed lines/text.
  5. **Print Post-Processing & Native Auto-Oriented A4 Export (`s5_postprocess.py`):** Smooth **soft-knee** paper whitening (`color_clean`, zero contour banding + subtle dark-ink sharpening), **`grayscale_clean`** (crisp white paper + smooth grayscale shading for 3D geometry/diagrams on monochrome printers), `bw_print`, auto-oriented portrait/landscape 300 DPI A4 canvas packing (`2480×3508` / `3508×2480` px), and **native-resolution auto-oriented A4 PDF export** (`Lossless` or ~10× smaller `Compact Print` quality, zero destructive resampling).
- **Persistent SQLite Metadata, Active-Learning Export & Bounded Cache TTL:** Job records and learned feedback samples are stored atomically in a WAL-mode SQLite database (`storage/clearsheet.db`), while PNG/PDF artifacts live under `storage/<job_id>/` (automatic 14-day TTL cleanup of heavy intermediate Stage 2–4 caches keeps disk usage bounded, and `/api/v1/feedback/export` + `scripts/export_training_data.py` export reviewed masks/inputs for IS-Net fine-tuning).
- **Instant Keep/Erase Compositing & Fast Re-Tuning:** Toggling detected sections between **ERASE** and **KEEP** or switching **Color Clean / Grayscale / B&W Print** composites directly against cached Stage 4 outputs in **< 0.2 s** (zero LaMa re-inference, lazy multi-page PDF rebuild). Adjusting **Sensitivity** (`0.10–0.90`) re-runs only Stages 4 & 5 on **This Page** or **All Pages**.
- **Interactive Per-Section Erase / Keep Selector & Cross-Page Pattern Propagation:** Click any tightly grouped region box, its `#ID ERASE/KEEP` headline badge, or any row in the synchronized side list (with an optional **Show exact mask** pixel overlay) to toggle between **ERASE** and **KEEP**. On multi-page workbooks, click **Apply Pattern to All Pages** to learn from the current page's KEEP/ERASE selections and instantly auto-keep matching printed elements across all remaining pages via cached compositing.
- **Persistent Learned Keep/Erase Profile (`storage/clearsheet.db`):** Selective KEEP/ERASE clicks automatically teach a lightweight visual + spatial matcher (CIELAB ink color, chroma, stroke thickness, fill density, IS-Net probabilities, and margin corner position) that auto-protects matching recurring printed elements (`AUTO` badge) on future uploads — controllable via the upload **Learned Profile** toggle and **Reset** button.
- **4-Tool Manual Touch-Up & Draw Studio:** HTML5 Canvas tools (`White Eraser`, `Restore Original`, `Draw Pen` with ink colors, and `Add Text`) with true-to-scale circular brush cursor preview, `[` / `]` resize shortcuts, and Undo/Redo/Reset; edits persist across page switches and are included in multi-page A4 PDF exports.
- **Real-Time SSE Progress & Crash-Safe Job Recovery:** Streams live per-stage updates over Server-Sent Events (`GET /api/v1/jobs/{id}/events`, backed by Redis Pub/Sub in distributed mode and in-process async queues in inline mode), automatically marks interrupted jobs as retryable on service restart, and provides one-click **Cancel** and **Retry** controls.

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

# Scale horizontally across multiple pages or concurrent jobs
podman compose up --build --scale worker=4

# Watch worker progress (helpful during first-run GPU kernel compilation)
podman compose logs -f worker
```

> [!TIP]
> **How `storage/` is mounted in Compose:** [`docker-compose.yml`](docker-compose.yml) mounts a **named volume** (`worksheet_storage:/data/storage`) shared between `api` and `worker` — it does **not** write into `./storage/` in your repo checkout unless you explicitly switch the volume line to a host bind mount (for example, `./storage:/data/storage:U,Z` on rootless Podman + SELinux). Using a named volume avoids host UID/GID permission issues and keeps `clearsheet.db` (SQLite WAL metadata), per-job PNG/PDF artifacts, and `.migraphx_cache` intact across container rebuilds. Inspect its location with `podman volume ls` and `podman volume inspect <volume_name>`.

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

Configure via environment variables or a `.env` file in the repo root (loaded automatically by [`Settings`](app/config.py) and Compose):

| Variable | Default | Description |
| --- | --- | --- |
| `DEVICE` | `auto` | Inference device: `auto` (picks first available GPU EP, else CPU), `cpu`, `cuda` (NVIDIA), `rocm` / `migraphx` (AMD ROCm on Linux), or `dml` (Windows DirectML) |
| `SEGMENT_DEVICE` | *(inherits `DEVICE`)* | Optional per-stage device override for Stage 3 IS-Net ONNX (e.g. `SEGMENT_DEVICE=cpu` if MIGraphX has IS-Net parity issues while keeping LaMa on GPU) |
| `LAMA_DEVICE` | *(inherits `DEVICE`)* | Optional per-stage device override for Stage 4 LaMa ONNX (e.g. `LAMA_DEVICE=cpu` if a GPU EP has `DFT`/inpainting artifacts while keeping Stage 3 IS-Net on GPU) |
| `INPAINT_BACKEND` | `auto` | `auto` (uses LaMa ONNX if present), `onnx`, `simple_lama`, or `opencv` (fast ~1–2 s CPU fallback with line bridging) |
| `ENABLE_DESKEW` | `true` | Automatic Stage 1b fine scanner deskew (`±0.25°–6°`) for tilted flatbed scans & cropped photos |
| `ENABLE_CURVED_UNWARP` | `false` | Opt-in curved open-workbook unwarping when optional `models/uvdoc.onnx` is present |
| `ENABLE_GLOBAL_CONTEXT_PRIOR` | `true` | Dual-scale static-shape full-page IS-Net overview pass on multi-tile scans to reduce large-header/diagram false positives |
| `PREWARM_MODELS` | `false` (`true` on ROCm worker) | Pre-load and warm ONNX sessions on worker startup so the first uploaded worksheet skips GPU `.mxr` load latency |
| `CACHE_RETENTION_DAYS` | `14` | Days to retain heavy Stage 2–4 intermediate cache PNGs before pruning on startup (`0` = keep forever; preserves final PNGs/PDFs) |
| `QUEUE_MODE` | `inline` | `inline` (single-process multi-page thread pool) or `redis` (horizontal page-level fan-out/fan-in across workers) |
| `PAGE_CONCURRENCY` | `2` | Pages processed concurrently inside `uvicorn` when `QUEUE_MODE=inline` (shares 1 ONNX model copy in RAM) |
| `ORT_INTRA_OP_NUM_THREADS` | `0` | ONNX Runtime CPU threads per session (`0` = auto-balanced across `PAGE_CONCURRENCY` in inline mode) |
| `DATABASE_PATH` | `<storage>/clearsheet.db` | Optional override path for the WAL-mode SQLite metadata database (jobs & learned feedback) |
| `MIGRAPHX_CACHE_DIR` | `<storage>/.migraphx_cache` | Persistent directory for per-model compiled AMD MIGraphX `.mxr` graphs (avoids recompiling after restarts) |
| `MIOPEN_FIND_MODE` | `FAST` *(ROCm image)* | MIOpen conv solver mode (`FAST` uses heuristics + persisted `/data/storage/.miopen_cache` DB to avoid slow cold tuning) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URI when `QUEUE_MODE=redis` |
| `TILE_SIZE` | `512` | Base tile size (`512` or `1024`; dynamic IS-Net auto-uses `1024` on pages `>= 1024 px` and stays static `1024` on MIGraphX) |
| `TILE_OVERLAP` | `64` | Overlap in pixels between adjacent tiles |
| `PDF_RENDER_DPI` | `300.0` | Rasterization DPI for uploaded multi-page PDFs |
| `MAX_PDF_PAGES` | `30` | Maximum pages expanded per upload batch |
| `MAX_PDF_UPLOAD_BYTES` | `52428800` | Max PDF upload size (50 MB; images are capped at 20 MB each) |

---

## GPU & Accelerator Setup

ClearSheet uses ONNX Runtime execution providers configured via `DEVICE` (in `.env` or environment). Setting `DEVICE=rocm` (or `cuda`/`dml`) by itself only selects the provider if the matching GPU-enabled ONNX Runtime wheel and GPU device nodes are present — otherwise ClearSheet logs a warning and falls back safely to `CPUExecutionProvider`.

Verify the active provider at any time via `GET /health` (`device`, `configured_device`, `segment_device`, `lama_device`, `active_provider`, `available_providers`) or by hovering the status pill in the Web UI header.

### 1. AMD Radeon / ROCm 7.2+ (MIGraphX — Fedora & Ubuntu)

#### Host Prerequisites
1. Install the ROCm kernel/runtime packages for your distro and verify `rocm-smi` detects your GPU.
2. Add your Linux user to both `video` and `render` so `/dev/kfd` and `/dev/dri/renderD*` are accessible without root:
   ```bash
   sudo usermod -aG video,render "$USER"
   # Log out and log back in (or reboot), then verify:
   groups
   ls -l /dev/kfd /dev/dri/renderD*
   ```

#### Option A — Rootless Podman Compose (`compose.rocm.yml`, Recommended)
[`Containerfile.rocm`](Containerfile.rocm) builds on AMD's official `docker.io/rocm/onnxruntime:rocm7.2.2_ub24.04_ort1.23_torch2.10.0` image (matching ROCm 7.2.x hosts) and [`compose.rocm.yml`](compose.rocm.yml) passes `/dev/kfd` and `/dev/dri` into both `api` and `worker`:

```bash
# Start Redis + ROCm API + ROCm Worker
podman compose -f docker-compose.yml -f compose.rocm.yml up --build

# Follow worker logs (recommended on first run)
podman compose -f docker-compose.yml -f compose.rocm.yml logs -f worker
```

**Important ROCm / Podman notes:**
- **First-run MIGraphX & MIOpen warmup (30–120 s):** On the very first boot/job, `MIGraphXExecutionProvider` compiles IS-Net and LaMa ONNX graphs in FP32 (`migraphx_fp16_enable=0`) into isolated per-model subdirectories under `/data/storage/.migraphx_cache/<model_stem>` and caches MIOpen kernels under `/data/storage/.miopen_cache` (with `MIOPEN_FIND_MODE=FAST`). `compose.rocm.yml` sets `PREWARM_MODELS=true` on `worker` so cached `.mxr` graphs load into VRAM at startup before your first upload arrives.
- **Verifying GPU numerical parity:** If you ever see visual smearing on a particular AMD GPU architecture, run the parity check via a one-off container (avoids rootless `crun` `oom_score_adj` permission errors on `podman exec`):
  ```bash
  podman compose -f docker-compose.yml -f compose.rocm.yml run --rm --no-deps worker python scripts/verify_ort_parity.py
  ```
  The script tests both `segment_isnet.onnx` (softmax probability parity) and `lama_fp32.onnx` (pixel MAE) against CPU and prints the exact `.env` recommendation (`SEGMENT_DEVICE=cpu`, `LAMA_DEVICE=cpu`, or `DEVICE=cpu`) if either model mismatches on your GPU driver.
- **Fedora / `docker-compose` + rootless Podman group passthrough:** `compose.rocm.yml` uses the standard OCI annotation `run.oci.keep_original_groups: "1"` (instead of Podman-CLI-only `group_add: [keep-groups]`), so it works cleanly even when `podman compose` delegates to Docker's `docker-compose` plugin. If your Compose plugin strips `annotations` and you see permission errors on `/dev/kfd`, either add `annotations = ["run.oci.keep_original_groups=1"]` under `[containers]` in `~/.config/containers/containers.conf` or install native `podman-compose`.
- **SELinux (Fedora/RHEL):** `compose.rocm.yml` sets `security_opt: [label=disable]` so containers can access `/dev/kfd` and `./models` out of the box. Alternatively, run `sudo setsebool -P container_use_devices 1` and remove `label=disable`.
- **Optional `.env` overrides:** Add `HSA_OVERRIDE_GFX_VERSION=11.0.0` (only if your Radeon/Ryzen iGPU needs an architecture override) or `ROCR_VISIBLE_DEVICES=0` in `.env` — `compose.rocm.yml` forwards both automatically.
- **Expected `/health` output:** `"device": "migraphx"`, `"active_provider": "MIGraphXExecutionProvider"`.

#### Option B — Native Host `.venv` (Linux)
```bash
# Replace CPU onnxruntime with AMD's wheel matching your host ROCm release:
#   ROCm 7.2+: onnxruntime-migraphx (rocm-rel-7.2.2/)
#   ROCm 6.4:  onnxruntime-rocm (rocm-rel-6.4.2/)
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python onnxruntime-migraphx -f https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.2/

# Verify provider detection and launch (or put DEVICE=rocm in .env)
.venv/bin/python -c "import onnxruntime as ort; print(ort.get_available_providers())"
DEVICE=rocm .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 2. NVIDIA CUDA (Linux & Windows)

```bash
# Native .venv: replace CPU onnxruntime with onnxruntime-gpu
uv pip uninstall --python .venv/bin/python onnxruntime
uv pip install --python .venv/bin/python onnxruntime-gpu

# Put DEVICE=cuda (or DEVICE=auto) in .env and start
DEVICE=cuda .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```
*(For Docker/Podman with NVIDIA Container Toolkit, build with `onnxruntime-gpu` installed and attach GPUs via `--gpus all` or Podman CDI `--device nvidia.com/gpu=all`.)*

### 3. Windows DirectML (AMD / Intel / NVIDIA GPUs on Windows)

```powershell
uv pip uninstall --python .venv\Scripts\python.exe onnxruntime
uv pip install --python .venv\Scripts\python.exe onnxruntime-directml
$env:DEVICE="dml"
.venv\Scripts\uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### 4. Fast CPU-Only Mode

Keeps full IS-Net ONNX segmentation while running ~50× faster Stage 4 line-bridging inpainting on CPU:
```bash
INPAINT_BACKEND=opencv PAGE_CONCURRENCY=4 .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## REST API Summary

| Method & Endpoint | Description |
| --- | --- |
| `GET /health` | Service status, active resolved `device` / `segment_device` / `lama_device` / `active_provider` / `available_providers`, and loaded ONNX model flags |
| `GET /api/v1/feedback` | Inspect learned Keep/Erase sample counts stored in `storage/clearsheet.db` (`feedback_samples`) |
| `DELETE /api/v1/feedback` | Reset and clear all learned Keep/Erase preferences |
| `GET /api/v1/feedback/export` | Export completed/reviewed worksheet inputs, final masks, and cleaned outputs as a ZIP training dataset (`?reviewed_only=true`) for IS-Net fine-tuning |
| `POST /api/v1/storage/prune-cache` | Prune stale Stage 2–4 intermediate cache PNGs older than `?retention_days=14` while preserving final cleaned PNGs & PDFs |
| `GET /api/v1/jobs` | List saved worksheet records from SQLite (`storage/clearsheet.db`), newest first, with optional `?limit=50&status=...&q=...` filters |
| `POST /api/v1/jobs` | Upload images (`jpg/png/webp/heic`) and/or multi-page `.pdf` via `multipart/form-data` (`files[]` or `files`, `mode=color_clean\|grayscale_clean\|bw_print`, optional `use_learned_profile=true`). Returns `202 Accepted` |
| `GET /api/v1/jobs/{job_id}` | Fetch current status, progress (`0–100`), active stage, `revision`, artifact URLs, and per-page detected `regions` |
| `GET /api/v1/jobs/{job_id}/events` | Stream live `JobStatusResponse` updates over Server-Sent Events (`text/event-stream`) until completion or failure |
| `POST /api/v1/jobs/{job_id}/cancel` | Cancel a queued or in-progress job so remaining page tasks are skipped immediately |
| `POST /api/v1/jobs/{job_id}/retry` | Re-enqueue a failed, interrupted, or cancelled job using its persisted input files (`202 Accepted`) |
| `DELETE /api/v1/jobs/{job_id}` | Permanently delete a saved worksheet record from SQLite and all its stored files |
| `POST /api/v1/jobs/{job_id}/reprocess` | Re-apply `sensitivity`, `mode`, and/or `keep_regions` (single `page` or all pages) using cached Stage 2 & 3 intermediates and optionally learn selective Keep/Erase feedback |
| `POST /api/v1/jobs/{job_id}/pages/{page}/propagate-keep` | Learn KEEP/ERASE signatures from one page and instantly auto-keep matching printed elements across all remaining pages via cached compositing |
| `POST /api/v1/jobs/{job_id}/pages/{page}/touchup` | Save manual HTML5 Canvas edits for a page so multi-page PDF exports include them |
| `GET /api/v1/jobs/{job_id}/files/{filename}` | Download an individual PNG or PDF artifact |
| `GET /api/v1/jobs/{job_id}/result` | Download final cleaned page PNG or native-resolution auto-oriented multi-page A4 PDF (`?format=png\|pdf&page=1&fit_a4=true&margin_mm=0&quality=lossless\|compact`) |
| `POST /api/v1/export/a4` | Pack any uploaded PNG canvas onto an auto-oriented 300 DPI A4 PNG or native-resolution PDF (`margin_mm` default `0.0`, `pdf_quality=lossless\|compact`) |

---

## Testing & Linting

```bash
# Run all 58 unit & integration tests (Stages 1–5, fine scanner deskew, grayscale diagram protection, layout prior, box/circled/operator guards, barrier-aware regions, pastel banner fill, grayscale_clean, landscape A4 & compact PDF, SQLite metadata/cache TTL/dataset export, feedback learning, runtime providers, SSE, recovery, cancel/retry, IS-Net ONNX, LaMa ONNX, API, PDF, Redis worker)
.venv/bin/pytest -v

# Lint Python code
.venv/bin/ruff check app tests scripts

# Type-check and build frontend
npm --prefix frontend run build
```

See [SPEC.md](./SPEC.md), [AGENTS.md](./AGENTS.md), and [frontend/README.md](./frontend/README.md) for detailed architecture and engineering invariants.
