# Specification: AI Worksheet & Homework Clearing Service

## 1. Overview & Goal
Build a self-hosted web service and REST API that replicates commercial worksheet-clearing apps (e.g., GradeUp by PIXELCELL, CamScanner De-handwriting). Users upload photographed or scanned school worksheets (single/multi-page images or multi-page PDFs) containing handwritten answers (pencil, blue/black pen) and red teacher grading marks; the service automatically flattens perspective, removes shadows, segments handwriting from printed text/lines, protects printed underlines/boxes, inpaints broken lines/backgrounds, allows per-section Keep/Erase review and manual canvas touch-ups/drawing, and outputs print-ready 300 DPI A4 images or multi-page PDFs.

---

## 2. System Architecture

### 2.1 Components
1. **API Gateway (`app/api/`):** FastAPI service handling image and multi-page PDF uploads, real-time Server-Sent Events (SSE) progress streaming (`GET /events`), job status & cancellation/retry, startup interrupted-job recovery, post-upload sensitivity/mode/region reprocessing, per-page touch-up persistence, and processed PNG/PDF artifact downloads.
2. **Worker Service (`app/worker/`):** Background worker consuming per-page tasks from Redis (`BLPOP` or Celery) or inline thread pool, publishing live stage-by-stage updates via Redis Pub/Sub / in-process queues, executing the 5-stage CV/ML pipeline, caching Stage 2/3 intermediates for fast re-tuning, and saving outputs to persistent volume storage.
3. **CV/ML Pipeline (`app/pipeline/`):** Modular Python package encapsulating ONNX Runtime device/provider resolution (`runtime.py`) and each image-processing stage.
4. **Web Client (`frontend/`):** TypeScript + React (Vite) + HTML5 Canvas studio for uploading images or multi-page PDFs, streaming live SSE pipeline progress with Cancel/Retry controls, previewing before/after split sliders + mask overlays, tuning sensitivity/mode post-upload, toggling detected regions (`Erase` vs `Keep`), performing manual touch-ups (`White Eraser`, `Restore Original`, `Draw Pen`, `Add Text`), and exporting 300 DPI A4 PNGs or multi-page A4 PDFs.

### 2.2 Directory Structure
```text
worksheet-clearing-app/
├── AGENTS.md
├── SPEC.md
├── README.md
├── Containerfile                # CPU / generic multi-stage container build
├── Containerfile.rocm           # AMD ROCm 7.2+ / MIGraphX container build
├── docker-compose.yml           # Redis + API + scalable Workers stack
├── compose.rocm.yml             # AMD ROCm GPU overlay (/dev/kfd + /dev/dri)
├── pyproject.toml
├── .agents/
│   └── environment.json         # Repo-scoped cloud setup & auto-started terminals
├── scripts/
│   ├── download_models.py       # Downloads IS-Net & LaMa ONNX weights
│   ├── export_training_data.py  # Exports reviewed inputs/masks ZIP for IS-Net fine-tuning
│   ├── install_rocm_deps.py     # Installs Python deps in ROCm image preserving GPU ORT
│   └── verify_ort_parity.py     # Verifies GPU EP vs CPU numerical parity on IS-Net & LaMa
├── app/
│   ├── main.py                  # FastAPI entrypoint (lifespan recovery + cache TTL pruning, /health, frontend static mount)
│   ├── config.py                # Env/.env settings (model paths, DEVICE/SEGMENT_DEVICE/LAMA_DEVICE, deskew, prewarm, cache TTL, MIGraphX/MIOpen caches)
│   ├── db.py                    # WAL-mode SQLite metadata database (jobs + feedback_samples + legacy JSON auto-migration)
│   ├── events.py                # Dual-mode SSE broker (Redis Pub/Sub + in-process asyncio.Queue)
│   ├── schemas.py               # Pydantic v2 API, region, OutputMode/PdfQuality, and job state models
│   ├── storage.py               # Job metadata (SQLite WAL), intermediate cache TTL pruning, SSE publish hook & filesystem artifacts
│   ├── api/
│   │   └── routes.py            # /jobs, /events, /cancel, /retry, /reprocess, /propagate-keep, /touchup, /files, /result, /export/a4, /feedback/export, /storage/prune-cache
│   ├── worker/
│   │   └── tasks.py             # Async queue consumer, startup warmup & recovery, cancel/retry, fast Stage 4+5 reprocess_job
│   └── pipeline/
│       ├── color_context.py     # Shared CIELAB PageColorContext eliminating duplicate full-page BGR2LAB conversions
│       ├── layout_prior.py      # Optional ONNX DocLayout-YOLO figure/title semantic layout prior
│       ├── runtime.py           # ONNX Runtime provider selection (MIGraphX/ROCm/CUDA/DirectML/CPU) & safe fallback
│       ├── orchestrator.py      # Deterministic end-to-end 5-stage pipeline runner + GPU warmup()
│       ├── s1_dewarp.py         # EXIF orient, 300 DPI PDF rasterization, quad homography, fine scanner deskew & optional UVDoc unwarp
│       ├── s2_illumination.py   # Shadow & paper-tint normalization (colored + grayscale diagram protection, shadow noise clamping)
│       ├── s3_segment.py        # Overlapping tile handwriting segmentation (4-class IS-Net ONNX + dual-scale global prior + optional layout prior)
│       ├── s4_inpaint.py        # Rule/box/circled/operator protection, barrier-aware region grouping, uniform-bg fill & hybrid LaMa ONNX inpainting
│       ├── s5_postprocess.py    # Soft-knee whitening, grayscale_clean, bw_print, auto-oriented A4 scaling, native-res lossless/compact PDF export
│       └── feedback.py          # Persistent Keep/Erase visual signature learning (SQLite), cross-page matching & active-learning ZIP export
├── frontend/                    # React + TypeScript + Vite Web Studio
├── models/                      # Pretrained weights (segment_isnet.onnx, lama_fp32.onnx; optional layout_doc.onnx, uvdoc.onnx)
└── tests/                       # Pytest suite (58 unit & integration tests)
```

---

## 3. Functional Requirements & Pipeline Specifications

### Stage 1: Document Detection, PDF Rasterization, Perspective Warping & Fine Deskew (`s1_dewarp.py`)
- **Input:** Raw smartphone photo (`JPEG/PNG/WebP/HEIC`, up to 20 MB), flatbed scan, or **multi-page PDF** (up to 30 pages / 50 MB).
- **Behavior:**
  - Multi-page PDFs are rasterized page-by-page at native **300 DPI** (`pypdfium2`, `~2480×3508` px for A4) without destructive downscaling.
  - Auto-correct EXIF orientation prior to processing.
  - Detect page contours using grayscale conversion, Gaussian blur, Canny edge detection, and 4-point convex polygon approximation; apply 4-point homography at native resolution when desk borders are present.
  - Optional curved-page unwarping via `models/uvdoc.onnx` (`ENABLE_CURVED_UNWARP=true`) remaps the full native scan via `cv2.remap` for curved open workbooks.
  - **Automatic Fine Scanner Deskew (`ENABLE_DESKEW=true`):** Combines Sobel-Y horizontal Hough line consensus with a coarse-to-fine projection-profile sharpness sweep (`±0.25°–6°`) to straighten skewed flatbed scans and residual camera tilt at full native resolution with clean paper-color corner fill.

### Stage 2: Illumination & Shadow Normalization (`s2_illumination.py`)
- **Behavior:**
  - Estimate uneven paper lighting per BGR channel using morphological dilation (`7×7` kernel) followed by a large-kernel median blur (`cv2.medianBlur`, kernel `51`–`151`) plus edge-preserving bilateral smoothing on paper regions.
  - Protect both solid colored diagrams/banners (saturation elevation) and compact interior grayscale shaded diagrams (bounded low-luminance blocks not spanning page borders) by interpolating surrounding paper illumination across them.
  - Apply luminance-anchored normalization with bounded per-channel white-balance (`[0.78, 1.28]`) and a deep-shadow floor (`>= 48`) to remove yellow lighting and shadows without amplifying shadow chroma noise.

### Stage 3: Semantic Handwriting Segmentation (`s3_segment.py`, `layout_prior.py`)
- **Model:** Supports ONNX Runtime or PyTorch inference using a 4-class Dichotomous Image Segmentation (**IS-Net**, `guoguo27/handwriting-segmenter` fine-tuned from `Inoob/DIS-Handwriting-Remover`, Apache-2.0) or DeepLabv3+ model, plus a chromatic/graphite heuristic fallback.
  - 4-class IS-Net predicts `{0: background, 1: printed, 2: handwriting, 3: handwriting-over-print}` and returns both handwriting probability (`p[2] + p[3]`, fused with thin chromatic pen detection) and printed-text probability (`p[1]`) in a single pass.
  - **Dual-Scale Global Context Prior (`ENABLE_GLOBAL_CONTEXT_PRIOR=true`):** Runs one static-shape full-page overview pass on multi-tile scans to damp large-header/diagram false positives without touching high-confidence handwriting or triggering MIGraphX recompiles.
  - **Optional DocLayout-YOLO Semantic Prior (`models/layout_doc.onnx`):** Protects B&W/grayscale figures and colored printed titles semantically when weights are present.
  - Protects solid colored illustrations, narrow pastel equation banners, and collinear machine-spaced colored dotted dividers while preserving genuine crossing pen strokes (e.g. red checkmarks crossing colored shapes).
- **Tiled Inference:**
  - Never downscales the full page; slices into overlapping tiles (`512×512` or `1024×1024`, `overlap = 64` px; pinned to static `1024×1024` on `MIGraphXExecutionProvider` to avoid dynamic-shape recompilation) with 2D Hann-tapered blending weights along overlap borders to eliminate seam artifacts.
  - Shares a single `PageColorContext` (`l_ch`, `a_ch`, `b_ch`, `chroma`) across Stages 3, 4, and feedback extraction.
- **Sensitivity Parameter:** Exposes `threshold` (`0.1` to `0.9`, default `0.45`) tunable both at upload time and post-upload via `/reprocess`.

### Stage 4: Rule Protection, Mask Refinement, Region Extraction & Generative Inpainting (`s4_inpaint.py`)
- **Printed-Rule, Box, Circled-Number & Operator Protection:** Detects skew-tolerant (`±2°`) thin neutral-black horizontal/vertical printed rules, verifies 4-wall rectangular fill-in-the-blank answer boxes (`[ ]`) so box borders stay strictly separated from interior handwritten answers, and guards printed circled question numbers (`①–⑳`) and printed math operators (`+`, `-`, `=`, `×`, `÷`, `→`) between boxes before hysteresis and dilation while still allowing genuine colored pen crossings.
- **Hysteresis & Mask Dilation:** Applies dual-threshold hysteresis stroke completion (`0.60 × threshold` weak support connected to strong seeds), resolution-scaled speckle cleanup, crisp-black printed-glyph guarding, ink-aware halo growth (blocked from protected rules/boxes/glyphs), and `cv2.dilate` (`3×3` elliptical kernel, `iterations=1–3`) to enclose pencil/ink halos cleanly.
- **Box-Barrier-Aware Region Extraction & Learned Keep/Erase Profile (`feedback.py`):** Groups detected strokes into clickable bounding-box sections (`id, x, y, width, height, area, action, auto_kept`) while blocking grouping dilation across detected `box_borders` walls so interior box answers never fuse with outside marks. Selective manual KEEP/ERASE edits update `feedback_samples` inside `storage/clearsheet.db`, and `/api/v1/feedback/export` exports reviewed inputs/masks for fine-tuning.
- **Hybrid LaMa Inpainting:** Fills isolated strokes sitting purely on uniform blank white paper **or** flat uniform pastel banners via local ring-median background fill (eliminating ink bleed/smudges and redundant LaMa passes), and passes every stroke touching printed underlines, boxes, text, or color edges into native-resolution tiled **LaMa ONNX** (`models/lama_fp32.onnx`, or optional `simple-lama-inpainting` / line-preserving OpenCV fallback).

### Stage 5: Print Post-Processing & Native Auto-Oriented Export (`s5_postprocess.py`)
- **Output Modes:**
  - `color_clean` (Default): Smooth soft-knee neutral paper whitening (eliminating contour banding while snapping `L > 240` paper to pure `#FFFFFF`), subtle dark-ink sharpening, and full color diagram preservation.
  - `grayscale_clean`: Pure `#FFFFFF` white paper + crisp high-contrast dark text while preserving smooth grayscale shading for 3D geometry, charts, and diagrams (ideal for monochrome laser printers).
  - `bw_print`: Crisp binary `#000000` ink on `#FFFFFF` paper (`C=22`, `gray > 205 -> 255`).
- **Auto-Oriented A4 & Native-Resolution PDF Export:**
  - `fit_to_a4_canvas(..., auto_orient=True)` packs portrait pages onto `2480×3508` px and landscape pages onto `3508×2480` px (preventing 50% landscape shrinkage).
  - `export_pdf_bytes(..., margin_mm, auto_orient=True, quality="lossless"|"compact")` embeds full **native-resolution** pages directly into auto-oriented A4 vector coordinates via `img2pdf` (zero raster downscaling or bicubic blur), supporting both lossless PNG embedding and ~10× smaller `compact` print PDFs (4:4:4 Q=92 JPEG for color, lossless 8-bit grayscale PNG for grayscale/B&W).

---

## 4. API Contract

### `POST /api/v1/jobs`
- **Request:** `multipart/form-data`
  - `files[]` (or `files`): One or more image files (`jpg`, `png`, `webp`, `heic`) and/or multi-page `.pdf` files.
  - `mode`: `"color_clean" | "grayscale_clean" | "bw_print"` (default: `"color_clean"`).
  - `sensitivity`: `float` (`0.1–0.9`, default: `0.45`).
  - `auto_dewarp`: `bool` (default: `true`).
  - `use_learned_profile`: `bool` (default: `true`) — automatically auto-keep regions matching the persistent feedback profile.
  - `output_format`: `"png" | "pdf"` (default: `"png"`).
- **Response (`202 Accepted`):**
```json
{
  "job_id": "uuid-v4",
  "status": "queued",
  "page_count": 2
}
```

### `GET /api/v1/jobs/{job_id}`
- **Response (`200 OK`):**
```json
{
  "job_id": "uuid-v4",
  "status": "processing | completed | failed",
  "progress": 100,
  "stage": "completed",
  "use_learned_profile": true,
  "revision": 1,
  "results": [
    {
      "page": 1,
      "original_url": "/api/v1/jobs/{job_id}/files/page_1_orig.png",
      "mask_url": "/api/v1/jobs/{job_id}/files/page_1_mask.png",
      "cleaned_url": "/api/v1/jobs/{job_id}/files/page_1_clean.png",
      "image_width": 1429,
      "image_height": 1980,
      "regions": [
        { "id": 1, "x": 310, "y": 140, "width": 180, "height": 95, "area": 1840, "action": "erase", "auto_kept": false }
      ]
    }
  ],
  "pdf_url": "/api/v1/jobs/{job_id}/files/cleaned_worksheet.pdf"
}
```

### `GET /api/v1/jobs/{job_id}/events` (Server-Sent Events)
- **Response (`200 OK`, `text/event-stream`):** Immediately emits the current `JobStatusResponse` as `event: status\ndata: <json>\n\n`, then streams live stage/progress updates via Redis Pub/Sub (`worksheet:events:{job_id}` in `redis` mode) or in-process `asyncio.Queue` (`inline` mode), with `: keepalive` heartbeats every `15 s`, and closes automatically once `status` reaches `"completed"` or `"failed"`.

### `POST /api/v1/jobs/{job_id}/cancel` & `POST /api/v1/jobs/{job_id}/retry`
- `POST /api/v1/jobs/{job_id}/cancel`: Marks a `queued`/`processing` job as `status="failed"`, `stage="cancelled"`, clears Redis fan-in state, and publishes an SSE update so remaining queued page tasks skip immediately.
- `POST /api/v1/jobs/{job_id}/retry` (`202 Accepted`): Validates that the job's persisted input files exist on disk, resets state to `queued`, and re-enqueues processing.
- **Startup Recovery & Cache Maintenance:** On FastAPI startup (`lifespan`), `recover_interrupted_jobs()` marks stale interrupted jobs as retryable and `prune_intermediate_caches(cache_retention_days)` removes expired heavy Stage 2–4 intermediate PNGs while preserving final outputs.

### `POST /api/v1/jobs/{job_id}/reprocess`
- **Request (`application/json`):** Any combination of `sensitivity` (`0.1–0.9`), `mode` (`"color_clean" | "grayscale_clean" | "bw_print"`), `output_format` (`"png" | "pdf"`), `keep_regions` (`{ "1": [3, 5] }` mapping 1-indexed page numbers to region IDs to keep untouched), `learn_feedback` (`bool`, default `true`), and optional `page` (`1`-indexed integer to update **only that single page**, or omitted to update all pages in parallel).
- **Response (`202 Accepted`):** Updated `JobStatusResponse` (reuses cached Stage 2 & 3 intermediates, skips Stages 1–3, runs instant cached compositing when sensitivity did not change, and increments `revision` on completion).

### `POST /api/v1/jobs/{job_id}/pages/{page}/propagate-keep`
- **Request (`application/json`):** `{ "keep_ids": [1, 4], "include_global_profile": false }`.
- **Response (`200 OK`):** Applies `keep_ids` on `page`, records selective feedback into SQLite `feedback_samples`, matches visually/spatially similar regions across all remaining pages of the job via instant cached compositing, and returns `{ "job", "auto_kept_by_page", "total_auto_kept", "feedback" }`.

### `GET /api/v1/feedback`, `DELETE /api/v1/feedback`, `GET /api/v1/feedback/export` & `POST /api/v1/storage/prune-cache`
- `GET /api/v1/feedback`: Returns learned sample counts `{ "keep_count", "erase_count", "updated_at" }`.
- `DELETE /api/v1/feedback`: Clears `feedback_samples` in `storage/clearsheet.db` and resets all learned counts to `0`.
- `GET /api/v1/feedback/export?reviewed_only=false`: Streams a ZIP training dataset (`manifest.json`, `images/`, `masks/`, `cleaned/`) for fine-tuning IS-Net.
- `POST /api/v1/storage/prune-cache?retention_days=14`: Prunes expired Stage 2–4 intermediate cache PNGs from completed jobs.

### `POST /api/v1/jobs/{job_id}/pages/{page}/touchup`
- **Request:** `multipart/form-data` with `file` (PNG exported from HTML5 Canvas).
- **Response (`200 OK`):** Overwrites `page_{page}_clean.png`, refreshes the multi-page PDF lazily on download, bumps `revision`, and returns updated `JobStatusResponse`.

### `GET /api/v1/jobs` & `DELETE /api/v1/jobs/{job_id}`
- `GET /api/v1/jobs?limit=50&status=&q=`: Lists persisted jobs from SQLite (`storage/clearsheet.db`, with automatic one-time migration of legacy `storage/*/job.json` files) sorted newest-first (`job_id`, `title`, `created_at`, `status`, `page_count`, `mode`, `sensitivity`, `revision`, `thumbnail_url`), with optional `status` and title substring `q` filters.
- `DELETE /api/v1/jobs/{job_id}`: Deletes a saved job row from SQLite, removes its filesystem artifact directory (`storage/{job_id}/`), and cleans up Redis fan-in keys (`204 No Content`).

### `GET /api/v1/jobs/{job_id}/result` & `POST /api/v1/export/a4`
- `GET /api/v1/jobs/{job_id}/result?format=png|pdf&page=1&fit_a4=true&margin_mm=0&quality=lossless|compact`: Downloads a single auto-oriented 300 DPI A4 PNG page or a native-resolution auto-oriented multi-page A4 PDF (including saved manual touch-ups, zero raster resampling).
- `POST /api/v1/export/a4`: Packs a single uploaded canvas image onto an auto-oriented 300 DPI A4 PNG or native-resolution PDF (`margin_mm` defaults to `0.0`, `pdf_quality` defaults to `"lossless"`).

---

## 5. Verification & Acceptance Criteria
1. **Unit Tests (`pytest`):** All 5 pipeline stages, ONNX Runtime provider resolution, and feedback learning pass isolated unit tests on synthetic fixtures (angled page, shadow gradient, colored diagrams, printed text, 2 px horizontal underlines, red/blue/pencil strokes, 300 DPI multi-page PDF rasterization, printed-rule guard, hysteresis completion, region keep/erase filtering, contrastive auto-keep matching, and profile persistence).
2. **Line Continuity Check:** On a synthetic test image where a handwritten stroke crosses a 2 px black horizontal underline, PSNR exceeds `30 dB` and SSIM exceeds `0.92` on both real ONNX LaMa and the OpenCV fallback.
3. **API & Worker Integration Tests:** 2-page image batch upload, multi-page PDF upload, SSE `/events` live progress stream, startup interrupted-job recovery, `/cancel`, `/retry`, post-upload `/reprocess` (`sensitivity`, `mode`, `keep_regions`), `/pages/{page}/propagate-keep`, `/feedback` GET/DELETE, `/pages/{page}/touchup` persistence, PNG/PDF downloads, and live Redis queue worker execution all pass.
4. **Browser Verification:** Upload a worksheet in the Web UI, verify split-screen comparison slider & mask overlay, test manual canvas touch-up tools, and verify 300 DPI A4 PNG download.
