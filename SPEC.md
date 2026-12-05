# Specification: AI Worksheet & Homework Clearing Service

## 1. Overview & Goal
Build a self-hosted web service and REST API that replicates commercial worksheet-clearing apps (e.g., GradeUp by PIXELCELL, CamScanner De-handwriting). Users upload photographed or scanned school worksheets containing handwritten answers (pencil, blue/black pen) and red teacher grading marks; the service automatically flattens perspective, removes shadows, segments handwriting from printed text/lines, inpaints broken lines/backgrounds, and outputs print-ready A4 images or PDFs.

---

## 2. System Architecture

### 2.1 Components
1. **API Gateway (`app/api/`):** FastAPI service handling file uploads, job status polling, and processed artifact downloads.
2. **Worker Service (`app/worker/`):** Background worker consuming jobs from Redis, executing the 5-stage CV/ML pipeline, and saving outputs to local volume/S3-compatible storage.
3. **CV/ML Pipeline (`app/pipeline/`):** Modular Python package encapsulating each image-processing stage.
4. **Web Client (`frontend/`):** Lightweight React + HTML5 Canvas UI for uploading pages, previewing before/after sliders, performing manual white-brush touch-ups, and exporting A4 PDFs.

### 2.2 Directory Structure
```text
worksheet-clearer/
├── AGENTS.md
├── SPEC.md
├── Containerfile
├── docker-compose.yml
├── pyproject.toml
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── config.py                # Env settings (model paths, device: cuda/cpu, tile size)
│   ├── api/
│   │   └── routes.py            # /jobs, /jobs/{id}, /jobs/{id}/result
│   ├── worker/
│   │   └── tasks.py             # Async queue consumer
│   └── pipeline/
│       ├── orchestrator.py      # End-to-end pipeline runner
│       ├── s1_dewarp.py         # Document boundary detection & homography
│       ├── s2_illumination.py   # Shadow & paper-tint normalization
│       ├── s3_segment.py        # Tile-based handwriting segmentation (IS-Net / U-Net)
│       ├── s4_inpaint.py        # Mask dilation & LaMa line/background reconstruction
│       └── s5_postprocess.py    # Background whitening, A4 scaling, PNG/PDF export
├── models/                      # Pretrained weights (.onnx / .pth)
└── tests/                       # Pytest suite + sample fixtures
```

---

## 3. Functional Requirements & Pipeline Specifications

### Stage 1: Document Detection & Perspective Warping (`s1_dewarp.py`)
- **Input:** Raw smartphone photo (JPEG/PNG/HEIC, up to 20 MB) or flatbed scan.
- **Behavior:**
  - Detect page contours using grayscale conversion, Gaussian blur, Canny edge detection, and 4-point polygon approximation.
  - If a valid quadrilateral covering >35% of the image area is found, apply a 4-point perspective transform (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`) to rectify the page.
  - If the input is already a cropped scan (no outer border detected), skip warping gracefully without cropping content.
  - Auto-correct EXIF orientation prior to processing.

### Stage 2: Illumination & Shadow Normalization (`s2_illumination.py`)
- **Behavior:**
  - Estimate uneven paper lighting using morphological dilation (7x7 kernel) followed by a large-kernel median blur (`cv2.medianBlur`, kernel 51 or scaled to image width).
  - Divide the original BGR image by the estimated background illumination map (`cv2.divide(..., scale=255)`) to neutralize shadows and yellow lighting while keeping printed text, colored illustrations, and ink intact.

### Stage 3: Semantic Handwriting Segmentation (`s3_segment.py`)
- **Model:** Support ONNX Runtime or PyTorch inference using a Dichotomous Image Segmentation (IS-Net) or DeepLabv3+ model trained on document de-handwriting datasets (e.g., SCUT-EnsExam / DeHW weights).
- **Tiled Inference:**
  - Pad the normalized image to multiples of `tile_size` (512 or 1024 px).
  - Slice into overlapping tiles (`overlap = 64` px) with Hann/linear blending weights along overlap borders to eliminate seam artifacts.
  - Output a single-channel probability mask (0–255) where foreground = handwritten pencil/pen strokes and grading marks, and background = paper + printed text/lines.
- **Sensitivity Parameter:** Expose `threshold` (0.1 to 0.9, default 0.45) so users can tune aggressive vs. conservative ink removal.

### Stage 4: Mask Refinement & Generative Inpainting (`s4_inpaint.py`)
- **Mask Dilation:** Threshold the Stage 3 probability map into a binary mask and apply `cv2.dilate` (3x3 elliptical kernel, `iterations=1` or `2`) to capture faint pencil/ink halos around strokes.
- **Inpainting:** Pass the Stage 2 normalized image and dilated mask into LaMa (`simple-lama-inpainting` / ONNX LaMa) to reconstruct:
  - Uniform white/off-white paper background.
  - Broken horizontal answer underlines, fill-in-the-blank boxes, and table grid lines underneath erased handwriting.

### Stage 5: Print Post-Processing & Export (`s5_postprocess.py`)
- **Output Modes:**
  - `color_clean` (Default): Preserves colored illustrations/headers while snapping near-white paper pixels (`L* > 240` in CIELAB) to pure `#FFFFFF` for ink-saving printing.
  - `bw_print`: Converts to high-contrast grayscale/adaptive binarized output (`#000000` ink on `#FFFFFF` background).
- **A4 Layout Formatting:** Option to fit output onto standard A4 canvas (`2480x3508` px at 300 DPI) with configurable top/bottom print margins (15mm default) and export as lossless PNG or multi-page PDF (`img2pdf`).

---

## 4. API Contract

### `POST /api/v1/jobs`
- **Request:** `multipart/form-data`
  - `files[]`: One or more image files (jpg, png, webp).
  - `mode`: `"color_clean" | "bw_print"` (default: `"color_clean"`).
  - `sensitivity`: `float` (0.1–0.9, default: `0.45`).
  - `auto_dewarp`: `bool` (default: `true`).
  - `output_format`: `"png" | "pdf"` (default: `"png"`).
- **Response (`202 Accepted`):**
```json
{
  "job_id": "uuid-v4",
  "status": "queued",
  "page_count": 1
}
```

### `GET /api/v1/jobs/{job_id}`
- **Response (`200 OK`):**
```json
{
  "job_id": "uuid-v4",
  "status": "processing | completed | failed",
  "progress": 80,
  "stage": "inpainting",
  "results": [
    {
      "page": 1,
      "original_url": "/api/v1/jobs/{job_id}/files/page_1_orig.png",
      "mask_url": "/api/v1/jobs/{job_id}/files/page_1_mask.png",
      "cleaned_url": "/api/v1/jobs/{job_id}/files/page_1_clean.png"
    }
  ]
}
```

---

## 5. Verification & Acceptance Criteria
Before marking any task complete, the Antigravity agent must verify:
1. **Unit Tests (`pytest`):** All 5 pipeline stages pass unit tests on synthetic test fixtures (including an angled image with simulated shadows, printed text, horizontal underscores, and overlapping red/blue strokes).
2. **Line Continuity Check:** On a synthetic test image where a handwritten stroke crosses a 2px black horizontal underline, the PSNR/SSIM of the underline region after Stage 4 exceeds 30 dB / 0.92.
3. **API Integration Test:** Uploading a 2-page batch via `POST /api/v1/jobs` transitions through `queued -> processing -> completed` and serves valid PNG/PDF artifacts.
4. **Browser Verification (if Web UI is built):** Using Antigravity's browser tool, upload a sample worksheet, verify the split-screen comparison slider renders, test the manual eraser brush on HTML5 Canvas, and verify A4 PNG download.
