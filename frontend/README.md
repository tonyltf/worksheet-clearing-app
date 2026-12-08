# ClearSheet Web Studio (`frontend/`)

TypeScript + React (Vite) web interface for the AI Worksheet & Homework Clearing Service.

## Features

- **Multi-Format Upload (`src/components/UploadDropzone.tsx`):** Drag-and-drop or browse multiple images (`JPG`, `PNG`, `WebP`, `HEIC`) and multi-page `.pdf` files with thumbnails / PDF badges.
- **Deterministic Pipeline Tracker (`src/components/PipelineProgress.tsx`):** Live **Server-Sent Events (SSE)** progress streaming (`GET /api/v1/jobs/{id}/events`, with automatic fallback polling only on disconnect) across all 5 backend stages (`Dewarp → Shadow Norm → Tile Segment → LaMa Inpaint → Post-Process`), plus in-flight **Cancel** and failed/interrupted job **Retry** controls.
- **Compare Slider (`src/components/CompareSlider.tsx`):** Interactive split-screen Before/After comparison slider with optional detected handwriting mask overlay.
- **Post-Upload Re-tuning (`src/App.tsx`):** Adjust **Sensitivity** (`0.10–0.90`) or toggle **Color Clean / Grayscale / B&W Print** after processing via `POST /api/v1/jobs/{id}/reprocess` (reuses cached Stage 2 & 3 outputs).
- **Per-Section Region Selector & Cross-Page Propagation (`src/components/RegionSelector.tsx`):** Click tightly grouped boxes, their `#ID ERASE/KEEP` headline badges, or rows in the synchronized scrollable side list (with `All / Erase / Keep` filters, hover highlight, `AUTO` badges on learned auto-kept elements, and an optional **Show exact mask** pixel overlay) to toggle regions between **ERASE** and **KEEP**; applying selections composites instantly on the current page without re-running LaMa inpainting. On multi-page jobs, **Apply Pattern to All Pages** learns from the current page and auto-keeps matching printed elements across all remaining pages.
- **Persistent Learned Profile Controls (`src/App.tsx`):** Once selective KEEP/ERASE edits are recorded, the upload bar surfaces a **Learned Profile** (`Auto-keep (N)`) checkbox and **Reset** button (`GET/DELETE /api/v1/feedback`) to control automatic printed-element protection on future uploads.
- **Manual Touch-Up & Draw Studio (`src/components/TouchupCanvas.tsx`):** 100% browser-side HTML5 Canvas with 4 tools (`White Eraser`, `Restore Original`, `Draw Pen` with ink colors, and `Add Text`), live true-to-scale circular brush cursor & text-stamp ghost preview, `[` / `]` resize shortcuts, and Undo/Redo/Reset. Edits auto-save to the backend when switching pages (`P1`, `P2`, …) or exporting a multi-page A4 PDF.
- **Persistent Recent Worksheets & URL Restoration (`src/App.tsx`):** Automatically loads saved jobs from `GET /api/v1/jobs` with thumbnails, metadata, open, and delete actions, and syncs the active worksheet to `?job=<id>` so browser refreshes and server restarts keep your work accessible.
- **Configurable Auto-Oriented A4 Export (`src/App.tsx`):** Choose `0mm (Full A4)` (default, preserves exact scale for A4 flatbed scans) or `5mm / 10mm / 15mm` extra borders and switch between **Lossless** and **Compact Print** native-resolution auto-oriented (portrait/landscape) A4 PDF export.

## Commands

```bash
# Install dependencies
npm ci

# Run Vite dev server (proxies /api and /health to http://127.0.0.1:8000)
npm run dev

# Type-check and build production bundle into frontend/dist/ (served automatically by FastAPI)
npm run build
```
