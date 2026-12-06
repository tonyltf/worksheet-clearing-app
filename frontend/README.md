# ClearSheet Web Studio (`frontend/`)

TypeScript + React (Vite) web interface for the AI Worksheet & Homework Clearing Service.

## Features

- **Multi-Format Upload (`src/components/UploadDropzone.tsx`):** Drag-and-drop or browse multiple images (`JPG`, `PNG`, `WebP`, `HEIC`) and multi-page `.pdf` files with thumbnails / PDF badges.
- **Deterministic Pipeline Tracker (`src/components/PipelineProgress.tsx`):** Live polling of all 5 backend stages (`Dewarp → Shadow Norm → Tile Segment → LaMa Inpaint → Post-Process`).
- **Compare Slider (`src/components/CompareSlider.tsx`):** Interactive split-screen Before/After comparison slider with optional detected handwriting mask overlay.
- **Post-Upload Re-tuning (`src/App.tsx`):** Adjust **Sensitivity** (`0.10–0.90`) or toggle **Color Clean / B&W Print** after processing via `POST /api/v1/jobs/{id}/reprocess` (reuses cached Stage 2 & 3 outputs).
- **Per-Section Region Selector (`src/components/RegionSelector.tsx`):** Click highlighted boxes, their `#ID ERASE/KEEP` headline badges, or rows in the synchronized scrollable side list (with `All / Erase / Keep` filters and hover highlight) to toggle regions between **ERASE** and **KEEP** even when boxes overlap, with `Erase All`, `Keep All`, and `Apply Selection`.
- **Manual Touch-Up & Draw Studio (`src/components/TouchupCanvas.tsx`):** Full-resolution HTML5 Canvas with 4 tools (`White Eraser`, `Restore Original`, `Draw Pen` with ink colors, and `Add Text`) plus Undo/Redo/Reset. Edits auto-save when switching pages (`P1`, `P2`, …) or exporting a multi-page A4 PDF.

## Commands

```bash
# Install dependencies
npm ci

# Run Vite dev server (proxies /api and /health to http://127.0.0.1:8000)
npm run dev

# Type-check and build production bundle into frontend/dist/ (served automatically by FastAPI)
npm run build
```
