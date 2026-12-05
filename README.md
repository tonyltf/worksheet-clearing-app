# AI Worksheet & Homework Clearing Service

Self-hosted web service and REST API for cleaning photographed or scanned worksheets by automatically flattening perspective, removing uneven shadows, segmenting handwritten notes/grading marks, reconstructing broken underlines/grid lines via LaMa inpainting, and exporting print-ready A4 PNGs or multi-page PDFs.

## Quick Start

```bash
# 1. Create virtualenv & install dependencies
uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"

# 2. (Optional) Download pretrained ONNX weights (LaMa inpainting)
.venv/bin/python scripts/download_models.py

# 3. Run unit & integration tests
.venv/bin/pytest

# 4. Run API server (uses inline background worker by default, or Redis when QUEUE_MODE=redis)
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Architecture

See [SPEC.md](./SPEC.md) and [AGENTS.md](./AGENTS.md) for full architecture, pipeline stage specifications, and invariants.
