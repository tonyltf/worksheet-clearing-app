"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.schemas import DeviceType, PdfQuality


class Settings(BaseSettings):
    """Runtime settings for API, worker, and CV/ML pipeline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Worksheet & Homework Clearing Service"
    api_prefix: str = "/api/v1"

    # Runtime directories & metadata DB
    models_dir: Path = Field(default=Path("models"))
    storage_dir: Path = Field(default=Path("storage"))
    database_path: Path | None = None

    def resolve_database_path(self) -> Path:
        """Return SQLite metadata database path (defaults to ``<storage_dir>/clearsheet.db``)."""
        if self.database_path is not None:
            return self.database_path
        return self.storage_dir / "clearsheet.db"

    # Optional explicit weight overrides
    segment_model_path: Path | None = None
    lama_model_path: Path | None = None
    layout_model_path: Path | None = None
    uvdoc_model_path: Path | None = None

    # Inference & scaling settings
    device: DeviceType = "auto"
    segment_device: DeviceType | None = None
    lama_device: DeviceType | None = None
    tile_size: int = Field(default=512, ge=256, le=2048)
    tile_overlap: int = Field(default=64, ge=16, le=256)
    default_sensitivity: float = Field(default=0.45, ge=0.1, le=0.9)
    dilation_iterations: int = Field(default=2, ge=1, le=4)
    inpaint_backend: Literal["auto", "onnx", "simple_lama", "opencv"] = "auto"
    page_concurrency: int = Field(default=2, ge=1, le=16)
    ort_intra_op_num_threads: int = Field(default=0, ge=0, le=64)
    enable_deskew: bool = True
    enable_curved_unwarp: bool = False
    enable_global_context_prior: bool = True
    prewarm_models: bool = False
    cache_retention_days: int = Field(default=14, ge=0, le=3650)

    @field_validator("segment_device", "lama_device", mode="before")
    @classmethod
    def _empty_device_override_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def resolve_segment_device(self) -> DeviceType:
        """Return effective inference device for Stage 3 IS-Net segmentation."""
        return self.segment_device if self.segment_device is not None else self.device

    def resolve_lama_device(self) -> DeviceType:
        """Return effective inference device for Stage 4 LaMa ONNX."""
        return self.lama_device if self.lama_device is not None else self.device

    def resolve_ort_threads(self) -> int:
        """Compute balanced ONNX Runtime intra-op CPU threads per session (0 = ORT default)."""
        if self.ort_intra_op_num_threads > 0:
            return self.ort_intra_op_num_threads
        if self.queue_mode == "inline" and self.page_concurrency > 1:
            import os

            cpu_count = os.cpu_count() or 2
            return max(1, cpu_count // self.page_concurrency)
        return 0

    # Upload & export limits
    max_upload_bytes: int = 20 * 1024 * 1024  # 20 MB per image file
    max_pdf_upload_bytes: int = 50 * 1024 * 1024  # 50 MB per multi-page PDF
    max_pdf_pages: int = Field(default=30, ge=1, le=100)
    pdf_render_dpi: float = Field(default=300.0, ge=150.0, le=600.0)
    default_margin_mm: float = 0.0
    default_pdf_quality: PdfQuality = "lossless"

    # Queue & state backend
    redis_url: str = "redis://localhost:6379/0"
    redis_queue_key: str = "worksheet:jobs:queue"
    queue_mode: Literal["inline", "redis"] = "inline"

    def resolve_segment_model(self) -> Path | None:
        """Return explicit or auto-discovered segmentation model weights if present."""
        if self.segment_model_path and self.segment_model_path.exists():
            return self.segment_model_path
        for name in ("segment_isnet.onnx", "segment.onnx", "isnet.onnx", "isnet.pth", "deeplabv3.onnx"):
            candidate = self.models_dir / name
            if candidate.exists():
                return candidate
        return None

    def resolve_lama_model(self) -> Path | None:
        """Return explicit or auto-discovered LaMa ONNX weights if present."""
        if self.lama_model_path and self.lama_model_path.exists():
            return self.lama_model_path
        for name in ("lama_fp32.onnx", "lama.onnx"):
            candidate = self.models_dir / name
            if candidate.exists():
                return candidate
        return None

    def resolve_layout_model(self) -> Path | None:
        """Return optional DocLayout-YOLO ONNX weights if present."""
        if self.layout_model_path and self.layout_model_path.exists():
            return self.layout_model_path
        for name in ("layout_doc.onnx", "doclayout_yolo.onnx"):
            candidate = self.models_dir / name
            if candidate.exists():
                return candidate
        return None

    def resolve_uvdoc_model(self) -> Path | None:
        """Return optional UVDoc curved-page unwarping ONNX weights if present."""
        if self.uvdoc_model_path and self.uvdoc_model_path.exists():
            return self.uvdoc_model_path
        for name in ("uvdoc.onnx", "UVDoc.onnx"):
            candidate = self.models_dir / name
            if candidate.exists():
                return candidate
        return None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
