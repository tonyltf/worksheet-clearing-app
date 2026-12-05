"""Pydantic v2 API and job schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OutputMode = Literal["color_clean", "bw_print"]
OutputFormat = Literal["png", "pdf"]
JobStatus = Literal["queued", "processing", "completed", "failed"]


class PageResult(BaseModel):
    """Artifacts generated for a single processed worksheet page."""

    page: int = Field(..., ge=1)
    original_url: str
    mask_url: str
    cleaned_url: str


class JobCreateResponse(BaseModel):
    """Response returned on HTTP 202 when a job is queued."""

    job_id: str
    status: JobStatus
    page_count: int = Field(..., ge=1)


class JobStatusResponse(BaseModel):
    """Detailed status and generated artifact URLs for a processing job."""

    job_id: str
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "queued"
    mode: OutputMode = "color_clean"
    sensitivity: float = Field(default=0.45, ge=0.1, le=0.9)
    auto_dewarp: bool = True
    output_format: OutputFormat = "png"
    fit_a4: bool = False
    page_count: int = Field(default=0, ge=0)
    results: list[PageResult] = Field(default_factory=list)
    pdf_url: str | None = None
    error: str | None = None


class JobRecord(BaseModel):
    """Internal persisted representation of a job and its input files."""

    job_id: str
    status: JobStatus = "queued"
    progress: int = 0
    stage: str = "queued"
    mode: OutputMode = "color_clean"
    sensitivity: float = 0.45
    auto_dewarp: bool = True
    output_format: OutputFormat = "png"
    fit_a4: bool = False
    margin_mm: float = 15.0
    input_files: list[str] = Field(default_factory=list)
    results: list[PageResult] = Field(default_factory=list)
    pdf_filename: str | None = None
    error: str | None = None

    def to_status_response(self, api_prefix: str = "/api/v1") -> JobStatusResponse:
        pdf_url = (
            f"{api_prefix}/jobs/{self.job_id}/files/{self.pdf_filename}" if self.pdf_filename else None
        )
        return JobStatusResponse(
            job_id=self.job_id,
            status=self.status,
            progress=self.progress,
            stage=self.stage,
            mode=self.mode,
            sensitivity=self.sensitivity,
            auto_dewarp=self.auto_dewarp,
            output_format=self.output_format,
            fit_a4=self.fit_a4,
            page_count=len(self.input_files),
            results=self.results,
            pdf_url=pdf_url,
            error=self.error,
        )
