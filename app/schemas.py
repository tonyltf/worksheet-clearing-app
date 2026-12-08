"""Pydantic v2 API and job schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

OutputMode = Literal["color_clean", "grayscale_clean", "bw_print"]
OutputFormat = Literal["png", "pdf"]
PdfQuality = Literal["lossless", "compact"]
JobStatus = Literal["queued", "processing", "completed", "failed"]
RegionAction = Literal["erase", "keep"]
DeviceType = Literal["auto", "cpu", "cuda", "rocm", "migraphx", "dml"]


class DetectedRegion(BaseModel):
    """A grouped handwriting/marking section detected on a worksheet page."""

    id: int = Field(..., ge=1)
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)
    area: int = Field(..., ge=1)
    action: RegionAction = "erase"
    auto_kept: bool = False


class PageResult(BaseModel):
    """Artifacts and detected interactive regions for a single processed worksheet page."""

    page: int = Field(..., ge=1)
    original_url: str
    mask_url: str
    cleaned_url: str
    image_width: int = Field(default=0, ge=0)
    image_height: int = Field(default=0, ge=0)
    regions: list[DetectedRegion] = Field(default_factory=list)


class JobCreateResponse(BaseModel):
    """Response returned on HTTP 202 when a job is queued."""

    job_id: str
    status: JobStatus
    page_count: int = Field(..., ge=1)


class JobReprocessRequest(BaseModel):
    """Request body for re-tuning sensitivity, mode, or per-region keep/erase selections.

    When ``page`` is provided (1-indexed), only that page is reprocessed; otherwise all pages
    in the job are reprocessed.
    """

    sensitivity: float | None = Field(default=None, ge=0.1, le=0.9)
    mode: OutputMode | None = None
    output_format: OutputFormat | None = None
    keep_regions: dict[int, list[int]] | None = None
    page: int | None = Field(default=None, ge=1)
    learn_feedback: bool = True


class FeedbackStatsResponse(BaseModel):
    """Summary statistics for the persistent Keep/Erase learned feedback profile."""

    keep_count: int = Field(default=0, ge=0)
    erase_count: int = Field(default=0, ge=0)
    updated_at: str = ""


class PropagateKeepRequest(BaseModel):
    """Request body for applying a page's Keep/Erase pattern across all other pages of a job."""

    keep_ids: list[int] | None = None
    include_global_profile: bool = False


class JobSummary(BaseModel):
    """Compact summary for the Recent Worksheets history list."""

    job_id: str
    title: str = ""
    created_at: str = ""
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    page_count: int = Field(default=0, ge=0)
    mode: OutputMode = "color_clean"
    sensitivity: float = Field(default=0.45, ge=0.1, le=0.9)
    revision: int = Field(default=1, ge=1)
    thumbnail_url: str | None = None


class JobStatusResponse(BaseModel):
    """Detailed status and generated artifact URLs for a processing job."""

    job_id: str
    title: str = ""
    created_at: str = ""
    status: JobStatus
    progress: int = Field(default=0, ge=0, le=100)
    stage: str = "queued"
    mode: OutputMode = "color_clean"
    sensitivity: float = Field(default=0.45, ge=0.1, le=0.9)
    auto_dewarp: bool = True
    use_learned_profile: bool = True
    output_format: OutputFormat = "png"
    fit_a4: bool = False
    page_count: int = Field(default=0, ge=0)
    revision: int = Field(default=1, ge=1)
    results: list[PageResult] = Field(default_factory=list)
    pdf_url: str | None = None
    error: str | None = None


class PropagateKeepResponse(BaseModel):
    """Response returned after propagating a page's Keep/Erase pattern to remaining pages."""

    job: JobStatusResponse
    auto_kept_by_page: dict[int, list[int]] = Field(default_factory=dict)
    total_auto_kept: int = Field(default=0, ge=0)
    feedback: FeedbackStatsResponse


class JobRecord(BaseModel):
    """Internal persisted representation of a job and its input files."""

    job_id: str
    title: str = ""
    created_at: str = ""
    status: JobStatus = "queued"
    progress: int = 0
    stage: str = "queued"
    mode: OutputMode = "color_clean"
    sensitivity: float = 0.45
    auto_dewarp: bool = True
    use_learned_profile: bool = True
    output_format: OutputFormat = "png"
    fit_a4: bool = False
    margin_mm: float = 0.0
    revision: int = 1
    keep_regions: dict[int, list[int]] = Field(default_factory=dict)
    input_files: list[str] = Field(default_factory=list)
    results: list[PageResult] = Field(default_factory=list)
    pdf_filename: str | None = None
    error: str | None = None

    def to_summary(self, api_prefix: str = "/api/v1") -> JobSummary:
        suffix = f"?v={self.revision}" if self.revision > 1 else ""
        thumb = None
        if self.results:
            thumb = f"{self.results[0].cleaned_url.split('?')[0]}{suffix}"
        return JobSummary(
            job_id=self.job_id,
            title=self.title or f"Worksheet {self.job_id[:8]}",
            created_at=self.created_at,
            status=self.status,
            progress=self.progress,
            page_count=len(self.input_files),
            mode=self.mode,
            sensitivity=self.sensitivity,
            revision=self.revision,
            thumbnail_url=thumb,
        )

    def to_status_response(self, api_prefix: str = "/api/v1") -> JobStatusResponse:
        suffix = f"?v={self.revision}" if self.revision > 1 else ""
        results_versioned = [
            PageResult(
                page=res.page,
                original_url=f"{res.original_url.split('?')[0]}{suffix}",
                mask_url=f"{res.mask_url.split('?')[0]}{suffix}",
                cleaned_url=f"{res.cleaned_url.split('?')[0]}{suffix}",
                image_width=res.image_width,
                image_height=res.image_height,
                regions=res.regions,
            )
            for res in self.results
        ]
        pdf_url = (
            f"{api_prefix}/jobs/{self.job_id}/files/{self.pdf_filename}{suffix}"
            if self.pdf_filename
            else None
        )
        return JobStatusResponse(
            job_id=self.job_id,
            title=self.title or f"Worksheet {self.job_id[:8]}",
            created_at=self.created_at,
            status=self.status,
            progress=self.progress,
            stage=self.stage,
            mode=self.mode,
            sensitivity=self.sensitivity,
            auto_dewarp=self.auto_dewarp,
            use_learned_profile=self.use_learned_profile,
            output_format=self.output_format,
            fit_a4=self.fit_a4,
            page_count=len(self.input_files),
            revision=self.revision,
            results=results_versioned,
            pdf_url=pdf_url,
            error=self.error,
        )
