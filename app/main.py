"""FastAPI application entrypoint."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.pipeline.runtime import describe_active_device, get_available_ort_providers
from app.worker.tasks import recover_interrupted_jobs


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    cfg.storage_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        recover_interrupted_jobs(cfg)
        if cfg.cache_retention_days > 0:
            from app.storage import JobStorage

            JobStorage(cfg).prune_intermediate_caches(cfg.cache_retention_days)
        yield

    application = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Self-hosted AI Worksheet & Homework Clearing Service",
        lifespan=_lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: cfg

    @application.get("/health", tags=["system"])
    def healthcheck() -> dict[str, object]:
        available_providers = get_available_ort_providers()
        active_device, resolved_providers = describe_active_device(
            device=cfg.device,
            available=available_providers,
        )
        segment_device, _ = describe_active_device(
            device=cfg.resolve_segment_device(),
            available=available_providers,
        )
        lama_device, _ = describe_active_device(
            device=cfg.resolve_lama_device(),
            available=available_providers,
        )
        return {
            "status": "ok",
            "device": active_device,
            "configured_device": cfg.device,
            "segment_device": segment_device,
            "lama_device": lama_device,
            "active_provider": resolved_providers[0] if resolved_providers else "CPUExecutionProvider",
            "available_providers": available_providers,
            "queue_mode": cfg.queue_mode,
            "lama_model_loaded": cfg.resolve_lama_model() is not None,
            "segment_model_loaded": cfg.resolve_segment_model() is not None,
        }

    application.include_router(api_router, prefix=cfg.api_prefix)

    # Serve production frontend bundle if built into frontend/dist
    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return application


app = create_app()
