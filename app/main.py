"""FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    cfg.storage_dir.mkdir(parents=True, exist_ok=True)
    cfg.models_dir.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Self-hosted AI Worksheet & Homework Clearing Service",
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
        return {
            "status": "ok",
            "device": cfg.device,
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
