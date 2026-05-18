"""FastAPI application — optional HTTP service for multimodal RAG.

Provides REST endpoints for document ingestion, querying, and
citation highlight rendering. Stateful: holds the index, embedders,
and retriever in memory for the lifetime of the process.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from multimodal_rag.api.state import AppState, get_state

STATIC_DIR = Path(__file__).parent / "static"

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared state on startup, clean up on shutdown."""
    state = get_state()
    state.initialize()
    logger.info("Multimodal RAG service ready")
    yield
    logger.info("Shutting down")


def create_app() -> FastAPI:
    """Factory for the FastAPI application."""
    app = FastAPI(
        title="Multimodal RAG",
        description="True multimodal RAG — text, images, tables, charts, all in one index.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Import and include route modules
    from multimodal_rag.api.routes import ingest, query, highlight

    app.include_router(ingest.router, prefix="/api/v1", tags=["ingest"])
    app.include_router(query.router, prefix="/api/v1", tags=["query"])
    app.include_router(highlight.router, prefix="/api/v1", tags=["highlight"])

    @app.get("/health")
    async def health():
        state = get_state()
        return {
            "status": "ok",
            "indexed_chunks": state.store.count() if state.store else 0,
        }

    # Serve static frontend files
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/")
        async def serve_frontend():
            return FileResponse(str(STATIC_DIR / "index.html"))

    return app


app = create_app()
