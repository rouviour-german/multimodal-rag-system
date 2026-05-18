"""Highlight API routes — render source regions with citations highlighted."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from multimodal_rag.api.state import get_state
from multimodal_rag.generate.highlight import render_highlighted_page
from multimodal_rag.schemas import BBox

logger = logging.getLogger(__name__)
router = APIRouter()


class HighlightRequest(BaseModel):
    document_path: str
    page_number: int
    bboxes: list[dict]  # List of {"x0": float, "y0": float, "x1": float, "y1": float}
    dpi: int = 150


@router.post("/highlight")
async def render_highlight(request: HighlightRequest) -> Response:
    """Render a page with highlighted bounding boxes as PNG."""
    try:
        bboxes = [
            BBox(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"])
            for b in request.bboxes
        ]

        png_bytes = render_highlighted_page(
            document_path=request.document_path,
            page_number=request.page_number,
            bboxes=bboxes,
            dpi=request.dpi,
        )

        return Response(content=png_bytes, media_type="image/png")

    except FileNotFoundError:
        raise HTTPException(404, f"Document not found: {request.document_path}")
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.exception("Highlight rendering failed")
        raise HTTPException(500, f"Rendering failed: {e}")


@router.get("/highlight/{chunk_id}")
async def highlight_chunk(chunk_id: str, dpi: int = 150) -> Response:
    """Render the source page for a specific chunk with its bbox highlighted."""
    state = get_state()

    chunks = state.store.get_by_ids([chunk_id])
    if not chunks:
        raise HTTPException(404, f"Chunk not found: {chunk_id}")

    chunk = chunks[0]
    if not chunk.bbox:
        raise HTTPException(400, f"Chunk {chunk_id} has no bounding box")

    try:
        png_bytes = render_highlighted_page(
            document_path=chunk.document_path,
            page_number=chunk.page_number,
            bboxes=[chunk.bbox],
            dpi=dpi,
        )
        return Response(content=png_bytes, media_type="image/png")

    except FileNotFoundError:
        raise HTTPException(404, f"Source document not found: {chunk.document_path}")
    except Exception as e:
        logger.exception("Highlight rendering failed")
        raise HTTPException(500, f"Rendering failed: {e}")
