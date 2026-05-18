"""Ingest API routes — upload and index documents."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from multimodal_rag.api.state import get_state
from multimodal_rag.schemas import Modality

logger = logging.getLogger(__name__)
router = APIRouter()


class IngestResponse(BaseModel):
    document_id: str
    document_title: str
    num_chunks: int
    modality_counts: dict[str, int]


class IngestPathRequest(BaseModel):
    path: str


@router.post("/ingest/upload", response_model=IngestResponse)
async def ingest_upload(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and ingest a document file."""
    state = get_state()

    if not file.filename:
        raise HTTPException(400, "No filename provided")

    # Write to temp file
    suffix = Path(file.filename).suffix
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        doc, chunks = state.pipeline.ingest(tmp_path)

        # Embed chunks using initialized embedders
        if state.text_embedder:
            state.text_embedder.embed_chunks(chunks)
        if state.visual_embedder:
            state.visual_embedder.embed_chunks(chunks)

        # Index
        state.add_chunks(chunks)

        # Count modalities
        counts: dict[str, int] = {}
        for c in chunks:
            key = c.modality.value
            counts[key] = counts.get(key, 0) + 1

        return IngestResponse(
            document_id=doc.id,
            document_title=doc.title,
            num_chunks=len(chunks),
            modality_counts=counts,
        )
    except Exception as e:
        logger.exception("Ingest failed")
        raise HTTPException(500, f"Ingest failed: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/ingest/path", response_model=IngestResponse)
async def ingest_path(request: IngestPathRequest) -> IngestResponse:
    """Ingest a document from a local file path."""
    state = get_state()

    path = Path(request.path)
    if not path.exists():
        raise HTTPException(404, f"File not found: {request.path}")

    try:
        doc, chunks = state.pipeline.ingest(str(path))

        if state.text_embedder:
            state.text_embedder.embed_chunks(chunks)
        if state.visual_embedder:
            state.visual_embedder.embed_chunks(chunks)

        state.add_chunks(chunks)

        counts: dict[str, int] = {}
        for c in chunks:
            key = c.modality.value
            counts[key] = counts.get(key, 0) + 1

        return IngestResponse(
            document_id=doc.id,
            document_title=doc.title,
            num_chunks=len(chunks),
            modality_counts=counts,
        )
    except Exception as e:
        logger.exception("Ingest failed")
        raise HTTPException(500, f"Ingest failed: {e}")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict:
    """Delete all chunks for a document."""
    state = get_state()
    count = state.store.delete_document(document_id)
    return {"deleted": count, "document_id": document_id}


@router.get("/stats")
async def stats() -> dict:
    """Get index statistics."""
    state = get_state()
    return {
        "total_chunks": state.store.count() if state.store else 0,
        "bm25_chunks": len(state.bm25._chunks) if state.bm25 else 0,
    }
