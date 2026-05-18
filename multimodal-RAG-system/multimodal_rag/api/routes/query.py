"""Query API routes — search and answer questions."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from multimodal_rag.api.state import get_state
from multimodal_rag.config import GenerationConfig
from multimodal_rag.generate.vlm_answerer import MockVLMAnswerer, VLMAnswerer
from multimodal_rag.schemas import Modality, Query

logger = logging.getLogger(__name__)
router = APIRouter()


class QueryRequest(BaseModel):
    text: str
    top_k: int = Field(default=10, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=50)
    modality_filter: list[str] | None = None
    use_vlm: bool = Field(default=False, description="Use real VLM for generation (requires API key)")


class ChunkResult(BaseModel):
    chunk_id: str
    modality: str
    content_text: str
    page_number: int
    score: float
    document_id: str
    document_path: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]
    chunks: list[ChunkResult]
    is_grounded: bool
    confidence: float
    latency_ms: float


@router.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest) -> QueryResponse:
    """Query the indexed documents and get a grounded answer."""
    state = get_state()
    start = time.perf_counter()

    if not state.store or state.store.count() == 0:
        raise HTTPException(400, "No documents indexed. Ingest documents first.")

    # Build query
    modality_filter = None
    if request.modality_filter:
        modality_filter = [Modality(m) for m in request.modality_filter]

    query = Query(
        text=request.text,
        top_k=request.top_k,
        modality_filter=modality_filter,
    )

    # Retrieve
    results = state.retriever.retrieve(query)
    if not results:
        elapsed = (time.perf_counter() - start) * 1000
        return QueryResponse(
            answer="No relevant documents found for your query.",
            citations=[],
            chunks=[],
            is_grounded=False,
            confidence=0.0,
            latency_ms=elapsed,
        )

    # Rerank
    reranked = state.reranker.rerank(
        query.text,
        [c for c, _ in results],
        top_k=request.rerank_top_k,
    )

    # Expand context
    expanded = state.expander.expand([c for c, _ in reranked])

    # Generate answer
    if request.use_vlm and state.settings.anthropic_api_key:
        gen_config = state.settings.generation
        answerer = VLMAnswerer(config=gen_config, settings=state.settings)
    else:
        answerer = MockVLMAnswerer()

    answer = answerer.answer(query, expanded)

    elapsed = (time.perf_counter() - start) * 1000

    # Build response
    chunk_results = []
    for chunk, score in reranked:
        chunk_results.append(ChunkResult(
            chunk_id=chunk.id,
            modality=chunk.modality.value,
            content_text=chunk.content_text[:500] if chunk.content_text else "",
            page_number=chunk.page_number,
            score=score,
            document_id=chunk.document_id,
            document_path=chunk.document_path,
        ))

    citation_dicts = []
    for c in answer.citations:
        cd = {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "page_number": c.page_number,
            "modality": c.modality.value,
            "excerpt": c.excerpt,
        }
        if c.bbox:
            cd["bbox"] = {"x0": c.bbox.x0, "y0": c.bbox.y0, "x1": c.bbox.x1, "y1": c.bbox.y1}
        citation_dicts.append(cd)

    return QueryResponse(
        answer=answer.text,
        citations=citation_dicts,
        chunks=chunk_results,
        is_grounded=answer.is_grounded,
        confidence=answer.confidence,
        latency_ms=elapsed,
    )


class SearchRequest(BaseModel):
    text: str
    top_k: int = Field(default=10, ge=1, le=100)
    modality_filter: list[str] | None = None


@router.post("/search", response_model=list[ChunkResult])
async def search_documents(request: SearchRequest) -> list[ChunkResult]:
    """Search without generation — returns ranked chunks only."""
    state = get_state()

    if not state.store or state.store.count() == 0:
        raise HTTPException(400, "No documents indexed.")

    modality_filter = None
    if request.modality_filter:
        modality_filter = [Modality(m) for m in request.modality_filter]

    query = Query(text=request.text, top_k=request.top_k, modality_filter=modality_filter)
    results = state.retriever.retrieve(query)

    return [
        ChunkResult(
            chunk_id=chunk.id,
            modality=chunk.modality.value,
            content_text=chunk.content_text[:500] if chunk.content_text else "",
            page_number=chunk.page_number,
            score=score,
            document_id=chunk.document_id,
            document_path=chunk.document_path,
        )
        for chunk, score in results
    ]
