"""Cross-encoder reranker.

Takes top-K candidates from first-stage retrieval and reranks them using
a cross-encoder that sees the full query + passage content. This is the
precision layer — first-stage retrieval over-retrieves for recall, and
the reranker fixes the ranking.

For visual chunks, we use the text description for reranking (pragmatic
trade-off: cross-encoders can't see images, but the VLM in generation will).
Full visual reranking requires a VLM call per candidate, which is too slow
for the retrieval path — so we rerank on available text signal and let the
generation path handle visual understanding.
"""

from __future__ import annotations

import logging
from typing import Any

from multimodal_rag.config import RerankerConfig
from multimodal_rag.retrieve._base import BaseReranker
from multimodal_rag.schemas import Chunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker(BaseReranker):
    """Rerank using a cross-encoder model (BGE reranker by default).

    For visual chunks without content_text, falls back to parent_section
    + document_title as a proxy text. This isn't ideal but is better than
    dropping visual results entirely.
    """

    def __init__(self, config: RerankerConfig | None = None) -> None:
        self.config = config or RerankerConfig()
        self._model: Any = None

    def _load_model(self) -> None:
        if self._model is not None:
            return

        from sentence_transformers import CrossEncoder

        logger.info("Loading reranker: %s", self.config.model_name)
        self._model = CrossEncoder(
            self.config.model_name,
            device=self.config.device,
        )

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        if not chunks:
            return []

        top_k = top_k or self.config.top_k

        self._load_model()

        # Build query-passage pairs
        pairs: list[tuple[str, str]] = []
        for chunk in chunks:
            passage = self._chunk_to_passage(chunk)
            pairs.append((query, passage))

        # Score all pairs
        scores = self._model.predict(
            pairs,
            batch_size=self.config.batch_size,
            show_progress_bar=False,
        )

        # Pair with chunks and sort
        scored = list(zip(chunks, [float(s) for s in scores]))
        scored.sort(key=lambda x: x[1], reverse=True)

        return scored[:top_k]

    def _chunk_to_passage(self, chunk: Chunk) -> str:
        """Extract the best text representation for cross-encoder scoring."""
        parts: list[str] = []

        # Add section context
        if chunk.parent_heading_path:
            parts.append(" > ".join(chunk.parent_heading_path))
        elif chunk.parent_section:
            parts.append(chunk.parent_section)

        # Main content
        if chunk.content_text:
            parts.append(chunk.content_text)
        else:
            # Visual chunk without description — use what we have
            parts.append(f"[{chunk.modality.value} on page {chunk.page_number}]")

        return " | ".join(parts)


class NoOpReranker(BaseReranker):
    """Pass-through reranker that preserves first-stage ordering.

    Used when no reranker model is available or for testing.
    Converts (Chunk, float) input format to match reranker output.
    """

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        top_k = top_k or len(chunks)
        # Assign decreasing scores based on position
        results = [
            (chunk, 1.0 - (i / max(len(chunks), 1)))
            for i, chunk in enumerate(chunks)
        ]
        return results[:top_k]
