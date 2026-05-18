"""Embedder registry — routes chunks to the right embedder by modality."""

from __future__ import annotations

import logging

from multimodal_rag.config import Settings
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.embed.table_embedder import TableEmbedder
from multimodal_rag.embed.text_embedder import TextEmbedder
from multimodal_rag.embed.visual_embedder import VisualEmbedder
from multimodal_rag.schemas import Chunk, Modality

logger = logging.getLogger(__name__)


class EmbedderRegistry:
    """Routes chunks to modality-appropriate embedders and runs them.

    Text chunks → TextEmbedder (embedding_text)
    Visual chunks → VisualEmbedder (embedding_visual) + TextEmbedder if content_text exists
    Table chunks → TableEmbedder (embedding_text) + VisualEmbedder if content_bytes exists
    """

    def __init__(
        self,
        text_embedder: BaseEmbedder | None = None,
        visual_embedder: BaseEmbedder | None = None,
        table_embedder: BaseEmbedder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self.text_embedder = text_embedder or TextEmbedder(self._settings.text_embedder)
        self.visual_embedder = visual_embedder or VisualEmbedder(self._settings.visual_embedder)
        self.table_embedder = table_embedder or TableEmbedder(self._settings.table_embedder)

    def embed_all(self, chunks: list[Chunk]) -> list[Chunk]:
        """Embed all chunks with the appropriate embedders.

        Each chunk gets its text and/or visual embedding populated based on modality.
        """
        text_chunks = [c for c in chunks if c.modality == Modality.TEXT]
        visual_chunks = [
            c for c in chunks
            if c.modality in (Modality.IMAGE, Modality.CHART, Modality.DIAGRAM)
        ]
        table_chunks = [c for c in chunks if c.modality == Modality.TABLE]
        formula_chunks = [c for c in chunks if c.modality == Modality.FORMULA]

        # Text chunks get text embeddings
        if text_chunks:
            logger.info("Embedding %d text chunks", len(text_chunks))
            self.text_embedder.embed_chunks(text_chunks)

        # Visual chunks get visual embeddings, plus text embedding if they have descriptions
        if visual_chunks:
            logger.info("Embedding %d visual chunks", len(visual_chunks))
            self.visual_embedder.embed_chunks(visual_chunks)
            # Also embed any text descriptions for sparse retrieval
            text_visual = [c for c in visual_chunks if c.content_text]
            if text_visual:
                self.text_embedder.embed_chunks(text_visual)

        # Table chunks get specialized text embeddings, plus visual if they have images
        if table_chunks:
            logger.info("Embedding %d table chunks", len(table_chunks))
            self.table_embedder.embed_chunks(table_chunks)
            visual_tables = [c for c in table_chunks if c.content_bytes]
            if visual_tables:
                self.visual_embedder.embed_chunks(visual_tables)

        # Formula chunks: treat as text
        if formula_chunks:
            self.text_embedder.embed_chunks(formula_chunks)

        return chunks

    def embed_query_text(self, text: str) -> list[float]:
        """Embed a query for text-space retrieval."""
        return self.text_embedder.embed_query(text)

    def embed_query_visual(self, text: str) -> list[float]:
        """Embed a query for visual-space retrieval (cross-modal)."""
        return self.visual_embedder.embed_query(text)
