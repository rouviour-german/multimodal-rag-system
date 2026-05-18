"""Text embedder using sentence-transformers (BGE-M3 by default)."""

from __future__ import annotations

import logging
from typing import Any

from multimodal_rag.config import TextEmbedderConfig
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.schemas import Chunk

logger = logging.getLogger(__name__)


class TextEmbedder(BaseEmbedder):
    """Embed text content using a sentence-transformers model.

    Default: BAAI/bge-m3 (1024-d, multilingual, strong on retrieval benchmarks).
    Populates chunk.embedding_text for all chunks that have content_text.
    """

    def __init__(self, config: TextEmbedderConfig | None = None) -> None:
        self.config = config or TextEmbedderConfig()
        self._model: Any = None

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading text embedder: %s", self.config.model_name)
        self._model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device,
        )

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        texts = []
        indices = []
        for i, chunk in enumerate(chunks):
            if chunk.content_text:
                texts.append(chunk.content_text)
                indices.append(i)

        if not texts:
            return chunks

        self._load_model()
        embeddings = self._model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )

        for idx, emb in zip(indices, embeddings):
            chunks[idx].embedding_text = emb.tolist()

        return chunks

    def embed_query(self, text: str) -> list[float]:
        self._load_model()
        emb = self._model.encode(
            [text],
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )
        return emb[0].tolist()
