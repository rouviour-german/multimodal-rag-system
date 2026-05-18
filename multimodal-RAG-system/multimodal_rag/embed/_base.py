"""Base embedder contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multimodal_rag.schemas import Chunk


class BaseEmbedder(ABC):
    """Embed chunks with dense vectors appropriate for their modality.

    Each embedder handles one modality or representation type:
    - TextEmbedder: embeds content_text → embedding_text
    - VisualEmbedder: embeds content_bytes → embedding_visual
    - TableEmbedder: hybrid text+structure → embedding_text
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of the output embeddings."""
        ...

    @abstractmethod
    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Embed a batch of chunks in-place, populating the relevant embedding field.

        Returns the same chunk objects with embeddings set.
        """
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a query string. Returns a single vector."""
        ...
