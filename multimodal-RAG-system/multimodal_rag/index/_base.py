"""Base vector store contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multimodal_rag.schemas import Chunk, Modality


class BaseVectorStore(ABC):
    """Unified vector store — text, image, table chunks all live here.

    Uses named vectors (embedding_text, embedding_visual) rather than a single
    shared vector space, to avoid dimensionality mismatch between modalities.
    Queries hit both vector fields and results are fused.
    """

    @abstractmethod
    def initialize(self) -> None:
        """Create collection/table if it doesn't exist."""
        ...

    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert or update chunks. Returns count of upserted chunks."""
        ...

    @abstractmethod
    def search_by_text(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Search using text embedding. Returns (chunk, score) pairs."""
        ...

    @abstractmethod
    def search_by_visual(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Search using visual embedding. Returns (chunk, score) pairs."""
        ...

    @abstractmethod
    def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        """Fetch chunks by their IDs."""
        ...

    @abstractmethod
    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a document. Returns count deleted."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Total number of chunks in the store."""
        ...
