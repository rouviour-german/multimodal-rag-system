"""Base chunker contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multimodal_rag.schemas import Chunk


class BaseChunker(ABC):
    """Split or refine raw Chunks from parsers into retrieval-ready Chunks.

    Chunkers may:
    - Split long text blocks into smaller semantic chunks
    - Merge small adjacent blocks into coherent units
    - Set neighbor links between chunks
    - Preserve heading paths and section hierarchy
    """

    @abstractmethod
    def chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        """Take raw chunks from a parser and return refined, retrieval-ready chunks.

        Args:
            chunks: Raw chunks with content and layout, from a parser.

        Returns:
            Refined chunks. IDs are computed after chunking.
        """
        ...
