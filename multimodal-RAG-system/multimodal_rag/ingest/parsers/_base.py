"""Base parser contract. Every document format gets a parser that emits Chunks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

from multimodal_rag.schemas import Chunk, Document


class BaseParser(ABC):
    """Parse a document file into a stream of raw Chunks.

    Parsers are responsible for:
    - Reading the file format
    - Detecting layout regions (text blocks, figures, tables)
    - Extracting content with bounding boxes and page numbers
    - Setting reading order

    Parsers are NOT responsible for:
    - Chunking (splitting text into smaller pieces)
    - Embedding
    - OCR (delegated to the OCR module when needed)
    """

    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """File extensions this parser handles (e.g., ['.pdf'])."""
        ...

    @abstractmethod
    def can_parse(self, path: Path) -> bool:
        """Return True if this parser can handle the given file."""
        ...

    @abstractmethod
    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        """Parse a document file into a Document and a list of raw Chunks.

        Returns:
            Tuple of (Document metadata, list of Chunks with content and layout info).
            Chunks at this stage have content_text/content_bytes, page_number, bbox,
            reading_order_index, and modality set. They do NOT have embeddings.
        """
        ...
