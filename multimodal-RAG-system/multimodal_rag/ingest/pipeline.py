"""Ingestion pipeline: orchestrates parse → chunk → (embed is a separate stage).

Takes a file path, selects the right parser, runs chunkers, and returns
a (Document, list[Chunk]) pair ready for embedding.
"""

from __future__ import annotations

import logging
from pathlib import Path

from multimodal_rag.config import IngestConfig
from multimodal_rag.ingest.chunkers.image_chunker import ImageChunker
from multimodal_rag.ingest.chunkers.table_chunker import TableChunker
from multimodal_rag.ingest.chunkers.text_chunker import TextChunker
from multimodal_rag.ingest.parsers._base import BaseParser
from multimodal_rag.ingest.parsers.html_parser import HTMLParser
from multimodal_rag.ingest.parsers.image_parser import ImageParser
from multimodal_rag.ingest.parsers.office_parser import OfficeParser
from multimodal_rag.ingest.parsers.pdf_parser import PDFParser
from multimodal_rag.schemas import Chunk, Document

logger = logging.getLogger(__name__)


class IngestPipeline:
    """Orchestrate document ingestion: file → parser → chunkers → chunks."""

    def __init__(self, config: IngestConfig | None = None) -> None:
        self.config = config or IngestConfig()

        # Register parsers
        self.parsers: list[BaseParser] = [
            PDFParser(self.config),
            OfficeParser(),
            HTMLParser(),
            ImageParser(),
        ]

        # Chunkers run in sequence
        self.text_chunker = TextChunker(self.config)
        self.image_chunker = ImageChunker()
        self.table_chunker = TableChunker(self.config)

    def ingest(self, path: str | Path) -> tuple[Document, list[Chunk]]:
        """Ingest a single file. Returns (Document, list of retrieval-ready Chunks)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        parser = self._select_parser(path)
        if parser is None:
            raise ValueError(
                f"No parser for {path.suffix}. "
                f"Supported: {[ext for p in self.parsers for ext in p.supported_extensions()]}"
            )

        logger.info("Parsing %s with %s", path.name, type(parser).__name__)
        document, raw_chunks = parser.parse(path)

        logger.info("Parsed %d raw chunks from %s", len(raw_chunks), path.name)

        # Run chunkers
        chunks = self.text_chunker.chunk(raw_chunks)
        chunks = self.image_chunker.chunk(chunks)
        chunks = self.table_chunker.chunk(chunks)

        logger.info("Chunking complete: %d chunks from %s", len(chunks), path.name)

        return document, chunks

    def ingest_directory(self, directory: str | Path) -> list[tuple[Document, list[Chunk]]]:
        """Ingest all supported files in a directory."""
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        results: list[tuple[Document, list[Chunk]]] = []
        supported_exts = {ext for p in self.parsers for ext in p.supported_extensions()}

        for file_path in sorted(directory.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in supported_exts:
                try:
                    result = self.ingest(file_path)
                    results.append(result)
                except Exception:
                    logger.exception("Failed to ingest %s", file_path)

        return results

    def _select_parser(self, path: Path) -> BaseParser | None:
        for parser in self.parsers:
            if parser.can_parse(path):
                return parser
        return None
