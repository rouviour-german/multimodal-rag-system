"""Semantic + heading-aware text chunker.

Splits long text blocks into smaller chunks while respecting:
- Sentence boundaries
- Heading/section structure
- Configurable size and overlap
"""

from __future__ import annotations

import re

from multimodal_rag.config import IngestConfig
from multimodal_rag.ingest.chunkers._base import BaseChunker
from multimodal_rag.schemas import Chunk, Modality


# Rough chars-per-token estimate (conservative for English)
_CHARS_PER_TOKEN = 4


class TextChunker(BaseChunker):
    """Split text chunks into retrieval-sized pieces, preserving hierarchy."""

    def __init__(self, config: IngestConfig | None = None) -> None:
        self.config = config or IngestConfig()
        self.target_chars = self.config.chunk_size * _CHARS_PER_TOKEN
        self.overlap_chars = self.config.chunk_overlap * _CHARS_PER_TOKEN

    def chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        result: list[Chunk] = []

        for chunk in chunks:
            if chunk.modality != Modality.TEXT:
                result.append(chunk)
                continue

            text = chunk.content_text
            if len(text) <= self.target_chars:
                result.append(chunk)
                continue

            # Split on sentence boundaries
            sub_texts = self._split_text(text)
            for i, sub_text in enumerate(sub_texts):
                new_chunk = chunk.model_copy(
                    update={
                        "content_text": sub_text,
                        "id": "",  # Will be recomputed
                        "metadata": {**chunk.metadata, "sub_chunk_index": i},
                    }
                )
                result.append(new_chunk)

        # Recompute IDs and reading order
        for i, c in enumerate(result):
            c.reading_order_index = i
            c.compute_id()

        # Re-link neighbors
        for i, c in enumerate(result):
            neighbors: list[str] = []
            if i > 0:
                neighbors.append(result[i - 1].id)
            if i < len(result) - 1:
                neighbors.append(result[i + 1].id)
            c.neighbors = neighbors

        return result

    def _split_text(self, text: str) -> list[str]:
        """Split text into chunks at sentence boundaries with overlap."""
        sentences = self._split_sentences(text)
        if not sentences:
            return [text]

        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            sentence_len = len(sentence)

            if current_len + sentence_len > self.target_chars and current:
                chunks.append(" ".join(current))

                # Keep overlap: walk back from end until we have enough overlap chars
                overlap: list[str] = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len + len(s) > self.overlap_chars:
                        break
                    overlap.insert(0, s)
                    overlap_len += len(s)

                current = overlap
                current_len = overlap_len

            current.append(sentence)
            current_len += sentence_len

        if current:
            chunks.append(" ".join(current))

        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences. Simple regex-based approach."""
        # Split on sentence-ending punctuation followed by space or newline
        parts = re.split(r'(?<=[.!?])\s+', text)
        return [p.strip() for p in parts if p.strip()]
