"""Lightweight mock embedders for testing without downloading models.

These produce deterministic, content-dependent vectors so that retrieval
tests can verify ranking behavior without real ML inference.
"""

from __future__ import annotations

import hashlib
import math

from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.schemas import Chunk


class MockTextEmbedder(BaseEmbedder):
    """Deterministic text embedder — hashes content to produce a fixed-dim vector."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            if chunk.content_text:
                chunk.embedding_text = self._text_to_vector(chunk.content_text)
        return chunks

    def embed_query(self, text: str) -> list[float]:
        return self._text_to_vector(text)

    def _text_to_vector(self, text: str) -> list[float]:
        """Hash text to produce a deterministic, normalized vector."""
        h = hashlib.sha256(text.encode()).digest()
        # Expand hash to fill dimension
        raw = []
        for i in range(self._dim):
            byte_val = h[i % len(h)]
            # XOR with position to add variety
            raw.append(((byte_val ^ (i * 7)) % 256) / 255.0 - 0.5)

        # Normalize
        norm = math.sqrt(sum(x * x for x in raw))
        if norm > 0:
            raw = [x / norm for x in raw]
        return raw


class MockVisualEmbedder(BaseEmbedder):
    """Deterministic visual embedder — hashes image bytes to produce a vector."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        for chunk in chunks:
            if chunk.content_bytes:
                chunk.embedding_visual = self._bytes_to_vector(chunk.content_bytes)
        return chunks

    def embed_query(self, text: str) -> list[float]:
        return MockTextEmbedder(self._dim)._text_to_vector(text)

    def _bytes_to_vector(self, data: bytes) -> list[float]:
        h = hashlib.sha256(data).digest()
        raw = []
        for i in range(self._dim):
            byte_val = h[i % len(h)]
            raw.append(((byte_val ^ (i * 13)) % 256) / 255.0 - 0.5)

        norm = math.sqrt(sum(x * x for x in raw))
        if norm > 0:
            raw = [x / norm for x in raw]
        return raw
