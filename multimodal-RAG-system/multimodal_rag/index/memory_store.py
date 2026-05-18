"""In-memory vector store — for testing and small-scale use.

No external dependencies. Uses brute-force cosine similarity search.
Fast enough for < 50k chunks. Not for production at scale.
"""

from __future__ import annotations

import math
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.schemas import Chunk, Modality


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryStore(BaseVectorStore):
    """In-memory vector store with brute-force cosine similarity search."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    def initialize(self) -> None:
        pass  # No-op for in-memory

    def upsert(self, chunks: list[Chunk]) -> int:
        count = 0
        for chunk in chunks:
            if chunk.embedding_text or chunk.embedding_visual:
                self._chunks[chunk.id] = chunk
                count += 1
        return count

    def search_by_text(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        results: list[tuple[Chunk, float]] = []
        for chunk in self._chunks.values():
            if modality_filter and chunk.modality not in modality_filter:
                continue
            if not chunk.embedding_text:
                continue
            score = _cosine_similarity(embedding, chunk.embedding_text)
            results.append((chunk, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def search_by_visual(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        results: list[tuple[Chunk, float]] = []
        for chunk in self._chunks.values():
            if modality_filter and chunk.modality not in modality_filter:
                continue
            if not chunk.embedding_visual:
                continue
            score = _cosine_similarity(embedding, chunk.embedding_visual)
            results.append((chunk, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        return [self._chunks[id_] for id_ in ids if id_ in self._chunks]

    def delete_document(self, document_id: str) -> int:
        to_delete = [
            cid for cid, c in self._chunks.items() if c.document_id == document_id
        ]
        for cid in to_delete:
            del self._chunks[cid]
        return len(to_delete)

    def count(self) -> int:
        return len(self._chunks)
