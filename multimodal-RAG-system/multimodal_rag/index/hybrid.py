"""Hybrid dense + sparse (BM25) index.

Wraps a BaseVectorStore and adds BM25 sparse retrieval over content_text.
Results from dense and sparse are fused using reciprocal rank fusion.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

from rank_bm25 import BM25Plus

from multimodal_rag.schemas import Chunk, Modality

logger = logging.getLogger(__name__)


class BM25Index:
    """Sparse retrieval via BM25 over chunk content_text.

    Maintained in-memory alongside the dense vector store.
    Rebuilt on upsert (fast — BM25 init is O(n) and n is typically <100k).
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25: BM25Plus | None = None
        self._chunk_map: dict[str, Chunk] = {}

    def build(self, chunks: list[Chunk]) -> None:
        """Build or rebuild the BM25 index from a list of chunks."""
        self._chunks = [c for c in chunks if c.content_text]
        self._chunk_map = {c.id: c for c in self._chunks}

        if not self._chunks:
            self._bm25 = None
            return

        tokenized = [self._tokenize(c.content_text) for c in self._chunks]
        self._bm25 = BM25Plus(tokenized)

    def add(self, chunks: list[Chunk]) -> None:
        """Add chunks and rebuild. For incremental updates."""
        new_chunks = [c for c in chunks if c.content_text and c.id not in self._chunk_map]
        if not new_chunks:
            return
        self._chunks.extend(new_chunks)
        self._chunk_map.update({c.id: c for c in new_chunks})

        tokenized = [self._tokenize(c.content_text) for c in self._chunks]
        self._bm25 = BM25Plus(tokenized)

    def search(
        self,
        query: str,
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """BM25 search. Returns (chunk, score) pairs."""
        if self._bm25 is None or not self._chunks:
            return []

        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)

        # Pair with chunks and filter
        pairs: list[tuple[Chunk, float]] = []
        for chunk, score in zip(self._chunks, scores):
            if score <= 0:
                continue
            if modality_filter and chunk.modality not in modality_filter:
                continue
            pairs.append((chunk, float(score)))

        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenization."""
        return text.lower().split()


def reciprocal_rank_fusion(
    *result_lists: list[tuple[Chunk, float]],
    k: int = 60,
) -> list[tuple[Chunk, float]]:
    """Fuse multiple ranked lists using Reciprocal Rank Fusion (RRF).

    RRF score for document d = sum over lists L of: 1 / (k + rank_L(d))
    where k is a constant (default 60, per the original paper).

    This is the standard fusion method — simple, effective, and parameter-light.
    """
    scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, Chunk] = {}

    for results in result_lists:
        for rank, (chunk, _) in enumerate(results):
            scores[chunk.id] += 1.0 / (k + rank + 1)  # +1 because rank is 0-indexed
            if chunk.id not in chunk_map:
                chunk_map[chunk.id] = chunk

    fused = [(chunk_map[cid], score) for cid, score in scores.items()]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused
