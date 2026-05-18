"""Base retriever and reranker contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multimodal_rag.schemas import Chunk, Query


class BaseRetriever(ABC):
    """First-stage retrieval: favor recall over precision.

    Combines dense and sparse signals across modalities, then returns
    a generous candidate set for the reranker to refine.
    """

    @abstractmethod
    def retrieve(self, query: Query) -> list[tuple[Chunk, float]]:
        """Return up to query.top_k (chunk, score) pairs, recall-oriented."""
        ...


class BaseReranker(ABC):
    """Second-stage reranking: cross-encoder that sees actual content.

    Takes first-stage candidates and reranks them using a model that
    reads the full text/image content, not just embeddings.
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Rerank chunks for the given query. Returns top_k (chunk, score) pairs."""
        ...
