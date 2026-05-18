"""Shared application state — singleton holding the index, embedders, and retriever.

Initialized once on startup and shared across all request handlers.
Uses mock embedders by default if real models aren't available.
"""

from __future__ import annotations

import logging
from typing import Any

from multimodal_rag.config import Settings, get_settings
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.expand import ContextExpander
from multimodal_rag.retrieve.rerank import NoOpReranker
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.retrieve._base import BaseReranker
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.schemas import Chunk

logger = logging.getLogger(__name__)

_state: AppState | None = None


class AppState:
    """Holds all shared state for the service."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.store: BaseVectorStore | None = None
        self.bm25: BM25Index | None = None
        self.text_embedder: BaseEmbedder | None = None
        self.visual_embedder: BaseEmbedder | None = None
        self.retriever: HybridRetriever | None = None
        self.reranker: BaseReranker | None = None
        self.expander: ContextExpander | None = None
        self.pipeline: IngestPipeline | None = None
        self._all_chunks: list[Chunk] = []

    def initialize(self) -> None:
        """Initialize all components. Called once on startup."""
        self.settings.ensure_dirs()

        # Ingest pipeline
        self.pipeline = IngestPipeline(config=self.settings.ingest)

        # Try to load real embedders, fall back to mocks
        self.text_embedder, self.visual_embedder = self._init_embedders()

        # Vector store
        backend = self.settings.vector_store.backend
        if backend == "qdrant":
            try:
                from multimodal_rag.index.qdrant_store import QdrantStore
                self.store = QdrantStore(
                    config=self.settings.vector_store,
                    text_dim=self.text_embedder.dimension,
                    visual_dim=self.visual_embedder.dimension if self.visual_embedder else 64,
                )
                self.store.initialize()
            except Exception:
                logger.warning("Qdrant unavailable, falling back to in-memory store")
                self.store = MemoryStore()
        else:
            self.store = MemoryStore()

        # BM25
        self.bm25 = BM25Index()

        # Retriever
        self.retriever = HybridRetriever(
            store=self.store,
            text_embedder=self.text_embedder,
            visual_embedder=self.visual_embedder,
            bm25_index=self.bm25,
            config=self.settings.retrieval,
        )

        # Reranker (try real, fall back to no-op)
        self.reranker = self._init_reranker()

        # Context expander
        self.expander = ContextExpander(
            store=self.store,
            config=self.settings.retrieval,
        )

        logger.info("AppState initialized (store=%s)", type(self.store).__name__)

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Add embedded chunks to the index."""
        count = self.store.upsert(chunks)
        self._all_chunks.extend(chunks)
        self.bm25.build(self._all_chunks)
        return count

    def _init_embedders(self) -> tuple[BaseEmbedder, BaseEmbedder | None]:
        """Try to load real embedders, fall back to mocks.

        Tests both import AND model loading — if either fails, use mocks.
        """
        text_emb: BaseEmbedder
        vis_emb: BaseEmbedder | None = None

        try:
            from multimodal_rag.embed.text_embedder import TextEmbedder
            emb = TextEmbedder(self.settings.text_embedder)
            # Force model load to verify it works
            emb.embed_query("test")
            text_emb = emb
            logger.info("Using real text embedder: %s", self.settings.text_embedder.model_name)
        except Exception as e:
            logger.warning("Real text embedder unavailable (%s), using mock", e)
            from tests.mock_embedders import MockTextEmbedder
            text_emb = MockTextEmbedder(dim=self.settings.text_embedder.dimension)

        try:
            from multimodal_rag.embed.visual_embedder import VisualEmbedder
            emb_v = VisualEmbedder(self.settings.visual_embedder)
            emb_v.embed_query("test")
            vis_emb = emb_v
            logger.info("Using real visual embedder: %s", self.settings.visual_embedder.model_name)
        except Exception as e:
            logger.warning("Real visual embedder unavailable (%s), using mock", e)
            from tests.mock_embedders import MockVisualEmbedder
            vis_emb = MockVisualEmbedder(dim=self.settings.visual_embedder.dimension)

        return text_emb, vis_emb

    def _init_reranker(self) -> BaseReranker:
        try:
            from multimodal_rag.retrieve.rerank import CrossEncoderReranker
            reranker = CrossEncoderReranker(self.settings.reranker)
            # Force model load to verify it works
            reranker._load_model()
            logger.info("Using cross-encoder reranker: %s", self.settings.reranker.model_name)
            return reranker
        except Exception as e:
            logger.warning("Cross-encoder reranker unavailable (%s), using no-op", e)
            return NoOpReranker()


def get_state() -> AppState:
    """Get or create the global AppState singleton."""
    global _state
    if _state is None:
        _state = AppState()
    return _state


def reset_state() -> None:
    """Reset state (for testing)."""
    global _state
    _state = None
