"""First-stage multimodal retriever.

Combines dense (text + visual) and sparse (BM25) retrieval, then fuses
results with reciprocal rank fusion. Favors recall over precision —
the reranker handles precision.
"""

from __future__ import annotations

import logging

from multimodal_rag.config import RetrievalConfig
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.index.hybrid import BM25Index, reciprocal_rank_fusion
from multimodal_rag.retrieve._base import BaseRetriever
from multimodal_rag.schemas import Chunk, Query

logger = logging.getLogger(__name__)


class HybridRetriever(BaseRetriever):
    """Multi-signal retriever: dense text + dense visual + sparse BM25.

    Strategy:
    1. Query text embedder → search text vectors
    2. Query visual embedder → search visual vectors (cross-modal)
    3. Query BM25 → sparse text search
    4. Fuse all three ranked lists with RRF
    5. Apply modality weights
    6. Return top_k candidates for reranking

    The key insight: we over-retrieve (favor recall) because the reranker
    will fix precision. Getting a relevant chart that ranks #18 in dense
    retrieval is fine — the reranker will promote it if it's truly relevant.
    """

    def __init__(
        self,
        store: BaseVectorStore,
        text_embedder: BaseEmbedder,
        visual_embedder: BaseEmbedder | None = None,
        bm25_index: BM25Index | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.store = store
        self.text_embedder = text_embedder
        self.visual_embedder = visual_embedder
        self.bm25 = bm25_index
        self.config = config or RetrievalConfig()

    def retrieve(self, query: Query) -> list[tuple[Chunk, float]]:
        top_k = query.top_k
        modality_filter = query.modality_filter

        result_lists: list[list[tuple[Chunk, float]]] = []

        # 1. Dense text retrieval
        text_embedding = self.text_embedder.embed_query(query.text)
        text_results = self.store.search_by_text(
            text_embedding, top_k=top_k, modality_filter=modality_filter
        )
        if text_results:
            result_lists.append(text_results)

        # 2. Dense visual retrieval (cross-modal: text query → visual space)
        if self.visual_embedder is not None:
            visual_embedding = self.visual_embedder.embed_query(query.text)
            visual_results = self.store.search_by_visual(
                visual_embedding, top_k=top_k, modality_filter=modality_filter
            )
            if visual_results:
                result_lists.append(visual_results)

        # 3. Sparse BM25 retrieval
        if self.bm25 is not None:
            bm25_results = self.bm25.search(
                query.text, top_k=top_k, modality_filter=modality_filter
            )
            if bm25_results:
                result_lists.append(bm25_results)

        if not result_lists:
            return []

        # 4. Fuse with RRF
        fused = reciprocal_rank_fusion(*result_lists)

        # 5. Apply modality weights
        weighted = self._apply_modality_weights(fused)

        # Re-sort after weighting
        weighted.sort(key=lambda x: x[1], reverse=True)

        return weighted[:top_k]

    def _apply_modality_weights(
        self, results: list[tuple[Chunk, float]]
    ) -> list[tuple[Chunk, float]]:
        """Scale scores by modality weight from config."""
        weights = self.config.modality_weights
        return [
            (chunk, score * weights.get(chunk.modality.value, 1.0))
            for chunk, score in results
        ]
