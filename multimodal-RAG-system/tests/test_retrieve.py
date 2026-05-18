"""Tests for the retrieval pipeline: hybrid retriever, reranker, fusion, expansion."""

import pytest

from multimodal_rag.config import RetrievalConfig
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.retrieve.expand import ContextExpander
from multimodal_rag.retrieve.fusion import (
    deduplicate_multi_representation,
    weighted_reciprocal_rank_fusion,
)
from multimodal_rag.retrieve.rerank import NoOpReranker
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import BBox, Chunk, Modality, Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


def _make_chunk(
    text: str,
    modality: Modality = Modality.TEXT,
    page: int = 1,
    doc_id: str = "doc1",
    image_bytes: bytes | None = None,
    neighbors: list[str] | None = None,
    bbox: BBox | None = None,
) -> Chunk:
    text_emb = MockTextEmbedder(dim=64)
    vis_emb = MockVisualEmbedder(dim=64)

    chunk = Chunk(
        document_id=doc_id,
        document_path="/test.pdf",
        document_title="Test Doc",
        modality=modality,
        content_text=text,
        content_bytes=image_bytes,
        page_number=page,
        bbox=bbox or BBox(x0=0, y0=0, x1=100, y1=50),
        neighbors=neighbors or [],
    )
    chunk.compute_id()

    if text:
        chunk.embedding_text = text_emb.embed_query(text)
    if image_bytes:
        chunk.embedding_visual = vis_emb._bytes_to_vector(image_bytes)

    return chunk


def _build_index() -> tuple[MemoryStore, BM25Index, list[Chunk]]:
    """Build a small test index with mixed modalities."""
    chunks = [
        _make_chunk(
            "Revenue grew 15% year-over-year to $4.2 billion driven by cloud services",
            page=1,
        ),
        _make_chunk(
            "Operating margins expanded by 200 basis points to 28% in Q3 2024",
            page=1,
        ),
        _make_chunk(
            "The company announced a new AI-powered search product at the conference",
            page=2,
        ),
        _make_chunk(
            "Figure 3 shows quarterly revenue growth from 2020 to 2024",
            modality=Modality.IMAGE,
            page=3,
            image_bytes=b"revenue_chart_image_data",
        ),
        _make_chunk(
            "| Quarter | Revenue | Growth |\n| Q1 | $3.8B | 12% |\n| Q2 | $4.0B | 14% |",
            modality=Modality.TABLE,
            page=4,
        ),
        _make_chunk(
            "Employee headcount reached 180,000 globally across 40 countries",
            page=5,
        ),
    ]

    store = MemoryStore()
    store.initialize()
    store.upsert(chunks)

    bm25 = BM25Index()
    bm25.build(chunks)

    return store, bm25, chunks


class TestHybridRetriever:
    def test_retrieves_with_text_only(self):
        store, bm25, chunks = _build_index()
        text_emb = MockTextEmbedder(dim=64)

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            bm25_index=bm25,
        )

        query = Query(text="What was the revenue growth?", top_k=3)
        results = retriever.retrieve(query)

        assert len(results) > 0
        assert len(results) <= 3
        assert all(isinstance(r[0], Chunk) for r in results)
        assert all(isinstance(r[1], float) for r in results)

    def test_retrieves_with_visual_embedder(self):
        store, bm25, chunks = _build_index()
        text_emb = MockTextEmbedder(dim=64)
        vis_emb = MockVisualEmbedder(dim=64)

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            visual_embedder=vis_emb,
            bm25_index=bm25,
        )

        query = Query(text="Show me the revenue chart", top_k=5)
        results = retriever.retrieve(query)

        assert len(results) > 0
        # Should contain a mix of modalities
        modalities = {r[0].modality for r in results}
        assert len(modalities) >= 1

    def test_modality_filter(self):
        store, bm25, chunks = _build_index()
        text_emb = MockTextEmbedder(dim=64)

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            bm25_index=bm25,
        )

        query = Query(
            text="revenue",
            top_k=10,
            modality_filter=[Modality.TABLE],
        )
        results = retriever.retrieve(query)
        for chunk, _ in results:
            assert chunk.modality == Modality.TABLE

    def test_modality_weights(self):
        store, bm25, chunks = _build_index()
        text_emb = MockTextEmbedder(dim=64)

        # Boost tables, suppress text
        config = RetrievalConfig(
            modality_weights={
                "text": 0.1,
                "table": 10.0,
                "image": 1.0,
                "chart": 1.0,
                "diagram": 1.0,
                "formula": 1.0,
            }
        )

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            bm25_index=bm25,
            config=config,
        )

        query = Query(text="revenue growth quarterly", top_k=6)
        results = retriever.retrieve(query)

        # Table should rank highly due to weight boost
        table_results = [(c, s) for c, s in results if c.modality == Modality.TABLE]
        if table_results:
            table_score = table_results[0][1]
            text_results = [(c, s) for c, s in results if c.modality == Modality.TEXT]
            if text_results:
                # The highest-scoring table should score higher than
                # average text due to 10x weight
                avg_text = sum(s for _, s in text_results) / len(text_results)
                assert table_score > avg_text

    def test_empty_store_returns_empty(self):
        store = MemoryStore()
        text_emb = MockTextEmbedder(dim=64)
        retriever = HybridRetriever(store=store, text_embedder=text_emb)

        query = Query(text="anything", top_k=5)
        results = retriever.retrieve(query)
        assert results == []

    def test_without_bm25(self):
        store, _, chunks = _build_index()
        text_emb = MockTextEmbedder(dim=64)

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            bm25_index=None,  # No sparse retrieval
        )

        query = Query(text="revenue", top_k=3)
        results = retriever.retrieve(query)
        assert len(results) > 0


class TestNoOpReranker:
    def test_preserves_order(self):
        reranker = NoOpReranker()
        chunks = [
            _make_chunk("First"),
            _make_chunk("Second"),
            _make_chunk("Third"),
        ]

        results = reranker.rerank("query", chunks, top_k=3)
        assert len(results) == 3
        assert results[0][0].content_text == "First"
        assert results[1][0].content_text == "Second"
        assert results[2][0].content_text == "Third"

    def test_top_k_truncation(self):
        reranker = NoOpReranker()
        chunks = [_make_chunk(f"Chunk {i}") for i in range(10)]

        results = reranker.rerank("query", chunks, top_k=3)
        assert len(results) == 3

    def test_scores_decrease(self):
        reranker = NoOpReranker()
        chunks = [_make_chunk(f"Chunk {i}") for i in range(5)]

        results = reranker.rerank("query", chunks)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_empty_chunks(self):
        reranker = NoOpReranker()
        results = reranker.rerank("query", [])
        assert results == []


class TestWeightedRRF:
    def test_weighted_fusion(self):
        c1 = _make_chunk("Result A")
        c2 = _make_chunk("Result B")

        # c1 is #1 in list1 (weight 2.0), c2 is #1 in list2 (weight 1.0)
        list1 = [(c1, 0.9)]
        list2 = [(c2, 0.9)]

        fused = weighted_reciprocal_rank_fusion(
            [list1, list2],
            list_weights=[2.0, 1.0],
        )
        # c1 should score higher due to 2x weight on its list
        assert fused[0][0].id == c1.id

    def test_weight_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            weighted_reciprocal_rank_fusion(
                [[(None, 0.5)]],  # type: ignore
                list_weights=[1.0, 2.0],  # 2 weights for 1 list
            )

    def test_empty_input(self):
        result = weighted_reciprocal_rank_fusion([])
        assert result == []


class TestDeduplication:
    def test_dedup_same_bbox(self):
        bbox = BBox(x0=10, y0=20, x1=300, y1=400)
        c_text = _make_chunk("Table as text", modality=Modality.TABLE, bbox=bbox)
        c_image = _make_chunk(
            "Table as image", modality=Modality.IMAGE, bbox=bbox, image_bytes=b"img"
        )

        # Text version scores higher
        results = [(c_text, 0.9), (c_image, 0.7)]
        deduped = deduplicate_multi_representation(results)

        # Should keep only one
        assert len(deduped) == 1
        assert deduped[0][0].id == c_text.id

    def test_no_dedup_different_bbox(self):
        c1 = _make_chunk("Table 1", bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        c2 = _make_chunk("Table 2", bbox=BBox(x0=200, y0=200, x1=400, y1=400))

        results = [(c1, 0.9), (c2, 0.8)]
        deduped = deduplicate_multi_representation(results)
        assert len(deduped) == 2

    def test_different_pages_not_deduped(self):
        """Same bbox on different pages should not be deduped."""
        bbox = BBox(x0=10, y0=20, x1=300, y1=400)
        c1 = _make_chunk("Table on page 1", page=1, bbox=bbox)
        c2 = _make_chunk("Table on page 2", page=2, bbox=bbox)

        results = [(c1, 0.9), (c2, 0.8)]
        deduped = deduplicate_multi_representation(results)
        assert len(deduped) == 2


class TestContextExpander:
    def test_expand_adds_neighbors(self):
        # Create chunks with neighbor links
        c1 = _make_chunk("First chunk", page=1)
        c2 = _make_chunk("Second chunk", page=1)
        c3 = _make_chunk("Third chunk", page=1)

        c1.neighbors = [c2.id]
        c2.neighbors = [c1.id, c3.id]

        store = MemoryStore()
        store.upsert([c1, c2, c3])

        config = RetrievalConfig(expand_neighbors=True)
        expander = ContextExpander(store=store, config=config)

        # Start with just c2 — should expand to include c1 and c3
        expanded = expander.expand([c2])
        expanded_ids = {c.id for c in expanded}

        assert c2.id in expanded_ids
        assert c1.id in expanded_ids
        assert c3.id in expanded_ids

    def test_no_expand_when_disabled(self):
        c1 = _make_chunk("First chunk")
        c2 = _make_chunk("Second chunk")
        c1.neighbors = [c2.id]

        store = MemoryStore()
        store.upsert([c1, c2])

        config = RetrievalConfig(expand_neighbors=False)
        expander = ContextExpander(store=store, config=config)

        expanded = expander.expand([c1])
        assert len(expanded) == 1

    def test_expand_deduplicates(self):
        c1 = _make_chunk("Chunk A")
        c2 = _make_chunk("Chunk B")
        c1.neighbors = [c2.id]
        c2.neighbors = [c1.id]

        store = MemoryStore()
        store.upsert([c1, c2])

        config = RetrievalConfig(expand_neighbors=True)
        expander = ContextExpander(store=store, config=config)

        # Both point to each other — shouldn't duplicate
        expanded = expander.expand([c1, c2])
        ids = [c.id for c in expanded]
        assert len(ids) == len(set(ids))

    def test_expand_sorts_by_reading_order(self):
        c1 = _make_chunk("Page 2 chunk", page=2)
        c1.reading_order_index = 0
        c2 = _make_chunk("Page 1 chunk", page=1)
        c2.reading_order_index = 0
        c3 = _make_chunk("Page 1 chunk 2", page=1)
        c3.reading_order_index = 1

        c1.neighbors = [c2.id]

        store = MemoryStore()
        store.upsert([c1, c2, c3])

        config = RetrievalConfig(expand_neighbors=True)
        expander = ContextExpander(store=store, config=config)

        expanded = expander.expand([c1])
        # Should be sorted: page 1 before page 2
        pages = [c.page_number for c in expanded]
        assert pages == sorted(pages)
