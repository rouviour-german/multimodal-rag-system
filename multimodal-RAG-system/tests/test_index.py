"""Tests for vector stores and hybrid index."""

import pytest

from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.index.hybrid import BM25Index, reciprocal_rank_fusion
from multimodal_rag.schemas import BBox, Chunk, Modality
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


def _make_chunk(
    text: str,
    modality: Modality = Modality.TEXT,
    page: int = 1,
    doc_id: str = "doc1",
    image_bytes: bytes | None = None,
) -> Chunk:
    """Helper to create a chunk with embeddings."""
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
        bbox=BBox(x0=0, y0=0, x1=100, y1=50),
    )
    chunk.compute_id()

    if text:
        chunk.embedding_text = text_emb.embed_query(text)
    if image_bytes:
        chunk.embedding_visual = vis_emb._bytes_to_vector(image_bytes)

    return chunk


class TestMemoryStore:
    def test_initialize_and_upsert(self):
        store = MemoryStore()
        store.initialize()

        chunks = [
            _make_chunk("Revenue grew 15% year-over-year", page=1),
            _make_chunk("Operating margins expanded by 200bps", page=1),
            _make_chunk("Cloud revenue reached $1.8 billion", page=2),
        ]

        count = store.upsert(chunks)
        assert count == 3
        assert store.count() == 3

    def test_search_by_text(self):
        store = MemoryStore()
        store.initialize()

        chunks = [
            _make_chunk("Revenue grew 15% year-over-year to $4.2 billion"),
            _make_chunk("The company hired 500 new engineers in Q3"),
            _make_chunk("Cloud computing revenue reached record highs"),
        ]
        store.upsert(chunks)

        text_emb = MockTextEmbedder(dim=64)
        query_vec = text_emb.embed_query("What was the revenue growth?")

        results = store.search_by_text(query_vec, top_k=3)
        assert len(results) == 3
        assert all(isinstance(r[0], Chunk) for r in results)
        assert all(isinstance(r[1], float) for r in results)
        # Scores should be in descending order
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_by_visual(self):
        store = MemoryStore()

        chunks = [
            _make_chunk(
                "Chart showing revenue",
                modality=Modality.IMAGE,
                image_bytes=b"revenue_chart_bytes",
            ),
            _make_chunk(
                "Photo of headquarters",
                modality=Modality.IMAGE,
                image_bytes=b"photo_bytes_hq",
            ),
        ]
        store.upsert(chunks)

        vis_emb = MockVisualEmbedder(dim=64)
        query_vec = vis_emb.embed_query("revenue chart")

        results = store.search_by_visual(query_vec, top_k=2)
        assert len(results) == 2

    def test_search_same_text_returns_perfect_score(self):
        """Searching with the exact embedding of a stored chunk should return score ~1.0."""
        store = MemoryStore()
        chunk = _make_chunk("exact match test")
        store.upsert([chunk])

        results = store.search_by_text(chunk.embedding_text, top_k=1)  # type: ignore
        assert len(results) == 1
        assert results[0][1] > 0.99  # Should be ~1.0

    def test_modality_filter(self):
        store = MemoryStore()

        chunks = [
            _make_chunk("Text about revenue", modality=Modality.TEXT),
            _make_chunk("Image of chart", modality=Modality.IMAGE, image_bytes=b"img"),
        ]
        store.upsert(chunks)

        text_emb = MockTextEmbedder(dim=64)
        query_vec = text_emb.embed_query("revenue")

        results = store.search_by_text(
            query_vec, top_k=10, modality_filter=[Modality.TEXT]
        )
        for chunk, _ in results:
            assert chunk.modality == Modality.TEXT

    def test_get_by_ids(self):
        store = MemoryStore()

        chunks = [
            _make_chunk("First chunk"),
            _make_chunk("Second chunk"),
        ]
        store.upsert(chunks)

        retrieved = store.get_by_ids([chunks[0].id])
        assert len(retrieved) == 1
        assert retrieved[0].id == chunks[0].id
        assert retrieved[0].content_text == "First chunk"

    def test_get_by_ids_missing(self):
        store = MemoryStore()
        retrieved = store.get_by_ids(["nonexistent"])
        assert retrieved == []

    def test_delete_document(self):
        store = MemoryStore()

        chunks = [
            _make_chunk("Chunk from doc1", doc_id="doc1"),
            _make_chunk("Chunk from doc2", doc_id="doc2"),
        ]
        store.upsert(chunks)
        assert store.count() == 2

        deleted = store.delete_document("doc1")
        assert deleted == 1
        assert store.count() == 1

    def test_upsert_overwrites(self):
        store = MemoryStore()
        chunk = _make_chunk("Original text")
        store.upsert([chunk])
        assert store.count() == 1

        # Upsert same ID again
        store.upsert([chunk])
        assert store.count() == 1

    def test_skip_chunks_without_embeddings(self):
        store = MemoryStore()
        chunk = Chunk(
            document_id="d1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="no embeddings",
            page_number=1,
        )
        chunk.compute_id()
        count = store.upsert([chunk])
        assert count == 0


class TestBM25Index:
    def test_build_and_search(self):
        index = BM25Index()
        chunks = [
            _make_chunk("Revenue grew 15% year-over-year to $4.2 billion"),
            _make_chunk("The company hired 500 new engineers"),
            _make_chunk("Cloud computing services expanded globally"),
        ]
        index.build(chunks)

        results = index.search("revenue growth", top_k=2)
        assert len(results) > 0
        assert "revenue" in results[0][0].content_text.lower()

    def test_empty_index(self):
        index = BM25Index()
        index.build([])
        results = index.search("anything", top_k=5)
        assert results == []

    def test_modality_filter(self):
        index = BM25Index()
        chunks = [
            _make_chunk("Revenue data in text", modality=Modality.TEXT),
            _make_chunk("Revenue data in table", modality=Modality.TABLE),
        ]
        index.build(chunks)

        results = index.search("revenue", top_k=5, modality_filter=[Modality.TABLE])
        assert all(c.modality == Modality.TABLE for c, _ in results)

    def test_add_incremental(self):
        index = BM25Index()
        chunks1 = [_make_chunk("The annual finance report covers quarterly earnings and profit margins")]
        index.build(chunks1)

        chunks2 = [_make_chunk("Kubernetes orchestration handles container scheduling and deployment pipelines")]
        index.add(chunks2)

        assert len(index._chunks) == 2

        # Search for a term unique to the second chunk
        results = index.search("kubernetes container orchestration deployment", top_k=5)
        assert len(results) > 0
        assert "kubernetes" in results[0][0].content_text.lower()


class TestReciprocalRankFusion:
    def test_basic_fusion(self):
        c1 = _make_chunk("Chunk A")
        c2 = _make_chunk("Chunk B")
        c3 = _make_chunk("Chunk C")

        list1 = [(c1, 0.9), (c2, 0.7), (c3, 0.5)]
        list2 = [(c2, 0.95), (c3, 0.8), (c1, 0.3)]

        fused = reciprocal_rank_fusion(list1, list2)
        assert len(fused) == 3
        fused_ids = {c.id for c, _ in fused}
        assert fused_ids == {c1.id, c2.id, c3.id}

    def test_scores_decrease(self):
        c1 = _make_chunk("Chunk A")
        c2 = _make_chunk("Chunk B")

        list1 = [(c1, 0.9), (c2, 0.5)]
        fused = reciprocal_rank_fusion(list1)

        scores = [s for _, s in fused]
        assert scores == sorted(scores, reverse=True)

    def test_overlapping_results_boost(self):
        """Chunks appearing in multiple lists get higher RRF scores."""
        c1 = _make_chunk("Appears in both")
        c2 = _make_chunk("Only in list 1")
        c3 = _make_chunk("Only in list 2")

        list1 = [(c1, 0.9), (c2, 0.8)]
        list2 = [(c1, 0.9), (c3, 0.8)]

        fused = reciprocal_rank_fusion(list1, list2)
        assert fused[0][0].id == c1.id
        assert fused[0][1] > fused[1][1]

    def test_empty_lists(self):
        result = reciprocal_rank_fusion()
        assert result == []

    def test_single_list(self):
        c1 = _make_chunk("Only chunk")
        result = reciprocal_rank_fusion([(c1, 0.9)])
        assert len(result) == 1
        assert result[0][0].id == c1.id
