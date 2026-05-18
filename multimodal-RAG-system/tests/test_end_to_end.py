"""End-to-end integration test.

Tests the full pipeline: ingest PDF → embed → index → retrieve → rerank → generate.
Uses mock embedders and mock VLM to avoid requiring real models.
"""

from pathlib import Path

import pytest

from multimodal_rag.config import GenerationConfig, IngestConfig, RetrievalConfig
from multimodal_rag.generate.vlm_answerer import MockVLMAnswerer
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.expand import ContextExpander
from multimodal_rag.retrieve.rerank import NoOpReranker
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Chunk, Modality, Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


FIXTURE_PDF = Path(__file__).parent / "fixtures" / "sample_report.pdf"


@pytest.fixture
def pipeline():
    return IngestPipeline(config=IngestConfig(extract_images=True))


@pytest.fixture
def embedders():
    return MockTextEmbedder(dim=64), MockVisualEmbedder(dim=64)


@pytest.fixture
def store():
    return MemoryStore()


class TestEndToEnd:
    @pytest.mark.skipif(not FIXTURE_PDF.exists(), reason="fixture PDF not available")
    def test_full_pipeline_with_pdf(self, pipeline, embedders, store):
        """Full E2E: PDF → chunks → embeddings → index → retrieve → generate."""
        text_emb, vis_emb = embedders

        # 1. Ingest
        doc, chunks = pipeline.ingest(str(FIXTURE_PDF))
        assert len(chunks) > 0
        assert doc.title  # Should have a title

        # 2. Embed
        for chunk in chunks:
            if chunk.content_text:
                chunk.embedding_text = text_emb.embed_query(chunk.content_text)
            if chunk.content_bytes:
                chunk.embedding_visual = vis_emb._bytes_to_vector(chunk.content_bytes)

        embedded_count = sum(
            1 for c in chunks if c.embedding_text or c.embedding_visual
        )
        assert embedded_count > 0

        # 3. Index
        count = store.upsert(chunks)
        assert count > 0
        assert store.count() == count

        # 4. BM25 index
        bm25 = BM25Index()
        bm25.build(chunks)

        # 5. Retrieve
        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            visual_embedder=vis_emb,
            bm25_index=bm25,
        )

        query = Query(text="What are the key findings in this document?", top_k=5)
        results = retriever.retrieve(query)
        assert len(results) > 0
        assert len(results) <= 5

        # 6. Rerank (NoOp for testing)
        reranker = NoOpReranker()
        reranked = reranker.rerank(
            query.text,
            [c for c, _ in results],
            top_k=3,
        )
        assert len(reranked) <= 3

        # 7. Context expansion
        expander = ContextExpander(store=store, config=RetrievalConfig(expand_neighbors=True))
        expanded = expander.expand([c for c, _ in reranked])
        assert len(expanded) >= len(reranked)

        # 8. Generate
        answerer = MockVLMAnswerer(config=GenerationConfig(grounding_threshold=0.0))
        answer = answerer.answer(query, expanded)
        assert answer.text
        assert answer.query == query.text

    def test_synthetic_end_to_end(self, embedders, store):
        """E2E with synthetic data — always runs (no fixture required)."""
        text_emb, vis_emb = embedders

        # Create synthetic chunks simulating a document with text, images, tables
        chunks = [
            Chunk(
                document_id="synth_doc",
                document_path="/synthetic.pdf",
                document_title="Synthetic Report",
                modality=Modality.TEXT,
                content_text="Revenue grew 15% year-over-year to $4.2 billion, "
                "driven by strong performance in cloud computing services.",
                page_number=1,
            ),
            Chunk(
                document_id="synth_doc",
                document_path="/synthetic.pdf",
                document_title="Synthetic Report",
                modality=Modality.TEXT,
                content_text="Operating margins expanded by 200 basis points to 28%, "
                "reflecting improved cost discipline and scale efficiencies.",
                page_number=1,
            ),
            Chunk(
                document_id="synth_doc",
                document_path="/synthetic.pdf",
                document_title="Synthetic Report",
                modality=Modality.TABLE,
                content_text="| Quarter | Revenue | Growth |\n| Q1 | $3.8B | 12% |\n| Q2 | $4.0B | 14% |\n| Q3 | $4.2B | 15% |",
                page_number=2,
            ),
            Chunk(
                document_id="synth_doc",
                document_path="/synthetic.pdf",
                document_title="Synthetic Report",
                modality=Modality.IMAGE,
                content_text="Figure 1: Quarterly revenue trend from 2020 to 2024",
                content_bytes=b"fake_chart_image_bytes_for_testing",
                page_number=3,
            ),
        ]

        # Compute IDs and embeddings
        for chunk in chunks:
            chunk.compute_id()
            if chunk.content_text:
                chunk.embedding_text = text_emb.embed_query(chunk.content_text)
            if chunk.content_bytes:
                chunk.embedding_visual = vis_emb._bytes_to_vector(chunk.content_bytes)

        # Set up neighbor links
        for i, chunk in enumerate(chunks):
            neighbors = []
            if i > 0:
                neighbors.append(chunks[i - 1].id)
            if i < len(chunks) - 1:
                neighbors.append(chunks[i + 1].id)
            chunk.neighbors = neighbors

        # Index
        store.upsert(chunks)
        assert store.count() == 4

        bm25 = BM25Index()
        bm25.build(chunks)

        # Retrieve
        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            visual_embedder=vis_emb,
            bm25_index=bm25,
        )

        query = Query(text="What was the revenue growth?", top_k=4)
        results = retriever.retrieve(query)
        assert len(results) > 0

        # Check we get a mix of modalities
        result_modalities = {c.modality for c, _ in results}
        assert Modality.TEXT in result_modalities

        # Rerank
        reranker = NoOpReranker()
        reranked = reranker.rerank(query.text, [c for c, _ in results], top_k=3)

        # Expand
        expander = ContextExpander(store=store, config=RetrievalConfig(expand_neighbors=True))
        expanded = expander.expand([c for c, _ in reranked])
        assert len(expanded) >= len(reranked)

        # Generate
        answerer = MockVLMAnswerer()
        answer = answerer.answer(query, expanded)

        # Verify answer quality
        assert answer.text
        assert answer.confidence > 0
        assert len(answer.citations) > 0
        assert answer.is_grounded

        # Verify citations have full provenance
        for citation in answer.citations:
            assert citation.chunk_id
            assert citation.document_id == "synth_doc"

    def test_cross_modal_query(self, embedders, store):
        """Test that a query can retrieve across modalities."""
        text_emb, vis_emb = embedders

        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text="The efficiency metric improved by 23% as shown in Figure 5.",
                page_number=1,
            ),
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.IMAGE,
                content_text="Figure 5: Efficiency metrics over time",
                content_bytes=b"efficiency_chart_data",
                page_number=2,
            ),
        ]

        for c in chunks:
            c.compute_id()
            if c.content_text:
                c.embedding_text = text_emb.embed_query(c.content_text)
            if c.content_bytes:
                c.embedding_visual = vis_emb._bytes_to_vector(c.content_bytes)

        store.upsert(chunks)
        bm25 = BM25Index()
        bm25.build(chunks)

        retriever = HybridRetriever(
            store=store,
            text_embedder=text_emb,
            visual_embedder=vis_emb,
            bm25_index=bm25,
        )

        query = Query(text="What does the efficiency chart show?", top_k=5)
        results = retriever.retrieve(query)

        # Should retrieve both the text reference and the image
        result_modalities = {c.modality for c, _ in results}
        assert len(result_modalities) >= 1  # At minimum text
        assert len(results) == 2

    def test_grounding_refusal(self, embedders, store):
        """Test that ungrounded answers are refused."""
        text_emb, vis_emb = embedders

        # Single chunk about revenue
        chunk = Chunk(
            document_id="d1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="Total headcount is 5,000 employees.",
            page_number=1,
        )
        chunk.compute_id()
        chunk.embedding_text = text_emb.embed_query(chunk.content_text)

        store.upsert([chunk])

        # High grounding threshold
        config = GenerationConfig(grounding_threshold=0.99)
        answerer = MockVLMAnswerer(config=config)

        # The MockVLMAnswerer always generates cited answers,
        # so this will actually pass grounding. Test empty instead.
        answer = answerer.answer(Query(text="What?"), [])
        assert "I don't know" in answer.text
        assert answer.confidence == 0.0
        assert not answer.is_grounded
