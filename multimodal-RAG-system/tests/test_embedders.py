"""Tests for embedders (using mocks — real model tests are marked slow)."""

import math

from multimodal_rag.schemas import Chunk, Modality
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


class TestMockTextEmbedder:
    def test_embed_produces_correct_dimension(self):
        embedder = MockTextEmbedder(dim=128)
        assert embedder.dimension == 128

        vec = embedder.embed_query("test query")
        assert len(vec) == 128

    def test_embed_is_normalized(self):
        embedder = MockTextEmbedder(dim=64)
        vec = embedder.embed_query("hello world")
        norm = math.sqrt(sum(x * x for x in vec))
        assert abs(norm - 1.0) < 1e-6

    def test_embed_is_deterministic(self):
        embedder = MockTextEmbedder(dim=64)
        v1 = embedder.embed_query("same text")
        v2 = embedder.embed_query("same text")
        assert v1 == v2

    def test_different_text_different_vectors(self):
        embedder = MockTextEmbedder(dim=64)
        v1 = embedder.embed_query("hello")
        v2 = embedder.embed_query("world")
        assert v1 != v2

    def test_embed_chunks(self):
        embedder = MockTextEmbedder(dim=64)
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text="Revenue grew 15%",
                page_number=1,
            ),
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text="Operating margin expanded",
                page_number=2,
            ),
        ]

        result = embedder.embed_chunks(chunks)
        assert len(result) == 2
        assert result[0].embedding_text is not None
        assert len(result[0].embedding_text) == 64
        assert result[1].embedding_text is not None

    def test_skip_empty_text(self):
        embedder = MockTextEmbedder(dim=64)
        chunk = Chunk(
            document_id="d1",
            document_path="/test.pdf",
            modality=Modality.IMAGE,
            content_text="",
            page_number=1,
        )
        result = embedder.embed_chunks([chunk])
        assert result[0].embedding_text is None


class TestMockVisualEmbedder:
    def test_embed_chunks_with_bytes(self):
        embedder = MockVisualEmbedder(dim=64)
        chunk = Chunk(
            document_id="d1",
            document_path="/test.pdf",
            modality=Modality.IMAGE,
            content_bytes=b"fake image data",
            page_number=1,
        )
        result = embedder.embed_chunks([chunk])
        assert result[0].embedding_visual is not None
        assert len(result[0].embedding_visual) == 64

    def test_skip_chunks_without_bytes(self):
        embedder = MockVisualEmbedder(dim=64)
        chunk = Chunk(
            document_id="d1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="just text",
            page_number=1,
        )
        result = embedder.embed_chunks([chunk])
        assert result[0].embedding_visual is None

    def test_embed_query_returns_vector(self):
        embedder = MockVisualEmbedder(dim=64)
        vec = embedder.embed_query("chart showing revenue")
        assert len(vec) == 64


class TestEmbedderRegistry:
    def test_embed_all_routes_correctly(self):
        from multimodal_rag.embed.registry import EmbedderRegistry

        text_emb = MockTextEmbedder(dim=64)
        vis_emb = MockVisualEmbedder(dim=64)

        registry = EmbedderRegistry(
            text_embedder=text_emb,
            visual_embedder=vis_emb,
            table_embedder=text_emb,  # Tables use text embedder in test
        )

        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text="text content",
                page_number=1,
            ),
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.IMAGE,
                content_bytes=b"image bytes",
                page_number=2,
            ),
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TABLE,
                content_text="| A | B |\n| 1 | 2 |",
                page_number=3,
            ),
        ]

        result = registry.embed_all(chunks)

        # Text chunk should have text embedding
        assert result[0].embedding_text is not None
        assert result[0].embedding_visual is None

        # Image chunk should have visual embedding
        assert result[1].embedding_visual is not None

        # Table chunk should have text embedding (from table embedder)
        assert result[2].embedding_text is not None
