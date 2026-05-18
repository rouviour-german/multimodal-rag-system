"""Tests for chunkers."""

from multimodal_rag.config import IngestConfig
from multimodal_rag.ingest.chunkers.text_chunker import TextChunker
from multimodal_rag.schemas import BBox, Chunk, Modality


class TestTextChunker:
    def test_short_text_passes_through(self):
        chunker = TextChunker()
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text="Short text.",
                page_number=1,
            )
        ]
        result = chunker.chunk(chunks)
        assert len(result) == 1
        assert result[0].content_text == "Short text."

    def test_long_text_is_split(self):
        config = IngestConfig(chunk_size=50, chunk_overlap=10)  # ~200 chars target
        chunker = TextChunker(config)

        long_text = ". ".join([f"Sentence number {i} with some content" for i in range(50)])
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text=long_text,
                page_number=1,
            )
        ]
        result = chunker.chunk(chunks)
        assert len(result) > 1

        # All sub-chunks should have computed IDs
        for c in result:
            assert c.id

        # All sub-chunks should have reading order
        indices = [c.reading_order_index for c in result]
        assert indices == sorted(indices)

    def test_non_text_chunks_pass_through(self):
        chunker = TextChunker()
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.IMAGE,
                content_bytes=b"fake image bytes",
                page_number=1,
            )
        ]
        result = chunker.chunk(chunks)
        assert len(result) == 1
        assert result[0].modality == Modality.IMAGE

    def test_neighbor_links_after_split(self):
        config = IngestConfig(chunk_size=50, chunk_overlap=10)
        chunker = TextChunker(config)

        long_text = ". ".join([f"Sentence {i}" for i in range(100)])
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text=long_text,
                page_number=1,
            )
        ]
        result = chunker.chunk(chunks)

        # Middle chunks should have 2 neighbors (prev + next)
        if len(result) > 2:
            assert len(result[1].neighbors) == 2

        # First chunk should have 1 neighbor (next only)
        assert len(result[0].neighbors) == 1

        # Last chunk should have 1 neighbor (prev only)
        assert len(result[-1].neighbors) == 1

    def test_preserves_metadata(self):
        config = IngestConfig(chunk_size=50, chunk_overlap=10)
        chunker = TextChunker(config)

        long_text = ". ".join([f"Sentence {i} with enough words to be long" for i in range(50)])
        chunks = [
            Chunk(
                document_id="d1",
                document_path="/test.pdf",
                modality=Modality.TEXT,
                content_text=long_text,
                page_number=5,
                parent_section="Results",
                bbox=BBox(x0=0, y0=0, x1=500, y1=100),
            )
        ]
        result = chunker.chunk(chunks)

        for c in result:
            assert c.page_number == 5
            assert c.parent_section == "Results"
            assert c.document_id == "d1"
