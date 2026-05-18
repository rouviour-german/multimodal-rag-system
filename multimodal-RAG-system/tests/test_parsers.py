"""Tests for document parsers."""

from pathlib import Path

import pytest

from multimodal_rag.schemas import Modality


class TestPDFParser:
    def test_parse_returns_document_and_chunks(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        doc, chunks = parser.parse(sample_pdf_path)

        assert doc.id
        assert doc.file_type == "pdf"
        assert doc.num_pages == 3
        assert len(chunks) > 0

    def test_text_chunks_have_content_and_layout(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        _, chunks = parser.parse(sample_pdf_path)

        text_chunks = [c for c in chunks if c.modality == Modality.TEXT]
        assert len(text_chunks) > 0

        for chunk in text_chunks:
            assert chunk.content_text
            assert chunk.page_number > 0
            assert chunk.bbox is not None
            assert chunk.id  # IDs should be computed

    def test_image_chunks_have_bytes_and_bbox(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        _, chunks = parser.parse(sample_pdf_path)

        image_chunks = [c for c in chunks if c.modality == Modality.IMAGE]
        assert len(image_chunks) >= 1, "Should extract at least one image"

        for chunk in image_chunks:
            assert chunk.content_bytes is not None
            assert len(chunk.content_bytes) > 0
            assert chunk.page_number > 0

    def test_reading_order_is_set(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        _, chunks = parser.parse(sample_pdf_path)

        indices = [c.reading_order_index for c in chunks]
        assert indices == sorted(indices), "Reading order should be monotonically increasing"

    def test_neighbor_links(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        _, chunks = parser.parse(sample_pdf_path)

        # At least some chunks should have neighbors
        chunks_with_neighbors = [c for c in chunks if len(c.neighbors) > 0]
        assert len(chunks_with_neighbors) > 0

    def test_deterministic_ids(self, sample_pdf_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        _, chunks1 = parser.parse(sample_pdf_path)
        _, chunks2 = parser.parse(sample_pdf_path)

        ids1 = [c.id for c in chunks1]
        ids2 = [c.id for c in chunks2]
        assert ids1 == ids2, "Same file should produce identical chunk IDs"

    def test_max_pages_config(self, sample_pdf_path: Path):
        from multimodal_rag.config import IngestConfig
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        config = IngestConfig(max_pages=1)
        parser = PDFParser(config)
        _, chunks = parser.parse(sample_pdf_path)

        assert all(c.page_number == 1 for c in chunks)

    def test_can_parse(self, sample_pdf_path: Path, tmp_path: Path):
        from multimodal_rag.ingest.parsers.pdf_parser import PDFParser

        parser = PDFParser()
        assert parser.can_parse(sample_pdf_path)
        assert not parser.can_parse(tmp_path / "test.txt")


class TestImageParser:
    def test_parse_png(self, sample_image_path: Path):
        from multimodal_rag.ingest.parsers.image_parser import ImageParser

        parser = ImageParser()
        doc, chunks = parser.parse(sample_image_path)

        assert doc.file_type == "png"
        assert len(chunks) == 1
        assert chunks[0].modality == Modality.IMAGE
        assert chunks[0].content_bytes is not None
        assert chunks[0].bbox is not None
        assert chunks[0].bbox.x1 == 400
        assert chunks[0].bbox.y1 == 300


class TestHTMLParser:
    def test_parse_html(self, sample_html_path: Path):
        from multimodal_rag.ingest.parsers.html_parser import HTMLParser

        parser = HTMLParser()
        doc, chunks = parser.parse(sample_html_path)

        assert doc.title == "Test Document"
        assert len(chunks) > 0
        assert all(c.modality == Modality.TEXT for c in chunks)

        # Check heading hierarchy is preserved
        texts = [c.content_text for c in chunks]
        assert any("Introduction" in t for t in texts)
        assert any("multimodal" in t.lower() for t in texts)

    def test_heading_paths(self, sample_html_path: Path):
        from multimodal_rag.ingest.parsers.html_parser import HTMLParser

        parser = HTMLParser()
        _, chunks = parser.parse(sample_html_path)

        # Chunks after headings should have heading paths
        chunks_with_headings = [c for c in chunks if c.parent_heading_path]
        assert len(chunks_with_headings) > 0
