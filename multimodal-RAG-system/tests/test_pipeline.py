"""Tests for the ingestion pipeline end-to-end."""

from pathlib import Path

import pytest

from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.schemas import Modality


class TestIngestPipeline:
    def test_ingest_pdf(self, sample_pdf_path: Path):
        pipeline = IngestPipeline()
        doc, chunks = pipeline.ingest(sample_pdf_path)

        assert doc.id
        assert doc.num_pages == 3
        assert len(chunks) > 0

        # Should have both text and image chunks
        modalities = {c.modality for c in chunks}
        assert Modality.TEXT in modalities
        assert Modality.IMAGE in modalities

        # Every chunk must have an ID
        for chunk in chunks:
            assert chunk.id, f"Chunk missing ID: {chunk.content_text[:50]}"

        # Every chunk must have a document_id
        for chunk in chunks:
            assert chunk.document_id == doc.id

    def test_ingest_image(self, sample_image_path: Path):
        pipeline = IngestPipeline()
        doc, chunks = pipeline.ingest(sample_image_path)

        assert doc.file_type == "png"
        assert len(chunks) == 1
        assert chunks[0].modality == Modality.IMAGE

    def test_ingest_html(self, sample_html_path: Path):
        pipeline = IngestPipeline()
        doc, chunks = pipeline.ingest(sample_html_path)

        assert doc.title == "Test Document"
        assert len(chunks) > 0
        assert all(c.modality == Modality.TEXT for c in chunks)

    def test_ingest_nonexistent_file(self):
        pipeline = IngestPipeline()
        with pytest.raises(FileNotFoundError):
            pipeline.ingest("/nonexistent/file.pdf")

    def test_ingest_unsupported_format(self, tmp_path: Path):
        unsupported = tmp_path / "test.xyz"
        unsupported.write_text("content")
        pipeline = IngestPipeline()
        with pytest.raises(ValueError, match="No parser"):
            pipeline.ingest(unsupported)

    def test_ingest_directory(self, sample_pdf_path: Path, sample_image_path: Path, tmp_path: Path):
        # Copy files to a common directory
        import shutil
        pdf_dest = tmp_path / "docs" / "report.pdf"
        img_dest = tmp_path / "docs" / "chart.png"
        pdf_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(sample_pdf_path, pdf_dest)
        shutil.copy(sample_image_path, img_dest)

        pipeline = IngestPipeline()
        results = pipeline.ingest_directory(tmp_path / "docs")

        assert len(results) == 2
        file_types = {doc.file_type for doc, _ in results}
        assert "pdf" in file_types
        assert "png" in file_types

    def test_deterministic_ingestion(self, sample_pdf_path: Path):
        """Same file ingested twice should produce identical chunk IDs."""
        pipeline = IngestPipeline()
        _, chunks1 = pipeline.ingest(sample_pdf_path)
        _, chunks2 = pipeline.ingest(sample_pdf_path)

        ids1 = [c.id for c in chunks1]
        ids2 = [c.id for c in chunks2]
        assert ids1 == ids2
