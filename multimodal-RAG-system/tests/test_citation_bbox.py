"""Tests for citation bounding box highlighting."""

import io
from pathlib import Path

import pytest

from multimodal_rag.generate.highlight import render_highlighted_page, render_citation_highlight
from multimodal_rag.schemas import BBox, Citation, Modality


FIXTURE_PDF = Path(__file__).parent / "fixtures" / "sample_report.pdf"


@pytest.mark.skipif(not FIXTURE_PDF.exists(), reason="fixture PDF not available")
class TestHighlightRendering:
    def test_render_returns_png_bytes(self):
        bbox = BBox(x0=50, y0=50, x1=400, y1=200)
        result = render_highlighted_page(
            document_path=str(FIXTURE_PDF),
            page_number=1,
            bboxes=[bbox],
            dpi=72,
        )
        assert isinstance(result, bytes)
        assert result[:8] == b"\x89PNG\r\n\x1a\n"

    def test_render_multiple_bboxes(self):
        bboxes = [
            BBox(x0=50, y0=50, x1=200, y1=100),
            BBox(x0=300, y0=300, x1=500, y1=400),
        ]
        result = render_highlighted_page(
            document_path=str(FIXTURE_PDF),
            page_number=1,
            bboxes=bboxes,
            dpi=72,
        )
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_invalid_page_raises(self):
        with pytest.raises(ValueError, match="out of range"):
            render_highlighted_page(
                document_path=str(FIXTURE_PDF),
                page_number=9999,
                bboxes=[BBox(x0=0, y0=0, x1=100, y1=100)],
            )

    def test_render_citation(self):
        citation = Citation(
            chunk_id="abc123",
            document_id="doc1",
            document_path=str(FIXTURE_PDF),
            page_number=1,
            bbox=BBox(x0=50, y0=100, x1=400, y1=200),
            modality=Modality.TEXT,
            excerpt="Revenue grew 15%",
        )
        result = render_citation_highlight(citation, dpi=72)
        assert result is not None
        assert result[:8] == b"\x89PNG\r\n\x1a\n"

    def test_citation_without_bbox(self):
        citation = Citation(
            chunk_id="abc123",
            document_id="doc1",
            document_path=str(FIXTURE_PDF),
            page_number=1,
            bbox=None,
            modality=Modality.TEXT,
            excerpt="No bbox",
        )
        result = render_citation_highlight(citation)
        assert result is None

    def test_citation_missing_document(self):
        citation = Citation(
            chunk_id="abc123",
            document_id="doc1",
            document_path="/nonexistent/path.pdf",
            page_number=1,
            bbox=BBox(x0=0, y0=0, x1=100, y1=100),
            modality=Modality.TEXT,
            excerpt="Test",
        )
        result = render_citation_highlight(citation)
        assert result is None


class TestHighlightRenderingUnit:
    """Unit tests that don't require a fixture PDF."""

    def test_render_citation_no_path(self):
        citation = Citation(
            chunk_id="abc",
            document_id="d",
            document_path="",
            page_number=1,
            bbox=BBox(x0=0, y0=0, x1=100, y1=100),
            modality=Modality.TEXT,
        )
        result = render_citation_highlight(citation)
        assert result is None
