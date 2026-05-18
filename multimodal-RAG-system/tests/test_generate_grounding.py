"""Tests for generation, grounding verification, citation extraction, and prompt building."""

import base64

import pytest

from multimodal_rag.config import GenerationConfig
from multimodal_rag.generate.citation import (
    extract_citations_from_text,
    extract_claims_with_citations,
    strip_uncited_claims,
)
from multimodal_rag.generate.grounding import GroundingVerifier
from multimodal_rag.generate.prompt_builder import (
    build_anthropic_messages,
    build_messages,
    _detect_mime_type,
)
from multimodal_rag.generate.vlm_answerer import MockVLMAnswerer
from multimodal_rag.schemas import BBox, Chunk, Citation, Modality, Query


def _make_chunk(
    text: str,
    modality: Modality = Modality.TEXT,
    page: int = 1,
    image_bytes: bytes | None = None,
) -> Chunk:
    chunk = Chunk(
        document_id="doc1",
        document_path="/test.pdf",
        document_title="Test Doc",
        modality=modality,
        content_text=text,
        content_bytes=image_bytes,
        page_number=page,
        bbox=BBox(x0=10, y0=20, x1=300, y1=100),
    )
    chunk.compute_id()
    return chunk


class TestCitationExtraction:
    def test_extract_citations(self):
        c1 = _make_chunk("Revenue grew 15%")
        c2 = _make_chunk("Margins expanded")
        chunk_map = {c1.id: c1, c2.id: c2}

        text = f"Revenue was strong [{c1.id}]. Margins also improved [{c2.id}]."
        citations = extract_citations_from_text(text, chunk_map)

        assert len(citations) == 2
        assert citations[0].chunk_id == c1.id
        assert citations[1].chunk_id == c2.id

    def test_deduplicates_citations(self):
        c1 = _make_chunk("Revenue grew 15%")
        chunk_map = {c1.id: c1}

        text = f"Revenue was 15% [{c1.id}]. That 15% growth [{c1.id}] was impressive."
        citations = extract_citations_from_text(text, chunk_map)

        assert len(citations) == 1

    def test_ignores_unknown_ids(self):
        chunk_map: dict[str, Chunk] = {}
        text = "Some claim [aaaa111122223333]."
        citations = extract_citations_from_text(text, chunk_map)
        assert len(citations) == 0

    def test_citation_has_full_provenance(self):
        c = _make_chunk("Revenue data", page=5)
        chunk_map = {c.id: c}

        text = f"Revenue was good [{c.id}]."
        citations = extract_citations_from_text(text, chunk_map)

        assert len(citations) == 1
        assert citations[0].page_number == 5
        assert citations[0].document_id == "doc1"
        assert citations[0].document_path == "/test.pdf"
        assert citations[0].bbox is not None
        assert citations[0].modality == Modality.TEXT


class TestClaimsExtraction:
    def test_extract_claims(self):
        c1 = _make_chunk("Revenue grew 15%")
        chunk_map = {c1.id: c1}

        text = f"Revenue grew 15% [{c1.id}]. This was driven by cloud services."
        claims = extract_claims_with_citations(text, chunk_map)

        assert len(claims) == 2
        # First claim has citation
        assert len(claims[0][1]) == 1
        # Second claim has no citation
        assert len(claims[1][1]) == 0

    def test_empty_text(self):
        claims = extract_claims_with_citations("", {})
        assert claims == []


class TestStripUncitedClaims:
    def test_keeps_cited_sentences(self):
        c = _make_chunk("data")
        chunk_map = {c.id: c}

        text = f"Revenue grew [{c.id}]. Uncited claim here."
        result = strip_uncited_claims(text, chunk_map)
        assert f"[{c.id}]" in result
        assert "Uncited claim here" not in result

    def test_keeps_meta_commentary(self):
        text = "Based on the provided documents, here is a summary. Uncited claim."
        result = strip_uncited_claims(text, {})
        assert "Based on the provided documents" in result
        assert "Uncited claim" not in result

    def test_keeps_i_cannot(self):
        text = "I cannot determine this from the provided documents."
        result = strip_uncited_claims(text, {})
        assert "I cannot" in result


class TestGroundingVerifier:
    def test_fully_grounded_answer(self):
        c1 = _make_chunk("Revenue grew 15%")
        c2 = _make_chunk("Margins at 28%")

        raw = f"Revenue grew 15% [{c1.id}]. Margins were 28% [{c2.id}]."
        query = Query(text="What was revenue and margin?")

        verifier = GroundingVerifier()
        answer = verifier.verify_and_build_answer(raw, query, [c1, c2])

        assert answer.confidence == 1.0
        assert len(answer.citations) == 2
        assert answer.text  # Should have content

    def test_below_threshold_returns_idk(self):
        c1 = _make_chunk("Revenue data")
        config = GenerationConfig(grounding_threshold=0.8)

        # Only 1 of 3 claims is cited
        raw = f"Revenue was strong [{c1.id}]. Margins expanded. Cloud grew rapidly."
        query = Query(text="What happened?")

        verifier = GroundingVerifier(config)
        answer = verifier.verify_and_build_answer(raw, query, [c1])

        assert "I don't know" in answer.text
        assert answer.confidence < 0.8

    def test_zero_threshold_allows_anything(self):
        config = GenerationConfig(grounding_threshold=0.0)
        c1 = _make_chunk("Data")

        raw = "Uncited claim 1. Uncited claim 2."
        query = Query(text="What?")

        verifier = GroundingVerifier(config)
        answer = verifier.verify_and_build_answer(raw, query, [c1])

        # With 0 threshold, even empty grounded text passes
        assert answer.confidence == 0.0

    def test_empty_answer(self):
        query = Query(text="What?")
        verifier = GroundingVerifier()
        answer = verifier.verify_and_build_answer("", query, [])

        assert answer.confidence == 0.0


class TestPromptBuilder:
    def test_build_messages_text_only(self):
        chunks = [_make_chunk("Revenue grew 15%", page=1)]
        query = Query(text="What was the revenue?")

        messages = build_messages(query, chunks)

        assert len(messages) == 2  # system + user
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        # User message should contain text content blocks
        content = messages[1]["content"]
        assert any("Revenue grew 15%" in str(block) for block in content)

    def test_build_messages_with_images(self):
        # Create a minimal PNG (1x1 pixel)
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        chunks = [
            _make_chunk("Chart description", modality=Modality.IMAGE, image_bytes=png_bytes),
        ]
        query = Query(text="What does the chart show?")

        messages = build_messages(query, chunks)
        content = messages[1]["content"]

        # Should contain both text and image blocks
        types = [block["type"] for block in content]
        assert "text" in types
        assert "image_url" in types

    def test_image_limit_respected(self):
        config = GenerationConfig(max_images_per_query=1)
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        chunks = [
            _make_chunk(f"Image {i}", modality=Modality.IMAGE, image_bytes=png)
            for i in range(5)
        ]
        query = Query(text="Show images")

        messages = build_messages(query, chunks, config)
        content = messages[1]["content"]

        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1

    def test_anthropic_format(self):
        chunks = [_make_chunk("Data point")]
        query = Query(text="What is this?")

        system, messages = build_anthropic_messages(query, chunks)

        assert isinstance(system, str)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"

    def test_anthropic_with_image(self):
        png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
        chunks = [_make_chunk("Chart", modality=Modality.CHART, image_bytes=png)]
        query = Query(text="Describe chart")

        system, messages = build_anthropic_messages(query, chunks)
        content = messages[0]["content"]

        types = [b["type"] for b in content]
        assert "image" in types  # Anthropic uses "image" not "image_url"


class TestMimeDetection:
    def test_png(self):
        assert _detect_mime_type(b"\x89PNG\r\n\x1a\n") == "image/png"

    def test_jpeg(self):
        assert _detect_mime_type(b"\xff\xd8\xff\xe0") == "image/jpeg"

    def test_gif(self):
        assert _detect_mime_type(b"GIF89a") == "image/gif"

    def test_unknown_defaults_png(self):
        assert _detect_mime_type(b"\x00\x00\x00") == "image/png"


class TestMockVLMAnswerer:
    def test_generates_grounded_answer(self):
        answerer = MockVLMAnswerer()
        chunks = [
            _make_chunk("Revenue grew 15%"),
            _make_chunk("Margins expanded"),
        ]
        query = Query(text="What happened?")

        answer = answerer.answer(query, chunks)

        assert answer.text
        assert answer.confidence > 0
        assert len(answer.citations) > 0
        assert answer.query == query.text

    def test_empty_chunks_returns_idk(self):
        answerer = MockVLMAnswerer()
        query = Query(text="Anything?")
        answer = answerer.answer(query, [])

        assert "I don't know" in answer.text
        assert answer.confidence == 0.0
        assert answer.citations == []

    def test_answer_has_chunk_references(self):
        c1 = _make_chunk("Revenue 15%")
        answerer = MockVLMAnswerer()
        query = Query(text="Revenue?")

        answer = answerer.answer(query, [c1])

        # The mock should cite the chunk
        assert any(c.chunk_id == c1.id for c in answer.citations)
