"""Tests for core schemas."""

from multimodal_rag.schemas import (
    Answer,
    BBox,
    Chunk,
    Citation,
    Claim,
    Document,
    Modality,
    Query,
    TableData,
)


class TestBBox:
    def test_properties(self):
        bbox = BBox(x0=10, y0=20, x1=110, y1=70)
        assert bbox.width == 100
        assert bbox.height == 50
        assert bbox.area == 5000

    def test_frozen(self):
        bbox = BBox(x0=0, y0=0, x1=100, y1=100)
        try:
            bbox.x0 = 50  # type: ignore
            assert False, "Should have raised"
        except Exception:
            pass


class TestChunk:
    def test_compute_id_deterministic(self):
        c1 = Chunk(
            document_id="doc1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="Hello world",
            page_number=1,
        )
        c2 = Chunk(
            document_id="doc1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="Hello world",
            page_number=1,
        )
        assert c1.compute_id() == c2.compute_id()

    def test_different_content_different_id(self):
        c1 = Chunk(
            document_id="doc1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="Hello",
            page_number=1,
        )
        c2 = Chunk(
            document_id="doc1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="World",
            page_number=1,
        )
        c1.compute_id()
        c2.compute_id()
        assert c1.id != c2.id

    def test_is_visual(self):
        assert Chunk(
            document_id="d", document_path="p", modality=Modality.IMAGE
        ).is_visual
        assert Chunk(
            document_id="d", document_path="p", modality=Modality.CHART
        ).is_visual
        assert not Chunk(
            document_id="d", document_path="p", modality=Modality.TEXT
        ).is_visual

    def test_bbox_affects_id(self):
        base = dict(
            document_id="doc1",
            document_path="/test.pdf",
            modality=Modality.TEXT,
            content_text="Same text",
            page_number=1,
        )
        c1 = Chunk(**base, bbox=BBox(x0=0, y0=0, x1=100, y1=100))
        c2 = Chunk(**base, bbox=BBox(x0=50, y0=50, x1=200, y1=200))
        c1.compute_id()
        c2.compute_id()
        assert c1.id != c2.id


class TestTableData:
    def test_to_markdown(self):
        td = TableData(
            headers=["Name", "Value"],
            rows=[["Revenue", "$4.2B"], ["Income", "$890M"]],
            num_rows=2,
            num_cols=2,
        )
        md = td.to_markdown()
        assert "| Name | Value |" in md
        assert "| Revenue | $4.2B |" in md
        assert "---" in md

    def test_empty_table(self):
        td = TableData()
        assert td.to_markdown() == ""


class TestDocument:
    def test_compute_id(self):
        doc = Document(path="/test.pdf")
        id1 = doc.compute_id(b"content1")
        doc2 = Document(path="/test.pdf")
        id2 = doc2.compute_id(b"content1")
        assert id1 == id2

        doc3 = Document(path="/test.pdf")
        id3 = doc3.compute_id(b"different content")
        assert id1 != id3


class TestQuery:
    def test_defaults(self):
        q = Query(text="What is revenue?")
        assert q.top_k == 20
        assert q.rerank_top_k == 5
        assert q.expand_neighbors is True
        assert q.grounding_threshold == 0.5


class TestAnswer:
    def test_num_citations(self):
        answer = Answer(
            query="test",
            text="answer",
            citations=[
                Citation(chunk_id="c1", document_id="d1", document_path="p1", page_number=1),
                Citation(chunk_id="c2", document_id="d1", document_path="p1", page_number=2),
            ],
        )
        assert answer.num_citations == 2

    def test_claim_grounding(self):
        claim = Claim(text="Revenue grew 15%")
        assert not claim.is_grounded

        claim_grounded = Claim(
            text="Revenue grew 15%",
            citation=Citation(
                chunk_id="c1",
                document_id="d1",
                document_path="p1",
                page_number=1,
                confidence=0.9,
            ),
        )
        assert claim_grounded.is_grounded
