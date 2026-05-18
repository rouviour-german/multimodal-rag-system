"""Tests for evaluation metrics, datasets, and harness."""

import json
import tempfile
from pathlib import Path

import pytest

from multimodal_rag.eval.datasets import (
    DocVQADataset,
    EvalSample,
    InternalDataset,
    MMLongBenchDataset,
)
from multimodal_rag.eval.harness import EvalHarness, EvalResult
from multimodal_rag.eval.metrics import (
    answer_relevance,
    citation_coverage,
    faithfulness_score,
    grounding_rate,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from multimodal_rag.schemas import Answer, BBox, Chunk, Citation, Claim, Modality


# ---- Retrieval Metrics ----

class TestRecallAtK:
    def test_perfect_recall(self):
        assert recall_at_k(["a", "b"], ["a", "b", "c"], k=3) == 1.0

    def test_partial_recall(self):
        assert recall_at_k(["a", "b", "c"], ["a", "d", "e"], k=3) == pytest.approx(1 / 3)

    def test_zero_recall(self):
        assert recall_at_k(["a", "b"], ["c", "d"], k=2) == 0.0

    def test_empty_relevant(self):
        assert recall_at_k([], ["a", "b"], k=2) == 0.0

    def test_k_limits(self):
        assert recall_at_k(["c"], ["a", "b", "c"], k=2) == 0.0
        assert recall_at_k(["c"], ["a", "b", "c"], k=3) == 1.0


class TestPrecisionAtK:
    def test_perfect_precision(self):
        assert precision_at_k(["a", "b"], ["a", "b"], k=2) == 1.0

    def test_half_precision(self):
        assert precision_at_k(["a"], ["a", "b"], k=2) == 0.5

    def test_zero_k(self):
        assert precision_at_k(["a"], ["a"], k=0) == 0.0


class TestMRR:
    def test_first_position(self):
        assert mrr(["a"], ["a", "b", "c"]) == 1.0

    def test_second_position(self):
        assert mrr(["b"], ["a", "b", "c"]) == 0.5

    def test_not_found(self):
        assert mrr(["x"], ["a", "b", "c"]) == 0.0


class TestNDCG:
    def test_perfect_ranking(self):
        assert ndcg_at_k(["a", "b"], ["a", "b", "c"], k=3) == 1.0

    def test_zero_k(self):
        assert ndcg_at_k(["a"], ["a"], k=0) == 0.0

    def test_empty_relevant(self):
        assert ndcg_at_k([], ["a"], k=3) == 0.0

    def test_imperfect_ranking(self):
        # b is relevant but appears at position 2, not 1
        score = ndcg_at_k(["b"], ["a", "b", "c"], k=3)
        assert 0 < score < 1.0


# ---- Generation Metrics ----

class TestFaithfulness:
    def test_fully_supported(self):
        chunks = [
            Chunk(document_id="d1", document_path="/t.pdf", modality=Modality.TEXT,
                  content_text="Revenue grew 15 percent to 4.2 billion dollars", page_number=1),
        ]
        score = faithfulness_score("Revenue grew 15 percent to 4.2 billion dollars.", chunks)
        assert score > 0.5

    def test_unsupported(self):
        chunks = [
            Chunk(document_id="d1", document_path="/t.pdf", modality=Modality.TEXT,
                  content_text="The weather was sunny", page_number=1),
        ]
        score = faithfulness_score("Revenue grew 15 percent year over year.", chunks)
        assert score < 0.5

    def test_empty_answer(self):
        assert faithfulness_score("", []) == 0.0


class TestAnswerRelevance:
    def test_identical(self):
        score = answer_relevance("revenue growth", "revenue growth")
        assert score == 1.0

    def test_partial_overlap(self):
        score = answer_relevance("revenue growth", "revenue increased significantly")
        assert 0 < score < 1.0

    def test_no_overlap(self):
        score = answer_relevance("apple banana", "cat dog")
        assert score == 0.0


class TestCitationCoverage:
    def test_all_cited(self):
        citation = Citation(chunk_id="c1", document_id="d1", document_path="/t.pdf",
                            page_number=1, modality=Modality.TEXT, excerpt="test",
                            confidence=0.9)
        answer = Answer(query="q", text="a",
                        claims=[Claim(text="claim 1", citation=citation)],
                        citations=[citation], retrieved_chunks=[],
                        is_grounded=True, confidence=0.9)
        assert citation_coverage(answer) == 1.0

    def test_none_cited(self):
        answer = Answer(query="q", text="a",
                        claims=[Claim(text="claim 1")],
                        citations=[], retrieved_chunks=[],
                        is_grounded=False, confidence=0.0)
        assert citation_coverage(answer) == 0.0

    def test_no_claims(self):
        answer = Answer(query="q", text="a", claims=[], citations=[],
                        retrieved_chunks=[], is_grounded=True, confidence=1.0)
        assert citation_coverage(answer) == 1.0


class TestGroundingRate:
    def test_all_grounded(self):
        answers = [
            Answer(query="q", text="a", claims=[], citations=[],
                   retrieved_chunks=[], is_grounded=True, confidence=0.9),
            Answer(query="q", text="a", claims=[], citations=[],
                   retrieved_chunks=[], is_grounded=True, confidence=0.8),
        ]
        assert grounding_rate(answers) == 1.0

    def test_half_grounded(self):
        answers = [
            Answer(query="q", text="a", claims=[], citations=[],
                   retrieved_chunks=[], is_grounded=True, confidence=0.9),
            Answer(query="q", text="a", claims=[], citations=[],
                   retrieved_chunks=[], is_grounded=False, confidence=0.3),
        ]
        assert grounding_rate(answers) == 0.5

    def test_empty(self):
        assert grounding_rate([]) == 0.0


# ---- Dataset Loaders ----

class TestInternalDataset:
    def test_load_valid(self, tmp_path):
        data = [
            {"question": "What is X?", "expected_answer": "X is Y",
             "document_path": "/doc.pdf", "relevant_chunk_ids": ["c1"]},
        ]
        p = tmp_path / "eval.json"
        p.write_text(json.dumps(data))

        ds = InternalDataset(p)
        samples = ds.load()
        assert len(samples) == 1
        assert samples[0].question == "What is X?"
        assert samples[0].expected_answer == "X is Y"
        assert samples[0].metadata["relevant_chunk_ids"] == ["c1"]

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            InternalDataset("/nonexistent.json").load()


class TestDocVQADataset:
    def test_load(self, tmp_path):
        (tmp_path / "images").mkdir()
        data = [
            {"question": "What date?", "answers": ["Jan 1"], "image": "img1.png"},
        ]
        (tmp_path / "val.json").write_text(json.dumps(data))

        ds = DocVQADataset(tmp_path, split="val")
        samples = ds.load()
        assert len(samples) == 1
        assert samples[0].expected_answer == "Jan 1"


class TestMMLongBenchDataset:
    def test_load(self, tmp_path):
        (tmp_path / "documents" / "doc1").mkdir(parents=True)
        data = [
            {"question": "What?", "answer": "That", "document": "doc1", "page": 3},
        ]
        (tmp_path / "questions.json").write_text(json.dumps(data))

        ds = MMLongBenchDataset(tmp_path)
        samples = ds.load()
        assert len(samples) == 1
        assert samples[0].metadata["page"] == 3


# ---- Harness ----

class TestEvalHarness:
    def test_run_retrieval_only(self):
        """Test harness with retrieval only (no answer generation)."""
        chunks = [
            Chunk(document_id="d1", document_path="/t.pdf", modality=Modality.TEXT,
                  content_text="Revenue grew 15%", page_number=1),
        ]
        chunks[0].compute_id()

        def mock_retrieve(query_text):
            return [(chunks[0], 0.9)]

        harness = EvalHarness(retrieve_fn=mock_retrieve)
        samples = [
            EvalSample(question="Revenue?", expected_answer="15%",
                       document_path="/t.pdf",
                       metadata={"relevant_chunk_ids": [chunks[0].id]}),
        ]

        result = harness.run(samples)
        assert result.total_samples == 1
        assert result.avg_recall_5 == 1.0
        assert result.avg_mrr == 1.0

    def test_result_report(self):
        result = EvalResult(sample_results=[])
        result.compute_aggregates()
        report = result.report()
        assert "EVALUATION RESULTS" in report

    def test_save_results(self, tmp_path):
        result = EvalResult(sample_results=[])
        result.compute_aggregates()
        path = tmp_path / "results.json"
        result.save_results(path)
        assert path.exists()
        data = json.loads(path.read_text())
        assert "summary" in data
        assert "samples" in data
