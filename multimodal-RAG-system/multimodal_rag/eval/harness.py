"""Evaluation harness — runs benchmarks and collects metrics.

Usage::

    harness = EvalHarness(retriever, reranker, answerer, dataset)
    result = harness.run()
    result.report()
    result.save_results("eval_results.json")
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from multimodal_rag.eval.datasets import EvalSample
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
from multimodal_rag.schemas import Answer, Chunk, Query


@dataclass
class SampleResult:
    """Result for a single evaluation sample."""

    question: str
    expected_answer: str
    generated_answer: str
    is_grounded: bool
    confidence: float
    num_citations: int
    latency_ms: float
    faithfulness: float
    relevance: float
    recall_5: float
    recall_10: float
    precision_5: float
    mrr_score: float
    ndcg_10: float
    citation_cov: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    """Aggregated evaluation results."""

    sample_results: list[SampleResult]
    total_samples: int = 0
    total_latency_ms: float = 0.0

    # Aggregate metrics
    avg_faithfulness: float = 0.0
    avg_relevance: float = 0.0
    avg_recall_5: float = 0.0
    avg_recall_10: float = 0.0
    avg_precision_5: float = 0.0
    avg_mrr: float = 0.0
    avg_ndcg_10: float = 0.0
    avg_citation_coverage: float = 0.0
    avg_confidence: float = 0.0
    avg_latency_ms: float = 0.0
    grounding_rate_pct: float = 0.0

    def compute_aggregates(self) -> None:
        """Compute aggregate metrics from sample results."""
        n = len(self.sample_results)
        if n == 0:
            return

        self.total_samples = n
        self.avg_faithfulness = _mean([s.faithfulness for s in self.sample_results])
        self.avg_relevance = _mean([s.relevance for s in self.sample_results])
        self.avg_recall_5 = _mean([s.recall_5 for s in self.sample_results])
        self.avg_recall_10 = _mean([s.recall_10 for s in self.sample_results])
        self.avg_precision_5 = _mean([s.precision_5 for s in self.sample_results])
        self.avg_mrr = _mean([s.mrr_score for s in self.sample_results])
        self.avg_ndcg_10 = _mean([s.ndcg_10 for s in self.sample_results])
        self.avg_citation_coverage = _mean([s.citation_cov for s in self.sample_results])
        self.avg_confidence = _mean([s.confidence for s in self.sample_results])
        self.avg_latency_ms = _mean([s.latency_ms for s in self.sample_results])
        self.total_latency_ms = sum(s.latency_ms for s in self.sample_results)
        self.grounding_rate_pct = (
            sum(1 for s in self.sample_results if s.is_grounded) / n * 100
        )

    def report(self) -> str:
        """Print a formatted report of evaluation results."""
        lines = [
            "",
            "=" * 60,
            "  EVALUATION RESULTS",
            "=" * 60,
            f"  Samples evaluated    : {self.total_samples}",
            f"  Total latency        : {self.total_latency_ms:.0f} ms",
            f"  Avg latency/query    : {self.avg_latency_ms:.0f} ms",
            "",
            "  --- Retrieval Metrics ---",
            f"  Recall@5             : {self.avg_recall_5:.4f}",
            f"  Recall@10            : {self.avg_recall_10:.4f}",
            f"  Precision@5          : {self.avg_precision_5:.4f}",
            f"  MRR                  : {self.avg_mrr:.4f}",
            f"  NDCG@10              : {self.avg_ndcg_10:.4f}",
            "",
            "  --- Generation Metrics ---",
            f"  Faithfulness         : {self.avg_faithfulness:.4f}",
            f"  Answer Relevance     : {self.avg_relevance:.4f}",
            f"  Citation Coverage    : {self.avg_citation_coverage:.4f}",
            f"  Avg Confidence       : {self.avg_confidence:.4f}",
            f"  Grounding Rate       : {self.grounding_rate_pct:.1f}%",
            "=" * 60,
            "",
        ]
        report_str = "\n".join(lines)
        print(report_str)
        return report_str

    def save_results(self, path: str | Path) -> None:
        """Save results to a JSON file."""
        data = {
            "summary": {
                "total_samples": self.total_samples,
                "total_latency_ms": self.total_latency_ms,
                "avg_latency_ms": self.avg_latency_ms,
                "avg_faithfulness": self.avg_faithfulness,
                "avg_relevance": self.avg_relevance,
                "avg_recall_5": self.avg_recall_5,
                "avg_recall_10": self.avg_recall_10,
                "avg_precision_5": self.avg_precision_5,
                "avg_mrr": self.avg_mrr,
                "avg_ndcg_10": self.avg_ndcg_10,
                "avg_citation_coverage": self.avg_citation_coverage,
                "avg_confidence": self.avg_confidence,
                "grounding_rate_pct": self.grounding_rate_pct,
            },
            "samples": [
                {
                    "question": s.question,
                    "expected_answer": s.expected_answer,
                    "generated_answer": s.generated_answer,
                    "is_grounded": s.is_grounded,
                    "confidence": s.confidence,
                    "num_citations": s.num_citations,
                    "latency_ms": s.latency_ms,
                    "faithfulness": s.faithfulness,
                    "relevance": s.relevance,
                    "recall_5": s.recall_5,
                    "recall_10": s.recall_10,
                    "precision_5": s.precision_5,
                    "mrr": s.mrr_score,
                    "ndcg_10": s.ndcg_10,
                    "citation_coverage": s.citation_cov,
                    "metadata": s.metadata,
                }
                for s in self.sample_results
            ],
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


class EvalHarness:
    """Benchmark runner: processes eval samples through the full RAG pipeline.

    Args:
        retrieve_fn: Callable that takes a query string and returns
                     list[(Chunk, float)] ranked results.
        answer_fn: Optional callable that takes (query_str, chunks) and returns
                   an Answer object. If None, only retrieval metrics are computed.
        relevant_ids_fn: Optional callable that takes an EvalSample and returns
                         the list of known-relevant chunk IDs (for recall/precision).
    """

    def __init__(
        self,
        retrieve_fn: Any,
        answer_fn: Any | None = None,
        relevant_ids_fn: Any | None = None,
    ) -> None:
        self.retrieve_fn = retrieve_fn
        self.answer_fn = answer_fn
        self.relevant_ids_fn = relevant_ids_fn

    def run(self, samples: list[EvalSample], top_k: int = 10) -> EvalResult:
        """Run all samples through the pipeline and compute metrics."""
        sample_results: list[SampleResult] = []

        for i, sample in enumerate(samples):
            t0 = time.perf_counter()

            # Retrieve
            results = self.retrieve_fn(sample.question)
            retrieved_ids = [c.id for c, _ in results]
            retrieved_chunks = [c for c, _ in results]

            # Get relevant IDs if available
            relevant_ids: list[str] = []
            if self.relevant_ids_fn:
                relevant_ids = self.relevant_ids_fn(sample)
            elif sample.metadata.get("relevant_chunk_ids"):
                relevant_ids = sample.metadata["relevant_chunk_ids"]

            # Generate answer if answer_fn provided
            generated_answer = ""
            answer_obj: Answer | None = None
            if self.answer_fn:
                answer_obj = self.answer_fn(sample.question, retrieved_chunks)
                generated_answer = answer_obj.text

            latency = (time.perf_counter() - t0) * 1000

            # Compute retrieval metrics
            r5 = recall_at_k(relevant_ids, retrieved_ids, 5) if relevant_ids else 0.0
            r10 = recall_at_k(relevant_ids, retrieved_ids, 10) if relevant_ids else 0.0
            p5 = precision_at_k(relevant_ids, retrieved_ids, 5) if relevant_ids else 0.0
            mrr_val = mrr(relevant_ids, retrieved_ids) if relevant_ids else 0.0
            ndcg_val = ndcg_at_k(relevant_ids, retrieved_ids, 10) if relevant_ids else 0.0

            # Compute generation metrics
            faith = faithfulness_score(generated_answer, retrieved_chunks) if generated_answer else 0.0
            rel = answer_relevance(sample.question, generated_answer) if generated_answer else 0.0
            cit_cov = citation_coverage(answer_obj) if answer_obj else 0.0

            sample_results.append(
                SampleResult(
                    question=sample.question,
                    expected_answer=sample.expected_answer,
                    generated_answer=generated_answer,
                    is_grounded=answer_obj.is_grounded if answer_obj else False,
                    confidence=answer_obj.confidence if answer_obj else 0.0,
                    num_citations=answer_obj.num_citations if answer_obj else 0,
                    latency_ms=latency,
                    faithfulness=faith,
                    relevance=rel,
                    recall_5=r5,
                    recall_10=r10,
                    precision_5=p5,
                    mrr_score=mrr_val,
                    ndcg_10=ndcg_val,
                    citation_cov=cit_cov,
                    metadata=sample.metadata,
                )
            )

        result = EvalResult(sample_results=sample_results)
        result.compute_aggregates()
        return result


def _mean(values: list[float]) -> float:
    """Safe mean that returns 0.0 for empty lists."""
    if not values:
        return 0.0
    return sum(values) / len(values)
