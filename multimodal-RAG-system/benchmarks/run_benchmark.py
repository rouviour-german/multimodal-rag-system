"""Benchmark runner — execute evaluation against supported datasets.

Usage:
    python benchmarks/run_benchmark.py --dataset internal --data-path eval_data.json
    python benchmarks/run_benchmark.py --dataset docvqa --data-path /path/to/docvqa/
    python benchmarks/run_benchmark.py --dataset mmlongbench --data-path /path/to/mmlb/

Results are saved to benchmarks/results/<dataset>_<timestamp>.json
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from multimodal_rag.config import IngestConfig, RetrievalConfig
from multimodal_rag.eval.datasets import (
    DocVQADataset,
    InternalDataset,
    MMLongBenchDataset,
)
from multimodal_rag.eval.harness import EvalHarness
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Query


def main():
    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmarks")
    parser.add_argument("--dataset", choices=["internal", "docvqa", "mmlongbench"],
                        default="internal", help="Dataset format")
    parser.add_argument("--data-path", required=True, help="Path to dataset")
    parser.add_argument("--top-k", type=int, default=10, help="Retrieval top-k")
    parser.add_argument("--output-dir", default="benchmarks/results",
                        help="Output directory for results")
    args = parser.parse_args()

    # Load dataset
    if args.dataset == "internal":
        dataset = InternalDataset(args.data_path)
    elif args.dataset == "docvqa":
        dataset = DocVQADataset(args.data_path)
    elif args.dataset == "mmlongbench":
        dataset = MMLongBenchDataset(args.data_path)

    samples = dataset.load()
    print(f"Loaded {len(samples)} samples from {args.dataset}")

    # Build lightweight retriever (mock embedders for benchmarking without GPU)
    from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder

    text_emb = MockTextEmbedder(dim=64)
    vis_emb = MockVisualEmbedder(dim=64)
    store = MemoryStore()
    bm25 = BM25Index()
    pipeline = IngestPipeline(config=IngestConfig(chunk_size=256))

    # Ingest all unique documents
    doc_paths = {s.document_path for s in samples if s.document_path}
    for doc_path in doc_paths:
        if Path(doc_path).exists():
            _, chunks = pipeline.ingest(Path(doc_path))
            for c in chunks:
                c.compute_id()
            text_emb.embed_chunks(chunks)
            vis_emb.embed_chunks(chunks)
            store.upsert(chunks)
            bm25.add(chunks)

    retriever = HybridRetriever(
        store=store, text_embedder=text_emb,
        visual_embedder=vis_emb, bm25_index=bm25,
    )

    def retrieve_fn(query_text: str):
        return retriever.retrieve(Query(text=query_text, top_k=args.top_k))

    # Run evaluation
    harness = EvalHarness(retrieve_fn=retrieve_fn)
    result = harness.run(samples, top_k=args.top_k)
    result.report()

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"{args.dataset}_{timestamp}.json"
    result.save_results(output_path)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
