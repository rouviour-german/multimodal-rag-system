"""Example: Querying arXiv Research Papers with Multimodal RAG.

Demonstrates ingesting a research paper with figures, equations,
and tables, then querying across text and visual content.

Run:
    python examples/research_papers_arxiv.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fitz

from multimodal_rag.config import IngestConfig, RetrievalConfig
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


def create_sample_paper(path: Path) -> None:
    """Create a minimal research paper PDF."""
    doc = fitz.open()

    # Abstract + intro
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (72, 72),
        "Attention Is All You Need (Simplified Demo)\n\n"
        "Abstract\n\n"
        "We propose a new simple network architecture, the Transformer, based\n"
        "solely on attention mechanisms, dispensing with recurrence and convolutions\n"
        "entirely. The dominant sequence transduction models are based on complex\n"
        "recurrent or convolutional neural networks that include an encoder and a\n"
        "decoder. The best performing models also connect the encoder and decoder\n"
        "through an attention mechanism. We propose the Transformer architecture\n"
        "that relies entirely on self-attention to compute representations.\n\n"
        "1. Introduction\n\n"
        "Recurrent neural networks, long short-term memory, and gated recurrent\n"
        "neural networks have been firmly established as state-of-the-art approaches\n"
        "in sequence modeling. The Transformer allows for significantly more\n"
        "parallelization and can reach new state of the art in translation quality.\n",
        fontsize=10,
    )

    # Methods + results table
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (72, 72),
        "2. Model Architecture\n\n"
        "The Transformer follows an encoder-decoder structure using stacked\n"
        "self-attention and point-wise, fully connected layers for both.\n\n"
        "Multi-Head Attention: MultiHead(Q,K,V) = Concat(head_1,...,head_h)W^O\n"
        "where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)\n\n"
        "Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V\n\n"
        "3. Results\n\n"
        "Table 1: BLEU scores on WMT 2014 English-to-German\n"
        "----------------------------------------------------\n"
        "Model                    BLEU    Params (M)   Training\n"
        "----------------------------------------------------\n"
        "Transformer (base)       27.3    65           12 hrs\n"
        "Transformer (big)        28.4    213          3.5 days\n"
        "ByteNet                  23.7    -            -\n"
        "ConvS2S                  25.2    -            -\n"
        "MoE                      26.0    -            -\n"
        "GNMT + RL                24.6    -            6 days\n"
        "----------------------------------------------------\n\n"
        "[Figure 2: Training loss curves comparing Transformer vs LSTM\n"
        "over 100K steps. Transformer converges 2x faster.]\n",
        fontsize=10,
    )

    doc.save(str(path))
    doc.close()
    print(f"[+] Created sample paper: {path}")


def main() -> None:
    print("=" * 60)
    print("  Multimodal RAG: Research Paper Analysis")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "transformer_paper.pdf"
        create_sample_paper(pdf_path)

        # Ingest
        pipeline = IngestPipeline(config=IngestConfig(chunk_size=256, chunk_overlap=32))
        document, chunks = pipeline.ingest(pdf_path)
        for c in chunks:
            c.compute_id()

        print(f"[+] {len(chunks)} chunks extracted")

        # Embed
        text_emb = MockTextEmbedder(dim=64)
        vis_emb = MockVisualEmbedder(dim=64)
        text_emb.embed_chunks(chunks)
        vis_emb.embed_chunks(chunks)

        # Index
        store = MemoryStore()
        store.upsert(chunks)
        bm25 = BM25Index()
        bm25.build(chunks)

        # Retrieve
        retriever = HybridRetriever(
            store=store, text_embedder=text_emb,
            visual_embedder=vis_emb, bm25_index=bm25,
        )

        queries = [
            "What is the Transformer architecture?",
            "What BLEU score did the Transformer achieve?",
            "How does multi-head attention work?",
        ]

        for q in queries:
            results = retriever.retrieve(Query(text=q, top_k=5))
            print(f"\n{'='*60}")
            print(f"Q: {q}")
            for rank, (chunk, score) in enumerate(results[:3], 1):
                preview = chunk.content_text[:100].replace("\n", " ")
                print(f"  [{rank}] {score:.4f} | p.{chunk.page_number} | {preview}...")

    print(f"\n{'='*60}")
    print("  Done.")


if __name__ == "__main__":
    main()
