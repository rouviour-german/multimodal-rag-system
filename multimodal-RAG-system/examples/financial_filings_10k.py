"""Example: Analyzing SEC 10-K Financial Filings with Multimodal RAG.

This example demonstrates:
  - Creating a sample 10-K financial filing PDF programmatically
  - Ingesting the PDF through the IngestPipeline (parse + chunk)
  - Embedding chunks with mock embedders (no GPU / API key required)
  - Indexing into an in-memory vector store with BM25 hybrid search
  - Querying about revenue figures, tables, and chart data
  - Rendering citations that trace each claim back to a source chunk

Run:
    python examples/financial_filings_10k.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# 0. Ensure project root is on sys.path so imports work standalone
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fitz  # PyMuPDF — used to create the sample PDF

from multimodal_rag.config import IngestConfig, RetrievalConfig
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Answer, Citation, Chunk, Claim, Modality, Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


# ---------------------------------------------------------------------------
# 1. Create a sample 10-K financial filing PDF
# ---------------------------------------------------------------------------
def create_sample_10k_pdf(path: Path) -> None:
    """Build a minimal but realistic 10-K PDF with text, a table, and a chart
    description so the ingestion pipeline has multiple modalities to work with."""

    doc = fitz.open()

    # --- Page 1: Cover page and business overview ---
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text(
        (72, 72),
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION\n"
        "Washington, D.C. 20549\n\n"
        "FORM 10-K\n\n"
        "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d)\n"
        "OF THE SECURITIES EXCHANGE ACT OF 1934\n\n"
        "For the fiscal year ended December 31, 2024\n\n"
        "ACME CORPORATION\n"
        "(Exact name of registrant as specified in its charter)",
        fontsize=11,
    )
    page1.insert_text(
        (72, 340),
        "Item 1. Business\n\n"
        "Acme Corporation is a global technology company that designs, manufactures,\n"
        "and sells consumer electronics, software, and online services. The Company's\n"
        "principal products include the AcmePhone, AcmePad, AcmeBook, and AcmeWatch.\n"
        "Acme also operates a digital services segment that includes cloud storage,\n"
        "streaming media, and enterprise software-as-a-service solutions.\n\n"
        "The Company sells its products worldwide through retail stores, online\n"
        "channels, and authorized resellers. As of December 31, 2024, the Company\n"
        "employed approximately 164,000 full-time employees.",
        fontsize=10,
    )

    # --- Page 2: Financial highlights with a revenue table ---
    page2 = doc.new_page(width=612, height=792)
    page2.insert_text(
        (72, 72),
        "Item 6. Selected Financial Data\n\n"
        "The following table presents selected consolidated financial data for Acme\n"
        "Corporation for the fiscal years ended December 31, 2022 through 2024.\n"
        "Amounts are in millions of US dollars.\n",
        fontsize=10,
    )

    # Draw a simple text-based table (parsers will pick this up)
    table_text = (
        "Revenue Summary (in millions USD)\n"
        "------------------------------------------------------------\n"
        "                        2024        2023        2022\n"
        "------------------------------------------------------------\n"
        "Product Revenue       $285,600    $261,400    $248,900\n"
        "Services Revenue       $92,100     $81,300     $72,600\n"
        "Total Revenue         $377,700    $342,700    $321,500\n"
        "Cost of Revenue       $198,400    $182,100    $174,200\n"
        "Gross Profit          $179,300    $160,600    $147,300\n"
        "Gross Margin            47.5%       46.9%       45.8%\n"
        "------------------------------------------------------------\n"
        "Operating Income      $112,800    $101,200     $93,400\n"
        "Net Income             $94,300     $83,700     $76,200\n"
        "Earnings Per Share       $6.12       $5.43       $4.89\n"
        "------------------------------------------------------------\n"
    )
    page2.insert_text((72, 200), table_text, fontsize=9)

    # --- Page 3: Revenue growth analysis with chart description ---
    page3 = doc.new_page(width=612, height=792)
    page3.insert_text(
        (72, 72),
        "Item 7. Management's Discussion and Analysis\n\n"
        "Revenue Analysis\n\n"
        "Total revenue for fiscal year 2024 increased 10.2% year-over-year to\n"
        "$377.7 billion, driven primarily by strong growth in the Services segment.\n"
        "Services revenue grew 13.3% to $92.1 billion, reflecting increased adoption\n"
        "of cloud solutions and subscription-based offerings.\n\n"
        "Product revenue increased 9.3% to $285.6 billion, led by the launch of\n"
        "the AcmePhone 16 in Q3 2024, which exceeded initial demand forecasts.\n\n"
        "[Figure 1: Revenue Trend 2020-2024 — Bar chart showing annual revenue\n"
        "growth from $274.5B in 2020 to $377.7B in 2024, with Services share\n"
        "increasing from 19.6% to 24.4% of total revenue.]\n\n"
        "Geographic Breakdown\n\n"
        "Americas contributed 43% of total revenue ($162.4B), followed by Europe\n"
        "at 25% ($94.4B), Greater China at 19% ($71.8B), and Rest of Asia-Pacific\n"
        "at 13% ($49.1B). Americas growth was 11.8% YoY, while Greater China\n"
        "rebounded with 8.1% growth after a flat 2023.\n\n"
        "Liquidity and Capital Resources\n\n"
        "Cash and cash equivalents totaled $48.3 billion as of December 31, 2024.\n"
        "The Company generated $108.2 billion in operating cash flow during 2024,\n"
        "an increase of 9.7% from $98.6 billion in 2023. Capital expenditures were\n"
        "$11.4 billion, primarily for data center expansion and manufacturing.\n",
        fontsize=10,
    )

    doc.save(str(path))
    doc.close()
    print(f"[+] Created sample 10-K PDF: {path}  ({path.stat().st_size:,} bytes)")


# ---------------------------------------------------------------------------
# 2. Ingest: parse the PDF into chunks
# ---------------------------------------------------------------------------
def ingest_document(pdf_path: Path) -> tuple:
    """Run the IngestPipeline to parse and chunk the PDF."""
    config = IngestConfig(
        chunk_size=256,       # Smaller chunks for a short demo document
        chunk_overlap=32,
        extract_images=True,
        extract_tables=True,
    )
    pipeline = IngestPipeline(config=config)
    document, chunks = pipeline.ingest(pdf_path)

    print(f"\n[+] Ingested document: {document.title or document.path}")
    print(f"    Document ID : {document.id}")
    print(f"    Pages       : {document.num_pages}")
    print(f"    Raw chunks  : {len(chunks)}")

    # Show a breakdown by modality
    modality_counts: dict[str, int] = {}
    for c in chunks:
        modality_counts[c.modality.value] = modality_counts.get(c.modality.value, 0) + 1
    for mod, count in sorted(modality_counts.items()):
        print(f"      {mod:>8s} : {count}")

    return document, chunks


# ---------------------------------------------------------------------------
# 3. Embed: attach vector embeddings to every chunk
# ---------------------------------------------------------------------------
def embed_chunks(chunks: list[Chunk]) -> tuple[list[Chunk], MockTextEmbedder, MockVisualEmbedder]:
    """Use mock embedders to produce deterministic embeddings for each chunk."""
    text_embedder = MockTextEmbedder(dim=64)
    visual_embedder = MockVisualEmbedder(dim=64)

    # Text embeddings — all chunks with content_text get one
    chunks = text_embedder.embed_chunks(chunks)

    # Visual embeddings — only chunks with content_bytes (images)
    chunks = visual_embedder.embed_chunks(chunks)

    embedded_text = sum(1 for c in chunks if c.has_text_embedding)
    embedded_visual = sum(1 for c in chunks if c.has_visual_embedding)
    print(f"\n[+] Embeddings computed")
    print(f"    Text embeddings  : {embedded_text}")
    print(f"    Visual embeddings: {embedded_visual}")

    return chunks, text_embedder, visual_embedder


# ---------------------------------------------------------------------------
# 4. Index: store chunks in the MemoryStore and build BM25
# ---------------------------------------------------------------------------
def build_index(chunks: list[Chunk]) -> tuple[MemoryStore, BM25Index]:
    """Insert embedded chunks into the in-memory vector store and BM25 index."""
    # Dense vector store
    store = MemoryStore()
    store.initialize()
    upserted = store.upsert(chunks)
    print(f"\n[+] MemoryStore: {upserted} chunks indexed")

    # Sparse BM25 index (for keyword matching)
    bm25 = BM25Index()
    bm25.build(chunks)
    print(f"[+] BM25 index built over {len(chunks)} chunks")

    return store, bm25


# ---------------------------------------------------------------------------
# 5. Retrieve: query the index and display results
# ---------------------------------------------------------------------------
def run_query(
    retriever: HybridRetriever,
    store: MemoryStore,
    query_text: str,
    top_k: int = 5,
) -> list[tuple[Chunk, float]]:
    """Execute a query against the hybrid retriever and print results."""
    query = Query(
        text=query_text,
        top_k=top_k,
        rerank_top_k=top_k,
        expand_neighbors=True,
    )

    results = retriever.retrieve(query)

    print(f"\n{'='*70}")
    print(f"QUERY: {query_text}")
    print(f"{'='*70}")

    if not results:
        print("  (no results)")
        return results

    for rank, (chunk, score) in enumerate(results, 1):
        # Truncate long text for display
        preview = chunk.content_text[:120].replace("\n", " ")
        if len(chunk.content_text) > 120:
            preview += "..."
        print(f"\n  [{rank}] score={score:.4f}  modality={chunk.modality.value:>6s}"
              f"  page={chunk.page_number}  id={chunk.id}")
        print(f"      {preview}")

    return results


# ---------------------------------------------------------------------------
# 6. Demonstrate citation rendering
# ---------------------------------------------------------------------------
def demonstrate_citations(results: list[tuple[Chunk, float]], query_text: str) -> None:
    """Build a mock Answer with Citations to show how grounded responses work."""
    if not results:
        return

    # Simulate an answer with citations pointing to retrieved chunks
    citations = []
    claims = []

    for chunk, score in results[:3]:
        citation = Citation(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            document_path=chunk.document_path,
            page_number=chunk.page_number,
            bbox=chunk.bbox,
            modality=chunk.modality,
            excerpt=chunk.content_text[:80],
            source_text=chunk.content_text[:200],
            confidence=min(score * 2, 1.0),  # Scale score to [0,1] for demo
        )
        citations.append(citation)
        claims.append(Claim(
            text=f"Claim derived from page {chunk.page_number} ({chunk.modality.value})",
            citation=citation,
        ))

    answer = Answer(
        query=query_text,
        text=(
            "Acme Corporation reported total revenue of $377.7 billion for fiscal "
            "year 2024, representing a 10.2% increase year-over-year. Services "
            "revenue grew 13.3% to $92.1 billion, while product revenue rose 9.3% "
            "to $285.6 billion. Gross margin improved to 47.5% from 46.9%."
        ),
        claims=claims,
        citations=citations,
        retrieved_chunks=[c for c, _ in results[:3]],
        is_grounded=all(cl.is_grounded for cl in claims),
        confidence=sum(c.confidence for c in citations) / len(citations) if citations else 0,
    )

    print(f"\n{'='*70}")
    print("GROUNDED ANSWER")
    print(f"{'='*70}")
    print(f"\n  {answer.text}\n")
    print(f"  Grounded     : {answer.is_grounded}")
    print(f"  Confidence   : {answer.confidence:.2f}")
    print(f"  # Citations  : {answer.num_citations}")

    print(f"\n  --- Citations ---")
    for i, cit in enumerate(answer.citations, 1):
        print(f"  [{i}] page {cit.page_number} | {cit.modality.value:>6s} | "
              f"confidence={cit.confidence:.2f}")
        print(f"      excerpt: {cit.excerpt}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    print("=" * 70)
    print("  Multimodal RAG Example: SEC 10-K Financial Filing Analysis")
    print("=" * 70)

    # Step 1 — Create a sample PDF in a temp directory
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "acme_corp_10k_2024.pdf"
        create_sample_10k_pdf(pdf_path)

        # Step 2 — Ingest (parse + chunk)
        document, chunks = ingest_document(pdf_path)

        # Assign neighbor links so context expansion works
        for i, chunk in enumerate(chunks):
            chunk.compute_id()
        for i, chunk in enumerate(chunks):
            if i > 0:
                chunk.neighbors.append(chunks[i - 1].id)
            if i < len(chunks) - 1:
                chunk.neighbors.append(chunks[i + 1].id)

        # Step 3 — Embed
        chunks, text_embedder, visual_embedder = embed_chunks(chunks)

        # Step 4 — Index
        store, bm25 = build_index(chunks)

        # Step 5 — Build the retriever
        retriever = HybridRetriever(
            store=store,
            text_embedder=text_embedder,
            visual_embedder=visual_embedder,
            bm25_index=bm25,
            config=RetrievalConfig(
                modality_weights={
                    "text": 1.0,
                    "table": 1.2,   # Boost tables for financial queries
                    "chart": 1.1,
                    "image": 0.8,
                    "diagram": 0.8,
                    "formula": 0.5,
                },
            ),
        )

        # Step 6 — Run example queries
        # Query about overall revenue
        results = run_query(retriever, store, "What was Acme's total revenue in 2024?")

        # Query about revenue trends / chart data
        run_query(retriever, store, "Show me the revenue trend from 2020 to 2024")

        # Query about a specific table metric
        run_query(retriever, store, "What is the gross margin and earnings per share?")

        # Query about geographic breakdown
        run_query(retriever, store, "How is revenue distributed across geographic regions?")

        # Step 7 — Demonstrate citation rendering on the first query
        demonstrate_citations(results, "What was Acme's total revenue in 2024?")

    print(f"\n{'='*70}")
    print("  Example complete.")
    print("=" * 70)


if __name__ == "__main__":
    main()
