"""Example: Querying Product Manuals with Multimodal RAG.

Demonstrates ingesting a product manual with diagrams and
troubleshooting tables, then querying for setup instructions
and specifications.

Run:
    python examples/product_manuals.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import fitz

from multimodal_rag.config import IngestConfig
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Query
from tests.mock_embedders import MockTextEmbedder, MockVisualEmbedder


def create_sample_manual(path: Path) -> None:
    """Create a minimal product manual PDF."""
    doc = fitz.open()

    p1 = doc.new_page(width=612, height=792)
    p1.insert_text(
        (72, 72),
        "AcmeRouter X500 — Quick Start Guide\n\n"
        "1. Package Contents\n\n"
        "  - AcmeRouter X500 unit\n"
        "  - Power adapter (12V 2A)\n"
        "  - Ethernet cable (Cat 6, 1m)\n"
        "  - Wall mount kit\n"
        "  - Quick start guide (this document)\n\n"
        "2. Hardware Setup\n\n"
        "  Step 1: Connect the power adapter to the DC IN port.\n"
        "  Step 2: Connect your modem to the WAN port using the Ethernet cable.\n"
        "  Step 3: Wait for the Power LED to turn solid green (about 60 seconds).\n"
        "  Step 4: Connect your computer to any LAN port or via WiFi.\n\n"
        "  Default WiFi credentials:\n"
        "    SSID: AcmeRouter-X500-XXXX\n"
        "    Password: printed on the bottom label\n\n"
        "3. Specifications\n\n"
        "  Specification           Value\n"
        "  ------------------------------------------\n"
        "  WiFi Standard           802.11ax (WiFi 6E)\n"
        "  Frequency Bands         2.4GHz / 5GHz / 6GHz\n"
        "  Max Speed (6GHz)        4.8 Gbps\n"
        "  Max Speed (5GHz)        2.4 Gbps\n"
        "  Max Speed (2.4GHz)      574 Mbps\n"
        "  Ethernet Ports          4x 2.5GbE LAN, 1x 2.5GbE WAN\n"
        "  USB                     1x USB 3.2 Type-A\n"
        "  Processor               Quad-core 2.0 GHz\n"
        "  RAM                     1 GB DDR4\n"
        "  ------------------------------------------\n",
        fontsize=10,
    )

    p2 = doc.new_page(width=612, height=792)
    p2.insert_text(
        (72, 72),
        "4. Troubleshooting\n\n"
        "  Problem                    Solution\n"
        "  ---------------------------------------------------------\n"
        "  No power LED               Check power adapter connection\n"
        "  Orange power LED           Firmware updating, wait 5 min\n"
        "  No internet                Restart modem, check WAN cable\n"
        "  Slow WiFi                  Move closer, check for interference\n"
        "  Cannot find WiFi           Press WPS button for 3 seconds\n"
        "  Device keeps disconnecting Update firmware via admin panel\n"
        "  ---------------------------------------------------------\n\n"
        "5. Admin Panel Access\n\n"
        "  Open a browser and navigate to http://192.168.1.1\n"
        "  Default login:\n"
        "    Username: admin\n"
        "    Password: admin\n\n"
        "  IMPORTANT: Change the default password immediately after\n"
        "  first login for security.\n\n"
        "[Figure 3: Diagram showing port layout on the back panel —\n"
        "from left to right: DC IN, WAN, LAN1, LAN2, LAN3, LAN4, USB,\n"
        "Reset button (pinhole)]\n",
        fontsize=10,
    )

    doc.save(str(path))
    doc.close()
    print(f"[+] Created sample manual: {path}")


def main() -> None:
    print("=" * 60)
    print("  Multimodal RAG: Product Manual Q&A")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "acme_router_manual.pdf"
        create_sample_manual(pdf_path)

        pipeline = IngestPipeline(config=IngestConfig(chunk_size=256, chunk_overlap=32))
        document, chunks = pipeline.ingest(pdf_path)
        for c in chunks:
            c.compute_id()

        text_emb = MockTextEmbedder(dim=64)
        vis_emb = MockVisualEmbedder(dim=64)
        text_emb.embed_chunks(chunks)
        vis_emb.embed_chunks(chunks)

        store = MemoryStore()
        store.upsert(chunks)
        bm25 = BM25Index()
        bm25.build(chunks)

        retriever = HybridRetriever(
            store=store, text_embedder=text_emb,
            visual_embedder=vis_emb, bm25_index=bm25,
        )

        queries = [
            "How do I set up the router?",
            "What is the maximum WiFi speed?",
            "My router has no power LED, what should I do?",
            "What is the default admin password?",
        ]

        for q in queries:
            results = retriever.retrieve(Query(text=q, top_k=5))
            print(f"\nQ: {q}")
            for rank, (chunk, score) in enumerate(results[:3], 1):
                preview = chunk.content_text[:90].replace("\n", " ")
                print(f"  [{rank}] {score:.4f} | {preview}...")

    print("\n  Done.")


if __name__ == "__main__":
    main()
