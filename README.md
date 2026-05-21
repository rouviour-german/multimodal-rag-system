# Multimodal RAG

**True multimodal RAG — text, images, tables, charts, all in one index.**

> Ask *"What does figure 3 on page 12 show compared to the Q3 table?"* and get a grounded, cited answer in under 4 seconds — with the source figure highlighted inline and the table cells circled.

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-154%20passed-brightgreen.svg)](#test-suite)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Lines of Code](https://img.shields.io/badge/LoC-8.6k-informational.svg)](#architecture)

---

## Why This Exists

Most "multimodal RAG" implementations are text RAG with a caption hack. They describe images with an LLM, embed the caption, and throw away the pixels. This breaks the moment a user asks about a specific chart axis, a table cell, or a diagram label — the very information the user cares about was discarded before retrieval even started.

**Multimodal RAG** fixes this by treating every content type as a first-class retrievable unit:

| Capability | Caption-based RAG | **Multimodal RAG** |
|---|---|---|
| Text retrieval | Yes | Yes |
| Image retrieval | Via caption (lossy) | **Direct image embedding** |
| Table retrieval | Markdown only | **3 representations** (Markdown + image + structured JSON) |
| Chart understanding | Caption approximation | **Raw pixels to VLM** |
| Cross-modal queries | Fails | **Unified index, one query** |
| Citations with bboxes | No | **Every claim → page + bbox** |

---

## 5-Minute Quickstart

```bash
# Install
pip install multimodal-rag

# Ingest documents
python -m multimodal_rag ingest ./docs --recursive

# Query
python -m multimodal_rag query "What does figure 3 show compared to the Q3 table?"

# Start the web UI + API
python -m multimodal_rag serve
# Open http://localhost:8000
```

### Docker

```bash
# Full stack with Qdrant
docker compose up -d

# API available at http://localhost:8000
# Web UI at http://localhost:8000
curl http://localhost:8000/health
```

### Python API

```python
from multimodal_rag.ingest.pipeline import IngestPipeline
from multimodal_rag.index.memory_store import MemoryStore
from multimodal_rag.index.hybrid import BM25Index
from multimodal_rag.retrieve.retriever import HybridRetriever
from multimodal_rag.schemas import Query

# Ingest
pipeline = IngestPipeline()
document, chunks = pipeline.ingest("report.pdf")

# Embed (using your preferred embedders)
text_embedder.embed_chunks(chunks)
visual_embedder.embed_chunks(chunks)

# Index
store = MemoryStore()
store.upsert(chunks)
bm25 = BM25Index()
bm25.build(chunks)

# Retrieve
retriever = HybridRetriever(store=store, text_embedder=text_embedder,
                             visual_embedder=visual_embedder, bm25_index=bm25)
results = retriever.retrieve(Query(text="What was Q3 revenue?", top_k=10))

for chunk, score in results:
    print(f"{score:.4f} | p.{chunk.page_number} | {chunk.modality.value} | {chunk.content_text[:80]}")
```

---

## Architecture

```mermaid
graph LR
    A[📄 Documents<br/>PDF, DOCX, PPTX,<br/>HTML, Images] --> B[Parse & Layout]
    B --> C[Chunk<br/>Text / Image / Table<br/>Chart / Diagram]
    C --> D[Embed<br/>BGE-M3 text<br/>SigLIP visual<br/>Hybrid table]
    D --> E[Index<br/>Unified Vector Store<br/>+ BM25 Sparse]
    E --> F[Retrieve<br/>Dense + Sparse<br/>+ Cross-Modal<br/>RRF Fusion]
    F --> G[Rerank<br/>Cross-Encoder<br/>BGE Reranker v2]
    G --> H[Generate<br/>Claude / GPT-4o<br/>with raw images]
    H --> I[✅ Grounded Answer<br/>with Citations<br/>+ Highlighted Sources]
```

### The Chunk — Heart of the System

Everything in the system is a **Chunk**. Parsers emit chunks. Embedders consume chunks. Retrievers return chunks. Generators cite chunks.

```python
Chunk(
    id="a3f8b2c1e9d0...",          # Stable SHA256 hash
    document_id="doc_7f2a...",      # Source document
    modality=Modality.TABLE,        # text | image | table | chart | diagram | formula
    content_text="| Revenue | $4.2B |...",  # Searchable text representation
    content_bytes=b"\x89PNG...",    # Raw image bytes (visual modalities)
    page_number=12,                 # Source page
    bbox=BBox(x0=72, y0=200, x1=540, y1=450),  # Exact location
    reading_order_index=23,         # Position in document flow
    parent_heading_path=["Financials", "Q3 Results"],  # Section hierarchy
    neighbors=["prev_chunk_id", "next_chunk_id"],       # Context expansion
    embedding_text=[0.12, -0.34, ...],    # Dense text vector (1024-d)
    embedding_visual=[0.05, 0.78, ...],   # Dense visual vector (1152-d)
)
```

---

## Supported Formats

| Format | Extensions | Modalities Extracted |
|---|---|---|
| PDF | `.pdf` | Text, images, tables, charts, diagrams |
| Word | `.docx` | Text (with heading hierarchy) |
| PowerPoint | `.pptx` | Text (per-slide) |
| HTML | `.html`, `.htm` | Text (with heading hierarchy) |
| Markdown | `.md` | Text |
| Images | `.png`, `.jpg`, `.jpeg`, `.tiff`, `.bmp`, `.webp` | Image |
| Spreadsheets | `.xlsx` | Tables |

---

## Embedding Models

| Modality | Model | Dimensions | Purpose |
|---|---|---|---|
| Text | BAAI/bge-m3 | 1024 | Dense text retrieval |
| Visual | ViT-SO400M-14-SigLIP-384 | 1152 | Direct image embedding |
| Table | BAAI/bge-m3 | 1024 | Structure-aware linearization |
| Reranker | BAAI/bge-reranker-v2-m3 | — | Cross-encoder precision |
| Sparse | BM25Plus (rank-bm25) | — | Keyword matching |

---

## Vector Store Backends

| Backend | Use Case | Status |
|---|---|---|
| **Qdrant** | Production (named vectors, filtering) | Primary |
| **In-Memory** | Development, testing, small corpora | Built-in |
| **ChromaDB** | Local development | Supported |
| **pgvector** | PostgreSQL integration | Interface ready |

---

## Retrieval Strategy

The retriever uses a **3-signal fusion** approach:

1. **Dense text** — query → text embedder → search text vectors
2. **Dense visual** — query → visual embedder → search visual vectors (cross-modal)
3. **Sparse BM25** — query → keyword search over content_text

Results from all three signals are fused via **Reciprocal Rank Fusion (RRF)**, then modality-weighted and passed to the **cross-encoder reranker** for precision.

**Design principle:** Over-retrieve (favor recall), then rerank (fix precision). A relevant chart at position #18 in dense retrieval is fine — the reranker will promote it.

---

## Generation & Grounding

The generation pipeline enforces strict grounding:

1. Retrieved chunks (text + raw image bytes) are sent to **Claude 3.5+ or GPT-4o**
2. The VLM generates an answer with inline chunk references
3. **GroundingVerifier** checks every claim against source chunks
4. Claims without citations are **stripped** — uncited claims never reach the user
5. If confidence falls below the threshold → **"I don't know, based on the provided documents."**

**Images flow through, not around.** The VLM sees the actual pixels, never a text caption substitute.

---

## API Reference

### REST Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service health + indexed chunk count |
| `POST` | `/api/v1/ingest/upload` | Upload and ingest a document |
| `POST` | `/api/v1/ingest/path` | Ingest from filesystem path |
| `DELETE` | `/api/v1/documents/{id}` | Delete all chunks for a document |
| `GET` | `/api/v1/stats` | Index statistics |
| `POST` | `/api/v1/query` | Full RAG query (retrieve + rerank + generate) |
| `POST` | `/api/v1/search` | Retrieval only (no generation) |
| `POST` | `/api/v1/highlight` | Render page with highlighted bounding boxes |
| `GET` | `/api/v1/highlight/{chunk_id}` | Highlight a specific chunk's source region |

### CLI

```bash
multimodal-rag ingest <path> [--recursive]    # Ingest documents
multimodal-rag query <text> [--top-k 10]      # Query indexed documents
multimodal-rag serve [--port 8000]            # Start API + Web UI
multimodal-rag stats                          # Show index statistics
```

---

## Configuration

All settings via environment variables (prefix `MMRAG_`) or `Settings()`:

```bash
# Embedding models
MMRAG_TEXT_EMBEDDER__MODEL_NAME=BAAI/bge-m3
MMRAG_VISUAL_EMBEDDER__MODEL_NAME=ViT-SO400M-14-SigLIP-384

# Vector store
MMRAG_VECTOR_STORE__BACKEND=qdrant          # qdrant | chroma | memory
MMRAG_VECTOR_STORE__QDRANT_URL=http://localhost:6333

# Generation
MMRAG_GENERATION__PROVIDER=anthropic        # anthropic | openai
MMRAG_GENERATION__MODEL=claude-sonnet-4-20250514
MMRAG_GENERATION__GROUNDING_THRESHOLD=0.5
MMRAG_ANTHROPIC_API_KEY=sk-ant-...

# Ingestion
MMRAG_INGEST__CHUNK_SIZE=512
MMRAG_INGEST__CHUNK_OVERLAP=64
MMRAG_INGEST__TABLE_STRATEGY=all            # all | text_and_image | text_only

# Retrieval
MMRAG_RETRIEVAL__TOP_K=20
MMRAG_RETRIEVAL__RERANK_TOP_K=5
MMRAG_RETRIEVAL__DENSE_WEIGHT=0.7
MMRAG_RETRIEVAL__SPARSE_WEIGHT=0.3
```

---

## Evaluation

Built-in evaluation harness with standard metrics:

```bash
# Run against a custom dataset
python benchmarks/run_benchmark.py --dataset internal --data-path eval_data.json

# Supported datasets: internal (JSON), docvqa, mmlongbench
```

### Metrics

| Category | Metric | Description |
|---|---|---|
| Retrieval | Recall@K | Fraction of relevant items in top-K |
| Retrieval | Precision@K | Fraction of top-K that are relevant |
| Retrieval | MRR | Reciprocal rank of first relevant item |
| Retrieval | NDCG@K | Normalized discounted cumulative gain |
| Generation | Faithfulness | Claims supported by retrieved chunks |
| Generation | Answer Relevance | Query-answer keyword overlap |
| Generation | Citation Coverage | Fraction of claims with citations |
| Generation | Grounding Rate | Percentage of grounded answers |

---

## Project Structure

```
multimodal_rag/
├── schemas.py                 # Chunk, Document, Query, Answer, Citation
├── config.py                  # Pydantic settings, model registry
├── cli.py                     # Typer CLI: ingest, query, serve, stats
├── ingest/
│   ├── pipeline.py            # Orchestrates parse → chunk
│   ├── parsers/               # PDF, Office, HTML, Image parsers
│   └── chunkers/              # Text, Image, Table chunkers
├── embed/
│   ├── text_embedder.py       # BGE-M3 (sentence-transformers)
│   ├── visual_embedder.py     # SigLIP (OpenCLIP)
│   ├── table_embedder.py      # Structure-aware hybrid
│   └── registry.py            # Modality → embedder routing
├── index/
│   ├── qdrant_store.py        # Production (named vectors)
│   ├── memory_store.py        # Dev/testing
│   └── hybrid.py              # BM25 + RRF fusion
├── retrieve/
│   ├── retriever.py           # 3-signal hybrid retriever
│   ├── rerank.py              # Cross-encoder reranker
│   ├── expand.py              # Neighbor context expansion
│   └── fusion.py              # Weighted RRF + deduplication
├── generate/
│   ├── vlm_answerer.py        # Claude/GPT-4o with raw images
│   ├── grounding.py           # Claim → chunk verification
│   ├── citation.py            # Citation extraction
│   └── highlight.py           # PDF bbox highlighting → PNG
├── eval/
│   ├── metrics.py             # Faithfulness, recall, NDCG, etc.
│   ├── datasets.py            # DocVQA, MMLongBench, custom loaders
│   └── harness.py             # Benchmark runner
└── api/
    ├── app.py                 # FastAPI + static frontend
    ├── state.py               # Singleton app state
    └── routes/                # ingest, query, highlight endpoints
```

---

## Test Suite

```
154 tests | 11 test files | 4 seconds | 0 dependencies required
```

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=multimodal_rag --cov-report=term-missing
```

Tests cover every layer: schemas, parsers, chunkers, embedders, vector stores, retrieval, reranking, fusion, context expansion, generation grounding, citation extraction, highlight rendering, evaluation metrics, and full end-to-end pipeline.

---

## Examples

| Example | Domain | What it demonstrates |
|---|---|---|
| [`financial_filings_10k.py`](examples/financial_filings_10k.py) | Finance | SEC 10-K analysis with revenue tables and charts |
| [`research_papers_arxiv.py`](examples/research_papers_arxiv.py) | Academic | Paper Q&A with equations and result tables |
| [`product_manuals.py`](examples/product_manuals.py) | Technical | Setup guides, specs, troubleshooting |
| [`medical_records.py`](examples/medical_records.py) | Healthcare | Clinical documents with lab results (synthetic) |

```bash
python examples/financial_filings_10k.py
```

---

## What This Is Not

- **Not a document database.** This is a retrieval engine, not a storage system. Use it alongside your existing document management.
- **Not optimized for >1M pages.** Designed for corpora up to ~500K pages on a single machine. For larger scale, shard across multiple Qdrant nodes.
- **Not OCR-free magic on handwriting.** OCR (Tesseract/PaddleOCR) is supported but handwriting recognition quality depends on the OCR engine.
- **Not a replacement for fine-tuned models.** Uses general-purpose embedders and VLMs. Domain-specific fine-tuning will improve results for specialized corpora.

---

## Comparison with Alternatives

| Feature | **Multimodal RAG** | ColPali | LlamaIndex Multimodal | LangChain Multimodal |
|---|---|---|---|---|
| Unified text+image index | Yes | Visual only | Separate indices | Separate indices |
| Layout-preserving ingestion | Yes (bbox, reading order) | No | Partial | No |
| Table triple-representation | Yes (text + image + JSON) | No | Text only | Text only |
| Direct image retrieval | Yes (SigLIP) | Yes (ColPali) | Via captions | Via captions |
| VLM sees raw pixels | Yes | N/A (retrieval only) | Optional | Optional |
| Citation with bbox | Yes | No | No | No |
| Hybrid dense+sparse | Yes (RRF) | No | Optional | Optional |
| Cross-encoder reranking | Yes (BGE) | No | Optional | Optional |
| Grounding verification | Yes (mandatory) | No | No | No |
| Production API + Web UI | Yes | No | Partial | Partial |

---

## Tech Stack

| Component | Technology |
|---|---|
| PDF parsing | PyMuPDF (fitz) |
| Office formats | python-docx, python-pptx, openpyxl |
| HTML parsing | BeautifulSoup4 |
| Text embeddings | sentence-transformers (BGE-M3) |
| Visual embeddings | OpenCLIP (SigLIP) |
| Vector database | Qdrant (primary), ChromaDB, In-Memory |
| Sparse retrieval | rank-bm25 (BM25Plus) |
| Reranking | FlagEmbedding (BGE Reranker v2) |
| Generation | Anthropic Claude, OpenAI GPT-4o |
| API framework | FastAPI + Uvicorn |
| CLI | Typer + Rich |
| Schema validation | Pydantic v2 |
| Observability | OpenTelemetry, Prometheus |
| Testing | pytest (154 tests) |

---

## Contributing

```bash
# Clone and install dev dependencies
git clone https://github.com/rouviour-german/multimodal-rag-system
cd multimodal-RAG-system
pip install -e ".[dev]"

# Run tests
python -m pytest tests/ -v

# Lint
ruff check multimodal_rag/ tests/
ruff format multimodal_rag/ tests/
```

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Built for engineers who need answers from documents, not just text.</strong>
</p>

---

---

---

## Author & Contact

- **GitHub:** [@rouviour-german](https://github.com/rouviour-german)
- **Email:** [rouviourgermanmeetings@gmail.com](mailto:rouviourgermanmeetings@gmail.com)
- **Profile:** https://github.com/rouviour-german

