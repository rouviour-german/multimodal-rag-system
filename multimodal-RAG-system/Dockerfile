# ============================================================
# Multimodal RAG — Production Docker Image
# ============================================================
# Multi-stage build: dependencies first (cached), then app code.
#
# Usage:
#   docker build -t multimodal-rag .
#   docker run -p 8000:8000 -e MMRAG_ANTHROPIC_API_KEY=sk-... multimodal-rag
#
# With Qdrant:
#   docker compose up
# ============================================================

# --- Stage 1: Base with system deps ---
FROM python:3.12-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- Stage 2: Install Python dependencies ---
FROM base AS deps

COPY pyproject.toml ./

# Install core dependencies (no dev/test extras)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . 2>/dev/null || \
    pip install --no-cache-dir \
        pymupdf>=1.24 \
        python-docx>=1.1 \
        python-pptx>=1.0 \
        openpyxl>=3.1 \
        beautifulsoup4>=4.12 \
        pydantic>=2.9 \
        pydantic-settings>=2.6 \
        fastapi>=0.115 \
        uvicorn>=0.32 \
        typer>=0.12 \
        rich>=13.9 \
        structlog>=24.4 \
        rank-bm25>=0.2 \
        Pillow>=10.4 \
        numpy>=1.26 \
        anthropic>=0.40 \
        openai>=1.50 \
        qdrant-client>=1.12 \
        sentence-transformers>=3.0 \
        open-clip-torch>=2.26

# --- Stage 3: App ---
FROM deps AS app

# Copy application code
COPY multimodal_rag/ ./multimodal_rag/
COPY tests/ ./tests/
COPY README.md ./

# Create data directories
RUN mkdir -p /app/data /app/data/images

# Default environment
ENV MMRAG_DATA_DIR=/app/data \
    MMRAG_IMAGE_CACHE_DIR=/app/data/images \
    MMRAG_LOG_LEVEL=INFO \
    MMRAG_LOG_FORMAT=json \
    MMRAG_VECTOR_STORE__BACKEND=memory

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Run the API server
CMD ["python", "-m", "uvicorn", "multimodal_rag.api.app:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
