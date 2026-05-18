"""Configuration — Pydantic settings with model registry and sensible defaults."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TableRepresentationStrategy(str, Enum):
    """How many representations to create per table."""

    ALL = "all"  # Markdown + image + structured JSON (3 chunks per table)
    TEXT_AND_IMAGE = "text_and_image"  # Markdown + image (2 chunks)
    TEXT_ONLY = "text_only"  # Markdown only (1 chunk)


class EmbedderConfig(BaseModel):
    """Configuration for an embedding model."""

    model_name: str
    dimension: int
    batch_size: int = 32
    device: str = "cpu"
    normalize: bool = True


class TextEmbedderConfig(EmbedderConfig):
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024


class VisualEmbedderConfig(EmbedderConfig):
    model_name: str = "ViT-SO400M-14-SigLIP-384"
    pretrained: str = "webli"
    dimension: int = 1152


class TableEmbedderConfig(EmbedderConfig):
    model_name: str = "BAAI/bge-m3"
    dimension: int = 1024


class RerankerConfig(BaseModel):
    model_name: str = "BAAI/bge-reranker-v2-m3"
    batch_size: int = 16
    device: str = "cpu"
    top_k: int = 5


class VectorStoreConfig(BaseModel):
    backend: str = "qdrant"  # qdrant | pgvector | chroma
    collection_name: str = "multimodal_rag"
    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    # pgvector
    pg_connection_string: str = ""
    # Chroma
    chroma_persist_dir: str = ".chroma_data"


class IngestConfig(BaseModel):
    """Ingestion pipeline settings."""

    chunk_size: int = Field(default=512, description="Target tokens per text chunk")
    chunk_overlap: int = Field(default=64, description="Overlap tokens between text chunks")
    table_strategy: TableRepresentationStrategy = TableRepresentationStrategy.ALL
    extract_images: bool = True
    extract_tables: bool = True
    ocr_enabled: bool = False
    ocr_backend: str = "tesseract"  # tesseract | paddleocr
    min_image_area: float = Field(
        default=5000.0,
        description="Minimum bbox area (in points²) to extract an image",
    )
    max_pages: int | None = Field(
        default=None,
        description="If set, only process the first N pages (for dev/testing)",
    )


class RetrievalConfig(BaseModel):
    """Retrieval pipeline settings."""

    top_k: int = 20
    rerank_top_k: int = 5
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    modality_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "text": 1.0,
            "image": 1.0,
            "table": 1.0,
            "chart": 1.0,
            "diagram": 1.0,
            "formula": 1.0,
        }
    )
    expand_neighbors: bool = True
    neighbor_window: int = Field(default=1, description="How many neighbors on each side")


class GenerationConfig(BaseModel):
    """Generation / VLM settings."""

    provider: str = "anthropic"  # anthropic | openai
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    temperature: float = 0.0
    grounding_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence to include a claim",
    )
    max_images_per_query: int = Field(
        default=10,
        description="Max images sent to VLM per query (cost control)",
    )


class Settings(BaseSettings):
    """Top-level application settings, loaded from env vars and .env files."""

    model_config = SettingsConfigDict(
        env_prefix="MMRAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # Sub-configs
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    text_embedder: TextEmbedderConfig = Field(default_factory=TextEmbedderConfig)
    visual_embedder: VisualEmbedderConfig = Field(default_factory=VisualEmbedderConfig)
    table_embedder: TableEmbedderConfig = Field(default_factory=TableEmbedderConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    # API keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Storage
    data_dir: Path = Path(".multimodal_rag_data")
    image_cache_dir: Path = Path(".multimodal_rag_data/images")

    # Telemetry
    otel_enabled: bool = False
    otel_endpoint: str = "http://localhost:4317"

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"  # json | console

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.image_cache_dir.mkdir(parents=True, exist_ok=True)


def get_settings(**overrides: Any) -> Settings:
    """Factory for settings. Overrides are applied on top of env/file config."""
    return Settings(**overrides)
