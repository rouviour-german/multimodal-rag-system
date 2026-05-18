"""Core schemas — the contract between every layer of the system.

Every piece of content is a Chunk. Parsers emit chunks. Embedders consume chunks.
Retrievers return chunks. Generators cite chunks. There is no second unit.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, computed_field


class Modality(str, Enum):
    """Content modality of a chunk."""

    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    CHART = "chart"
    DIAGRAM = "diagram"
    FORMULA = "formula"


class BBox(BaseModel):
    """Axis-aligned bounding box in PDF points (origin = top-left of page)."""

    model_config = ConfigDict(frozen=True)

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def area(self) -> float:
        return self.width * self.height


class Chunk(BaseModel):
    """The universal content unit. This schema is frozen — all layers depend on it."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Identity
    id: str = Field(default="", description="Stable content hash, set by compute_id()")
    document_id: str = Field(description="Hash of source document")
    document_path: str = Field(description="Original file path")
    document_title: str = Field(default="", description="Document title if available")

    # Modality
    modality: Modality

    # Content — at least one of content_text or content_bytes must be non-empty
    content_text: str = Field(
        default="",
        description=(
            "Searchable text. For text chunks: the text itself. "
            "For tables: Markdown. For visual chunks: optional VLM description "
            "used ONLY for sparse retrieval, never as a substitute for the image."
        ),
    )
    content_bytes: bytes | None = Field(
        default=None,
        description="Raw image bytes (PNG) for visual modalities. None for pure text.",
        exclude=True,  # Don't serialize to JSON by default — too large
    )
    content_image_path: str | None = Field(
        default=None,
        description="Path to extracted image file on disk, if persisted.",
    )

    # Layout — these are signal, not metadata
    page_number: int = Field(default=0, ge=0)
    bbox: BBox | None = Field(default=None)
    reading_order_index: int = Field(default=0, ge=0)

    # Hierarchy
    parent_section: str = Field(default="")
    parent_heading_path: list[str] = Field(default_factory=list)

    # Graph
    neighbors: list[str] = Field(
        default_factory=list,
        description="IDs of adjacent chunks in reading order for context expansion",
    )

    # Embeddings — populated by the embed stage, not by parsers
    embedding_text: list[float] | None = Field(
        default=None,
        description="Dense vector from text embedder",
    )
    embedding_visual: list[float] | None = Field(
        default=None,
        description="Dense vector from vision embedder. None for pure text.",
    )

    # Extensible metadata
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Table-specific: structured representation (JSON with rows/cols)
    table_data: TableData | None = Field(default=None)

    def compute_id(self) -> str:
        """Compute a stable content hash. Deterministic for reproducible ingestion."""
        hasher = hashlib.sha256()
        hasher.update(self.document_id.encode())
        hasher.update(str(self.page_number).encode())
        hasher.update(self.modality.value.encode())
        hasher.update(self.content_text.encode())
        if self.bbox:
            hasher.update(f"{self.bbox.x0},{self.bbox.y0},{self.bbox.x1},{self.bbox.y1}".encode())
        if self.content_bytes:
            hasher.update(self.content_bytes)
        self.id = hasher.hexdigest()[:16]
        return self.id

    @property
    def is_visual(self) -> bool:
        return self.modality in (Modality.IMAGE, Modality.CHART, Modality.DIAGRAM)

    @property
    def has_text_embedding(self) -> bool:
        return self.embedding_text is not None and len(self.embedding_text) > 0

    @property
    def has_visual_embedding(self) -> bool:
        return self.embedding_visual is not None and len(self.embedding_visual) > 0


class TableData(BaseModel):
    """Structured table representation — the third leg of the table triple."""

    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    num_rows: int = 0
    num_cols: int = 0

    def to_markdown(self) -> str:
        if not self.headers and not self.rows:
            return ""
        lines: list[str] = []
        if self.headers:
            lines.append("| " + " | ".join(self.headers) + " |")
            lines.append("| " + " | ".join("---" for _ in self.headers) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)


# Forward reference resolution
Chunk.model_rebuild()


class Document(BaseModel):
    """A source document before chunking."""

    id: str = Field(default="", description="Hash of file content")
    path: str
    title: str = ""
    file_type: str = Field(default="", description="pdf, docx, pptx, html, png, etc.")
    num_pages: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)

    def compute_id(self, file_bytes: bytes) -> str:
        self.id = hashlib.sha256(file_bytes).hexdigest()[:16]
        return self.id


class Query(BaseModel):
    """A user query into the retrieval system."""

    text: str
    top_k: int = Field(default=20, ge=1, description="First-stage retrieval count (favor recall)")
    rerank_top_k: int = Field(default=5, ge=1, description="Final count after reranking")
    modality_filter: list[Modality] | None = Field(
        default=None,
        description="If set, restrict retrieval to these modalities",
    )
    expand_neighbors: bool = Field(
        default=True,
        description="Whether to include neighboring chunks for context",
    )
    grounding_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence for grounded generation",
    )


class Citation(BaseModel):
    """Links a claim to its source chunk and exact location."""

    chunk_id: str
    document_id: str
    document_path: str
    page_number: int
    bbox: BBox | None = None
    modality: Modality = Modality.TEXT
    excerpt: str = Field(default="", description="Short excerpt from the cited chunk")
    source_text: str = Field(default="", description="The chunk text that supports the claim")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    highlight_image_path: str | None = Field(
        default=None,
        description="Path to rendered highlight PNG, if generated",
    )


class Claim(BaseModel):
    """A single factual claim extracted from the generated answer."""

    text: str
    citation: Citation | None = None

    @property
    def is_grounded(self) -> bool:
        return self.citation is not None and self.citation.confidence > 0.0


class Answer(BaseModel):
    """The final output: a grounded, cited answer."""

    query: str
    text: str = Field(description="The generated answer text")
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[Chunk] = Field(
        default_factory=list,
        description="The chunks used to generate this answer",
    )
    is_grounded: bool = Field(
        default=False,
        description="True if all claims are grounded above threshold",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Aggregate grounding confidence",
    )
    latency_ms: float = Field(default=0.0, description="End-to-end query latency")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @computed_field  # type: ignore[misc]
    @property
    def num_citations(self) -> int:
        return len(self.citations)
