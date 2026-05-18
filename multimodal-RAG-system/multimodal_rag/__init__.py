"""multimodal-rag: True multimodal RAG — text, images, tables, charts, all in one index."""

from multimodal_rag.schemas import (
    Answer,
    BBox,
    Chunk,
    Citation,
    Claim,
    Document,
    Modality,
    Query,
    TableData,
)

__version__ = "0.1.0"
__all__ = [
    "Answer",
    "BBox",
    "Chunk",
    "Citation",
    "Claim",
    "Document",
    "Modality",
    "Query",
    "TableData",
]
