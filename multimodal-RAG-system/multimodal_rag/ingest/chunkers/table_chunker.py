"""Table chunker — creates multiple representations per table."""

from __future__ import annotations

from multimodal_rag.config import IngestConfig, TableRepresentationStrategy
from multimodal_rag.ingest.chunkers._base import BaseChunker
from multimodal_rag.schemas import Chunk, Modality


class TableChunker(BaseChunker):
    """Handles table chunks according to the table_strategy config.

    Tables get up to 3 representations:
    - text: Markdown table (always)
    - image: Rendered PNG of the table (if strategy allows)
    - structured: JSON with row/column data (if strategy is ALL)
    """

    def __init__(self, config: IngestConfig | None = None) -> None:
        self.config = config or IngestConfig()

    def chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        result: list[Chunk] = []

        for chunk in chunks:
            if chunk.modality != Modality.TABLE:
                result.append(chunk)
                continue

            # Representation 1: Markdown text (always present)
            result.append(chunk)

            strategy = self.config.table_strategy

            # Representation 2: Rendered image
            if strategy in (TableRepresentationStrategy.ALL, TableRepresentationStrategy.TEXT_AND_IMAGE):
                if chunk.content_bytes:
                    img_chunk = chunk.model_copy(
                        update={
                            "id": "",
                            "modality": Modality.IMAGE,
                            "metadata": {**chunk.metadata, "table_image": True},
                        }
                    )
                    img_chunk.compute_id()
                    result.append(img_chunk)

            # Representation 3: Structured JSON (via table_data field, indexed as text)
            if strategy == TableRepresentationStrategy.ALL:
                if chunk.table_data:
                    json_text = f"Table headers: {chunk.table_data.headers}\n"
                    for row in chunk.table_data.rows:
                        json_text += f"Row: {row}\n"

                    struct_chunk = chunk.model_copy(
                        update={
                            "id": "",
                            "content_text": json_text,
                            "metadata": {**chunk.metadata, "table_structured": True},
                        }
                    )
                    struct_chunk.compute_id()
                    result.append(struct_chunk)

        return result
