"""Image chunker — one chunk per figure, not per page."""

from __future__ import annotations

from multimodal_rag.ingest.chunkers._base import BaseChunker
from multimodal_rag.schemas import Chunk, Modality


class ImageChunker(BaseChunker):
    """Images are already figure-level from parsers. This is a pass-through
    that ensures IDs are computed and neighbors are linked."""

    def chunk(self, chunks: list[Chunk]) -> list[Chunk]:
        image_chunks = [c for c in chunks if c.modality in (Modality.IMAGE, Modality.CHART, Modality.DIAGRAM)]
        other_chunks = [c for c in chunks if c.modality not in (Modality.IMAGE, Modality.CHART, Modality.DIAGRAM)]

        for chunk in image_chunks:
            if not chunk.id:
                chunk.compute_id()

        return other_chunks + image_chunks
