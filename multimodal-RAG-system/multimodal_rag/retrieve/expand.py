"""Neighbor-based context expansion.

After retrieval, expand each retrieved chunk with its reading-order neighbors
to give the generator more context. This is especially useful for text chunks
where a single chunk may be mid-sentence or mid-paragraph.
"""

from __future__ import annotations

from multimodal_rag.config import RetrievalConfig
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.schemas import Chunk


class ContextExpander:
    """Expand retrieved chunks with their reading-order neighbors."""

    def __init__(
        self,
        store: BaseVectorStore,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.store = store
        self.config = config or RetrievalConfig()

    def expand(self, chunks: list[Chunk]) -> list[Chunk]:
        """Add neighbor chunks for context. Returns de-duplicated list preserving order."""
        if not self.config.expand_neighbors:
            return chunks

        seen_ids: set[str] = {c.id for c in chunks}
        expanded: list[Chunk] = list(chunks)

        # Collect all neighbor IDs we need to fetch
        neighbor_ids: list[str] = []
        for chunk in chunks:
            for nid in chunk.neighbors:
                if nid not in seen_ids:
                    neighbor_ids.append(nid)
                    seen_ids.add(nid)

        if neighbor_ids:
            neighbors = self.store.get_by_ids(neighbor_ids)
            expanded.extend(neighbors)

        # Sort by reading order for coherent context presentation
        expanded.sort(key=lambda c: (c.page_number, c.reading_order_index))

        return expanded
