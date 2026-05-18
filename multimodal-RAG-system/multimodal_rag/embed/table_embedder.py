"""Table embedder — hybrid text+structure embedding.

Tables are tricky: they have both textual content (cell values) and structural
meaning (row/column relationships). We embed a linearized representation that
captures both: headers as prefix, rows as structured text.
"""

from __future__ import annotations

import logging
from typing import Any

from multimodal_rag.config import TableEmbedderConfig
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.schemas import Chunk, Modality

logger = logging.getLogger(__name__)


class TableEmbedder(BaseEmbedder):
    """Embed tables using a text model on a structure-aware linearization.

    Strategy: serialize the table as "Column: value | Column: value" per row,
    with headers as a prefix. This preserves column-value associations that
    plain Markdown loses.
    """

    def __init__(self, config: TableEmbedderConfig | None = None) -> None:
        self.config = config or TableEmbedderConfig()
        self._model: Any = None

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def _load_model(self) -> None:
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading table embedder: %s", self.config.model_name)
        self._model = SentenceTransformer(
            self.config.model_name,
            device=self.config.device,
        )

    def _linearize_table(self, chunk: Chunk) -> str:
        """Create a structure-aware text representation of a table."""
        if chunk.table_data and chunk.table_data.headers:
            parts = []
            headers = chunk.table_data.headers
            for row in chunk.table_data.rows:
                row_parts = []
                for h, v in zip(headers, row):
                    row_parts.append(f"{h}: {v}")
                parts.append(" | ".join(row_parts))
            return f"Table with columns: {', '.join(headers)}. " + " ; ".join(parts)

        # Fallback: use content_text (Markdown table)
        return chunk.content_text

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        table_items: list[tuple[int, str]] = []
        for i, chunk in enumerate(chunks):
            if chunk.modality == Modality.TABLE:
                table_items.append((i, self._linearize_table(chunk)))

        if not table_items:
            return chunks

        self._load_model()
        texts = [t for _, t in table_items]
        embeddings = self._model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )

        for (idx, _), emb in zip(table_items, embeddings):
            chunks[idx].embedding_text = emb.tolist()

        return chunks

    def embed_query(self, text: str) -> list[float]:
        self._load_model()
        emb = self._model.encode(
            [text],
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )
        return emb[0].tolist()
