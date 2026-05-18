"""Qdrant vector store — primary production backend.

Uses named vectors (embedding_text, embedding_visual) in a single collection
to handle different embedding dimensions without projection loss.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from multimodal_rag.config import Settings, VectorStoreConfig
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.schemas import BBox, Chunk, Modality, TableData

logger = logging.getLogger(__name__)


class QdrantStore(BaseVectorStore):
    """Qdrant-backed vector store with named vectors for text and visual embeddings.

    Single collection with two named vector fields:
    - "text": for embedding_text (dimension from text embedder config)
    - "visual": for embedding_visual (dimension from visual embedder config)

    This avoids dimensionality mismatch while keeping everything in one index.
    """

    def __init__(
        self,
        config: VectorStoreConfig | None = None,
        text_dim: int = 1024,
        visual_dim: int = 1152,
    ) -> None:
        self.config = config or VectorStoreConfig(backend="qdrant")
        self.text_dim = text_dim
        self.visual_dim = visual_dim
        self._client: Any = None

    def initialize(self) -> None:
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            Distance,
            NamedVector,
            PayloadSchemaType,
            VectorParams,
        )

        if self.config.qdrant_url.startswith("http"):
            self._client = QdrantClient(
                url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key,
            )
        else:
            # In-memory for testing
            self._client = QdrantClient(":memory:")

        name = self.config.collection_name

        # Create collection with named vectors if it doesn't exist
        collections = [c.name for c in self._client.get_collections().collections]
        if name not in collections:
            self._client.create_collection(
                collection_name=name,
                vectors_config={
                    "text": VectorParams(size=self.text_dim, distance=Distance.COSINE),
                    "visual": VectorParams(size=self.visual_dim, distance=Distance.COSINE),
                },
            )
            # Create payload indices for filtering
            for field in ["modality", "document_id"]:
                self._client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            self._client.create_payload_index(
                collection_name=name,
                field_name="page_number",
                field_schema=PayloadSchemaType.INTEGER,
            )

        logger.info("QdrantStore initialized: %s", name)

    def upsert(self, chunks: list[Chunk]) -> int:
        from qdrant_client.models import PointStruct

        self._ensure_initialized()
        name = self.config.collection_name

        points = []
        for chunk in chunks:
            vectors = {}
            if chunk.embedding_text:
                vectors["text"] = chunk.embedding_text
            if chunk.embedding_visual:
                vectors["visual"] = chunk.embedding_visual

            if not vectors:
                continue

            # Pad missing vectors with zeros so Qdrant doesn't complain
            if "text" not in vectors:
                vectors["text"] = [0.0] * self.text_dim
            if "visual" not in vectors:
                vectors["visual"] = [0.0] * self.visual_dim

            payload = self._chunk_to_payload(chunk)

            points.append(
                PointStruct(
                    id=chunk.id,
                    vector=vectors,
                    payload=payload,
                )
            )

        if points:
            # Qdrant expects int or UUID IDs — use hash
            for i, point in enumerate(points):
                if isinstance(point.id, str):
                    point.id = int(point.id, 16) if len(point.id) <= 15 else int(point.id[:15], 16)

            # Upsert in batches
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self._client.upsert(collection_name=name, points=batch)

        return len(points)

    def search_by_text(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return self._search("text", embedding, top_k, modality_filter)

    def search_by_visual(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return self._search("visual", embedding, top_k, modality_filter)

    def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        self._ensure_initialized()
        name = self.config.collection_name

        int_ids = [int(id_, 16) if len(id_) <= 15 else int(id_[:15], 16) for id_ in ids]
        points = self._client.retrieve(collection_name=name, ids=int_ids, with_payload=True)

        return [self._payload_to_chunk(hex(p.id)[2:], p.payload) for p in points]

    def delete_document(self, document_id: str) -> int:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        self._ensure_initialized()
        name = self.config.collection_name

        self._client.delete(
            collection_name=name,
            points_selector=Filter(
                must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
            ),
        )
        return 0  # Qdrant doesn't return count

    def count(self) -> int:
        self._ensure_initialized()
        info = self._client.get_collection(self.config.collection_name)
        return info.points_count or 0

    def _search(
        self,
        vector_name: str,
        embedding: list[float],
        top_k: int,
        modality_filter: list[Modality] | None,
    ) -> list[tuple[Chunk, float]]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, NamedVector

        self._ensure_initialized()
        name = self.config.collection_name

        query_filter = None
        if modality_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="modality",
                        match=MatchAny(any=[m.value for m in modality_filter]),
                    )
                ]
            )

        results = self._client.query_points(
            collection_name=name,
            query=embedding,
            using=vector_name,
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )

        pairs = []
        for point in results.points:
            chunk = self._payload_to_chunk(hex(point.id)[2:], point.payload)
            pairs.append((chunk, point.score))

        return pairs

    def _chunk_to_payload(self, chunk: Chunk) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "document_path": chunk.document_path,
            "document_title": chunk.document_title,
            "modality": chunk.modality.value,
            "content_text": chunk.content_text,
            "page_number": chunk.page_number,
            "reading_order_index": chunk.reading_order_index,
            "parent_section": chunk.parent_section,
            "parent_heading_path": chunk.parent_heading_path,
            "neighbors": chunk.neighbors,
        }
        if chunk.bbox:
            payload["bbox"] = {
                "x0": chunk.bbox.x0,
                "y0": chunk.bbox.y0,
                "x1": chunk.bbox.x1,
                "y1": chunk.bbox.y1,
            }
        if chunk.content_image_path:
            payload["content_image_path"] = chunk.content_image_path
        return payload

    def _payload_to_chunk(self, chunk_id: str, payload: dict[str, Any]) -> Chunk:
        bbox = None
        if "bbox" in payload and payload["bbox"]:
            b = payload["bbox"]
            bbox = BBox(x0=b["x0"], y0=b["y0"], x1=b["x1"], y1=b["y1"])

        return Chunk(
            id=payload.get("chunk_id", chunk_id),
            document_id=payload.get("document_id", ""),
            document_path=payload.get("document_path", ""),
            document_title=payload.get("document_title", ""),
            modality=Modality(payload.get("modality", "text")),
            content_text=payload.get("content_text", ""),
            content_image_path=payload.get("content_image_path"),
            page_number=payload.get("page_number", 0),
            bbox=bbox,
            reading_order_index=payload.get("reading_order_index", 0),
            parent_section=payload.get("parent_section", ""),
            parent_heading_path=payload.get("parent_heading_path", []),
            neighbors=payload.get("neighbors", []),
        )

    def _ensure_initialized(self) -> None:
        if self._client is None:
            self.initialize()
