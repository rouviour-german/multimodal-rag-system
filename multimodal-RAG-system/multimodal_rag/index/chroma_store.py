"""ChromaDB vector store — dev/testing backend.

Uses two collections (text_vectors, visual_vectors) within a single logical
store, queried separately and fused by the retriever. This preserves the
"unified store" principle while handling different embedding dimensions.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from multimodal_rag.config import VectorStoreConfig
from multimodal_rag.index._base import BaseVectorStore
from multimodal_rag.schemas import BBox, Chunk, Modality, TableData

logger = logging.getLogger(__name__)

# Metadata fields that Chroma can filter on
_FILTERABLE_FIELDS = {"modality", "document_id", "page_number"}


class ChromaStore(BaseVectorStore):
    """ChromaDB-backed vector store for development and testing.

    Two internal collections:
    - {name}_text: stores embedding_text vectors
    - {name}_visual: stores embedding_visual vectors

    Both share the same chunk metadata so results can be merged.
    """

    def __init__(self, config: VectorStoreConfig | None = None) -> None:
        self.config = config or VectorStoreConfig(backend="chroma")
        self._client: Any = None
        self._text_collection: Any = None
        self._visual_collection: Any = None

    def initialize(self) -> None:
        import chromadb

        self._client = chromadb.Client(
            chromadb.Settings(
                persist_directory=self.config.chroma_persist_dir,
                anonymized_telemetry=False,
            )
        )

        name = self.config.collection_name
        self._text_collection = self._client.get_or_create_collection(
            name=f"{name}_text",
            metadata={"hnsw:space": "cosine"},
        )
        self._visual_collection = self._client.get_or_create_collection(
            name=f"{name}_visual",
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaStore initialized: %s", name)

    def upsert(self, chunks: list[Chunk]) -> int:
        self._ensure_initialized()
        count = 0

        # Batch for text embeddings
        text_ids, text_embs, text_metas, text_docs = [], [], [], []
        vis_ids, vis_embs, vis_metas, vis_docs = [], [], [], []

        for chunk in chunks:
            meta = self._chunk_to_metadata(chunk)
            doc_text = chunk.content_text or ""

            if chunk.embedding_text:
                text_ids.append(chunk.id)
                text_embs.append(chunk.embedding_text)
                text_metas.append(meta)
                text_docs.append(doc_text)

            if chunk.embedding_visual:
                vis_ids.append(chunk.id)
                vis_embs.append(chunk.embedding_visual)
                vis_metas.append(meta)
                vis_docs.append(doc_text)

        if text_ids:
            self._text_collection.upsert(
                ids=text_ids,
                embeddings=text_embs,
                metadatas=text_metas,
                documents=text_docs,
            )
            count += len(text_ids)

        if vis_ids:
            self._visual_collection.upsert(
                ids=vis_ids,
                embeddings=vis_embs,
                metadatas=vis_metas,
                documents=vis_docs,
            )
            count += len(vis_ids)

        return count

    def search_by_text(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._ensure_initialized()
        where = self._build_where(modality_filter)

        results = self._text_collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, self._text_collection.count() or 1),
            where=where if where else None,
            include=["embeddings", "metadatas", "documents", "distances"],
        )

        return self._results_to_chunks(results)

    def search_by_visual(
        self,
        embedding: list[float],
        top_k: int = 20,
        modality_filter: list[Modality] | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._ensure_initialized()
        where = self._build_where(modality_filter)

        vis_count = self._visual_collection.count()
        if vis_count == 0:
            return []

        results = self._visual_collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, vis_count),
            where=where if where else None,
            include=["embeddings", "metadatas", "documents", "distances"],
        )

        return self._results_to_chunks(results)

    def get_by_ids(self, ids: list[str]) -> list[Chunk]:
        self._ensure_initialized()
        chunks: dict[str, Chunk] = {}

        # Try text collection first
        try:
            results = self._text_collection.get(
                ids=ids,
                include=["metadatas", "documents"],
            )
            for i, cid in enumerate(results["ids"]):
                if cid not in chunks:
                    chunks[cid] = self._metadata_to_chunk(
                        cid,
                        results["metadatas"][i],
                        results["documents"][i] if results["documents"] else "",
                    )
        except Exception:
            pass

        # Fill from visual collection for any missing
        missing = [id_ for id_ in ids if id_ not in chunks]
        if missing:
            try:
                results = self._visual_collection.get(
                    ids=missing,
                    include=["metadatas", "documents"],
                )
                for i, cid in enumerate(results["ids"]):
                    if cid not in chunks:
                        chunks[cid] = self._metadata_to_chunk(
                            cid,
                            results["metadatas"][i],
                            results["documents"][i] if results["documents"] else "",
                        )
            except Exception:
                pass

        return [chunks[id_] for id_ in ids if id_ in chunks]

    def delete_document(self, document_id: str) -> int:
        self._ensure_initialized()
        count = 0

        for collection in [self._text_collection, self._visual_collection]:
            try:
                results = collection.get(
                    where={"document_id": document_id},
                    include=[],
                )
                if results["ids"]:
                    collection.delete(ids=results["ids"])
                    count += len(results["ids"])
            except Exception:
                pass

        return count

    def count(self) -> int:
        self._ensure_initialized()
        # Count unique IDs across both collections
        text_ids = set(self._text_collection.get(include=[])["ids"])
        vis_ids = set(self._visual_collection.get(include=[])["ids"])
        return len(text_ids | vis_ids)

    def _ensure_initialized(self) -> None:
        if self._client is None:
            self.initialize()

    def _chunk_to_metadata(self, chunk: Chunk) -> dict[str, Any]:
        """Serialize chunk metadata for Chroma (flat string/int/float only)."""
        meta: dict[str, Any] = {
            "document_id": chunk.document_id,
            "document_path": chunk.document_path,
            "document_title": chunk.document_title,
            "modality": chunk.modality.value,
            "page_number": chunk.page_number,
            "reading_order_index": chunk.reading_order_index,
            "parent_section": chunk.parent_section,
        }
        if chunk.bbox:
            meta["bbox_x0"] = chunk.bbox.x0
            meta["bbox_y0"] = chunk.bbox.y0
            meta["bbox_x1"] = chunk.bbox.x1
            meta["bbox_y1"] = chunk.bbox.y1
        if chunk.parent_heading_path:
            meta["parent_heading_path"] = json.dumps(chunk.parent_heading_path)
        if chunk.neighbors:
            meta["neighbors"] = json.dumps(chunk.neighbors)
        if chunk.content_image_path:
            meta["content_image_path"] = chunk.content_image_path
        return meta

    def _metadata_to_chunk(
        self, chunk_id: str, meta: dict[str, Any], content_text: str
    ) -> Chunk:
        """Reconstruct a Chunk from Chroma metadata."""
        bbox = None
        if "bbox_x0" in meta:
            bbox = BBox(
                x0=meta["bbox_x0"],
                y0=meta["bbox_y0"],
                x1=meta["bbox_x1"],
                y1=meta["bbox_y1"],
            )

        heading_path = []
        if "parent_heading_path" in meta:
            heading_path = json.loads(meta["parent_heading_path"])

        neighbors = []
        if "neighbors" in meta:
            neighbors = json.loads(meta["neighbors"])

        return Chunk(
            id=chunk_id,
            document_id=meta.get("document_id", ""),
            document_path=meta.get("document_path", ""),
            document_title=meta.get("document_title", ""),
            modality=Modality(meta.get("modality", "text")),
            content_text=content_text,
            content_image_path=meta.get("content_image_path"),
            page_number=meta.get("page_number", 0),
            bbox=bbox,
            reading_order_index=meta.get("reading_order_index", 0),
            parent_section=meta.get("parent_section", ""),
            parent_heading_path=heading_path,
            neighbors=neighbors,
        )

    def _results_to_chunks(self, results: dict) -> list[tuple[Chunk, float]]:
        """Convert Chroma query results to (Chunk, score) pairs."""
        if not results["ids"] or not results["ids"][0]:
            return []

        pairs: list[tuple[Chunk, float]] = []
        ids = results["ids"][0]
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)
        metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(ids)
        documents = results["documents"][0] if results.get("documents") else [""] * len(ids)

        for cid, dist, meta, doc in zip(ids, distances, metadatas, documents):
            # Chroma returns distances; convert to similarity score (cosine distance → similarity)
            score = 1.0 - dist
            chunk = self._metadata_to_chunk(cid, meta, doc)
            pairs.append((chunk, score))

        return pairs

    def _build_where(self, modality_filter: list[Modality] | None) -> dict | None:
        if not modality_filter:
            return None
        if len(modality_filter) == 1:
            return {"modality": modality_filter[0].value}
        return {"modality": {"$in": [m.value for m in modality_filter]}}
