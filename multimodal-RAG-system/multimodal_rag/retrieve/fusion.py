"""Modality-aware fusion utilities for retrieval.

Extends basic RRF with modality-specific signal weighting and
deduplication logic for multi-representation chunks (e.g., tables
indexed as both text and image).
"""

from __future__ import annotations

from collections import defaultdict

from multimodal_rag.schemas import Chunk, Modality


def weighted_reciprocal_rank_fusion(
    result_lists: list[list[tuple[Chunk, float]]],
    list_weights: list[float] | None = None,
    k: int = 60,
) -> list[tuple[Chunk, float]]:
    """RRF with per-list weights.

    Unlike plain RRF, each result list can have a different weight,
    allowing the retriever to express that dense text retrieval is more
    important than BM25 for a given query type.

    Args:
        result_lists: List of ranked result lists.
        list_weights: Weight per list (default: all 1.0).
        k: RRF constant (default 60).

    Returns:
        Fused, deduplicated, sorted results.
    """
    if not result_lists:
        return []

    if list_weights is None:
        list_weights = [1.0] * len(result_lists)

    if len(list_weights) != len(result_lists):
        raise ValueError("list_weights must match result_lists length")

    scores: dict[str, float] = defaultdict(float)
    chunk_map: dict[str, Chunk] = {}

    for weight, results in zip(list_weights, result_lists):
        for rank, (chunk, _) in enumerate(results):
            scores[chunk.id] += weight / (k + rank + 1)
            if chunk.id not in chunk_map:
                chunk_map[chunk.id] = chunk

    fused = [(chunk_map[cid], score) for cid, score in scores.items()]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def deduplicate_multi_representation(
    results: list[tuple[Chunk, float]],
) -> list[tuple[Chunk, float]]:
    """Deduplicate chunks that represent the same content in different modalities.

    When a table is indexed as both text (Markdown) and image (rendered PNG),
    we may retrieve both. Keep the highest-scoring representation only.

    Dedup key: (document_id, page_number, bbox) — same region = same content.
    """
    seen: dict[tuple[str, int, tuple[float, ...]], tuple[Chunk, float]] = {}
    unique: list[tuple[Chunk, float]] = []

    for chunk, score in results:
        if chunk.bbox:
            key = (
                chunk.document_id,
                chunk.page_number,
                (chunk.bbox.x0, chunk.bbox.y0, chunk.bbox.x1, chunk.bbox.y1),
            )
            if key in seen:
                # Keep the higher-scoring one
                existing_chunk, existing_score = seen[key]
                if score > existing_score:
                    seen[key] = (chunk, score)
                continue
            seen[key] = (chunk, score)

        unique.append((chunk, score))

    # Rebuild with winners
    winner_ids = {c.id for c, _ in seen.values()}
    final: list[tuple[Chunk, float]] = []
    added_keys: set[tuple] = set()

    for chunk, score in unique:
        if chunk.bbox:
            key = (
                chunk.document_id,
                chunk.page_number,
                (chunk.bbox.x0, chunk.bbox.y0, chunk.bbox.x1, chunk.bbox.y1),
            )
            if key in added_keys:
                continue
            added_keys.add(key)
            # Use the winner
            final.append(seen[key])
        else:
            final.append((chunk, score))

    return final
