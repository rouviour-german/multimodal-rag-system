"""Citation extraction and building.

Parses VLM output to extract chunk ID references, then builds Citation
objects with full provenance (page, bbox, document).
"""

from __future__ import annotations

import re
from multimodal_rag.schemas import BBox, Chunk, Citation


# Pattern to match [chunk_id] citations in generated text
_CITATION_PATTERN = re.compile(r"\[([a-f0-9]{16})\]")


def extract_citations_from_text(
    text: str,
    chunk_map: dict[str, Chunk],
) -> list[Citation]:
    """Extract Citation objects from VLM-generated text containing [chunk_id] refs.

    Args:
        text: Generated answer text with [chunk_id] inline citations.
        chunk_map: Mapping from chunk ID to Chunk object.

    Returns:
        List of unique Citation objects found in the text.
    """
    seen_ids: set[str] = set()
    citations: list[Citation] = []

    for match in _CITATION_PATTERN.finditer(text):
        chunk_id = match.group(1)
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)

        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            continue

        citations.append(Citation(
            chunk_id=chunk_id,
            document_id=chunk.document_id,
            document_path=chunk.document_path,
            page_number=chunk.page_number,
            bbox=chunk.bbox,
            modality=chunk.modality,
            excerpt=_get_excerpt(chunk),
        ))

    return citations


def extract_claims_with_citations(
    text: str,
    chunk_map: dict[str, Chunk],
) -> list[tuple[str, list[Citation]]]:
    """Parse generated text into (claim, citations) pairs.

    A "claim" is a sentence or clause. Citations are the [chunk_id]
    references attached to that claim. Claims without citations are
    flagged for grounding verification.

    Returns:
        List of (claim_text, citations) tuples.
    """
    # Split on sentence boundaries
    sentences = re.split(r"(?<=[.!?])\s+", text)
    results: list[tuple[str, list[Citation]]] = []

    for sentence in sentences:
        if not sentence.strip():
            continue

        # Find all citation IDs in this sentence
        cite_ids = _CITATION_PATTERN.findall(sentence)
        citations = []
        for cid in cite_ids:
            chunk = chunk_map.get(cid)
            if chunk:
                citations.append(Citation(
                    chunk_id=cid,
                    document_id=chunk.document_id,
                    document_path=chunk.document_path,
                    page_number=chunk.page_number,
                    bbox=chunk.bbox,
                    modality=chunk.modality,
                    excerpt=_get_excerpt(chunk),
                ))

        # Clean the sentence (remove citation markers for display)
        clean = _CITATION_PATTERN.sub("", sentence).strip()
        if clean:
            results.append((clean, citations))

    return results


def strip_uncited_claims(
    text: str,
    chunk_map: dict[str, Chunk],
) -> str:
    """Remove sentences without citations from the answer.

    This enforces the "grounded or silent" principle: every claim
    in the final answer must be cited. Uncited sentences are dropped.

    Exceptions: sentences starting with "Based on", "I cannot", or
    "The documents" are kept as meta-commentary.
    """
    META_PREFIXES = (
        "based on",
        "i cannot",
        "i don't",
        "the documents",
        "the provided",
        "according to",
        "note:",
        "note that",
    )

    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept: list[str] = []

    for sentence in sentences:
        if not sentence.strip():
            continue

        # Keep meta-commentary
        lower = sentence.strip().lower()
        if any(lower.startswith(p) for p in META_PREFIXES):
            kept.append(sentence)
            continue

        # Keep cited sentences
        if _CITATION_PATTERN.search(sentence):
            kept.append(sentence)
            continue

        # Drop uncited factual claims

    return " ".join(kept)


def _get_excerpt(chunk: Chunk, max_len: int = 100) -> str:
    """Get a short excerpt from a chunk for citation display."""
    if chunk.content_text:
        text = chunk.content_text[:max_len]
        if len(chunk.content_text) > max_len:
            text += "..."
        return text
    return f"[{chunk.modality.value} on page {chunk.page_number}]"
