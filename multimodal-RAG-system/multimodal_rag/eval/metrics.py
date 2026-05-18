"""Evaluation metrics for multimodal RAG.

Pure Python implementations — no external dependencies beyond the project's own
schemas.  Every function operates on plain Python types or the Chunk / Answer /
Claim models defined in ``multimodal_rag.schemas``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from multimodal_rag.schemas import Answer, Chunk


# ---------------------------------------------------------------------------
# Retrieval metrics
# ---------------------------------------------------------------------------


def recall_at_k(
    relevant_ids: Sequence[str],
    retrieved_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of relevant items found in the top-*k* retrieved results.

    Returns 0.0 when *relevant_ids* is empty.
    """
    if not relevant_ids:
        return 0.0
    top_k = set(retrieved_ids[:k])
    hits = sum(1 for rid in relevant_ids if rid in top_k)
    return hits / len(relevant_ids)


def precision_at_k(
    relevant_ids: Sequence[str],
    retrieved_ids: Sequence[str],
    k: int,
) -> float:
    """Fraction of top-*k* retrieved items that are relevant.

    Returns 0.0 when *k* is zero.
    """
    if k <= 0:
        return 0.0
    top_k = list(retrieved_ids[:k])
    if not top_k:
        return 0.0
    relevant = set(relevant_ids)
    hits = sum(1 for rid in top_k if rid in relevant)
    return hits / k


def mrr(
    relevant_ids: Sequence[str],
    retrieved_ids: Sequence[str],
) -> float:
    """Mean Reciprocal Rank — reciprocal of the rank of the first relevant item.

    Returns 0.0 if no relevant item appears in *retrieved_ids*.
    """
    relevant = set(relevant_ids)
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    relevant_ids: Sequence[str],
    retrieved_ids: Sequence[str],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at *k*.

    Uses binary relevance: 1 if the item is in *relevant_ids*, else 0.
    Returns 0.0 when there are no relevant items or *k* is zero.
    """
    if k <= 0 or not relevant_ids:
        return 0.0

    relevant = set(relevant_ids)

    # DCG of the retrieved list
    dcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant:
            dcg += 1.0 / math.log2(i + 2)  # i+2 because rank is 1-based

    # Ideal DCG: all relevant items at the top
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


# ---------------------------------------------------------------------------
# Generation / grounding metrics
# ---------------------------------------------------------------------------

# Sentence-splitting heuristic: split on period / excl / question mark followed
# by whitespace or end of string, but not on common abbreviations.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _split_sentences(text: str) -> list[str]:
    """Split *text* into rough sentence-level segments."""
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _tokenize(text: str) -> set[str]:
    """Lowercase word tokenisation for keyword overlap."""
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def faithfulness_score(answer: str, chunks: list[Chunk]) -> float:
    """Estimate how well *answer* is supported by the retrieved *chunks*.

    Strategy: split the answer into sentences, build a bag-of-words for the
    combined chunk text, and measure what fraction of answer sentences have
    at least 50 % keyword overlap with the chunk corpus.  Returns a float
    in [0, 1].
    """
    if not answer.strip():
        return 0.0

    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0

    # Build corpus vocabulary from all chunk text
    corpus_tokens = set()
    for chunk in chunks:
        corpus_tokens |= _tokenize(chunk.content_text)

    if not corpus_tokens:
        return 0.0

    supported = 0
    for sentence in sentences:
        tokens = _tokenize(sentence)
        if not tokens:
            continue
        overlap = len(tokens & corpus_tokens) / len(tokens)
        if overlap >= 0.5:
            supported += 1

    return supported / len(sentences)


def answer_relevance(query_text: str, answer_text: str) -> float:
    """Simple keyword-overlap relevance between *query_text* and *answer_text*.

    Returns the Jaccard similarity of the two token sets, in [0, 1].
    """
    q_tokens = _tokenize(query_text)
    a_tokens = _tokenize(answer_text)
    if not q_tokens or not a_tokens:
        return 0.0
    intersection = q_tokens & a_tokens
    union = q_tokens | a_tokens
    return len(intersection) / len(union)


def citation_coverage(answer: Answer) -> float:
    """Fraction of claims in *answer* that carry a citation.

    Returns 1.0 when there are no claims (vacuously true).
    """
    if not answer.claims:
        return 1.0
    cited = sum(1 for claim in answer.claims if claim.citation is not None)
    return cited / len(answer.claims)


def grounding_rate(answers: Sequence[Answer]) -> float:
    """Percentage of *answers* whose ``is_grounded`` flag is True.

    Returns 0.0 for an empty sequence.
    """
    if not answers:
        return 0.0
    grounded = sum(1 for a in answers if a.is_grounded)
    return grounded / len(answers)
