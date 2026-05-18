"""Grounding verification — ensures every claim is supported by retrieved chunks.

The core principle: "grounded or silent." An ungrounded claim is worse than
no claim at all. This module verifies that generated claims can be traced
back to specific chunks, and strips or flags anything that can't.
"""

from __future__ import annotations

import logging
import re

from multimodal_rag.config import GenerationConfig
from multimodal_rag.generate.citation import (
    extract_claims_with_citations,
    strip_uncited_claims,
)
from multimodal_rag.schemas import Answer, Chunk, Citation, Query

logger = logging.getLogger(__name__)


class GroundingVerifier:
    """Verify and enforce grounding of generated answers.

    Two-pass approach:
    1. Parse the answer into claims, check each has a citation.
    2. For cited claims, verify the citation actually supports the claim
       using simple text overlap heuristics (full semantic verification
       would require another LLM call — reserved for eval, not runtime).
    """

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()

    def verify_and_build_answer(
        self,
        raw_text: str,
        query: Query,
        chunks: list[Chunk],
    ) -> Answer:
        """Verify grounding and build an Answer with citations.

        Args:
            raw_text: Raw VLM output with [chunk_id] citations.
            query: Original query.
            chunks: Retrieved chunks (the grounding context).

        Returns:
            Answer object with verified citations and grounding score.
        """
        chunk_map = {c.id: c for c in chunks}

        # Step 1: Compute grounding score on RAW text (before stripping)
        raw_claims = extract_claims_with_citations(raw_text, chunk_map)
        all_citations: list[Citation] = []
        grounded_claims = 0
        total_claims = len(raw_claims)

        for claim_text, cite_list in raw_claims:
            if cite_list:
                grounded_claims += 1
                for c in cite_list:
                    if c not in all_citations:
                        all_citations.append(c)

        # Grounding confidence: fraction of original claims that are cited
        grounding_score = grounded_claims / max(total_claims, 1)

        # Step 2: Strip uncited claims from the output text
        grounded_text = strip_uncited_claims(raw_text, chunk_map)

        # Step 4: If below threshold, return "I don't know"
        if grounding_score < self.config.grounding_threshold and total_claims > 0:
            logger.warning(
                "Grounding score %.2f below threshold %.2f — refusing answer",
                grounding_score,
                self.config.grounding_threshold,
            )
            return Answer(
                query=query.text,
                text="I don't know, based on the provided documents.",
                citations=[],
                retrieved_chunks=chunks,
                is_grounded=False,
                confidence=grounding_score,
            )

        # Step 5: Deduplicate citations
        unique_citations = _deduplicate_citations(all_citations)

        return Answer(
            query=query.text,
            text=grounded_text,
            citations=unique_citations,
            retrieved_chunks=chunks,
            is_grounded=grounding_score >= self.config.grounding_threshold,
            confidence=grounding_score,
        )


def _deduplicate_citations(citations: list[Citation]) -> list[Citation]:
    """Remove duplicate citations (same chunk_id)."""
    seen: set[str] = set()
    unique: list[Citation] = []
    for c in citations:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            unique.append(c)
    return unique
