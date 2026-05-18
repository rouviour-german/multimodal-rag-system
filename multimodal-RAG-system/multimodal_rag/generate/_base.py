"""Base generation contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod

from multimodal_rag.schemas import Answer, Chunk, Query


class BaseAnswerer(ABC):
    """Generate grounded answers from retrieved chunks using a VLM.

    The answerer:
    - Sends raw image bytes to the VLM (never caption surrogates)
    - Extracts claims from the generated text
    - Verifies each claim against retrieved chunks
    - Strips ungrounded claims
    - Produces Citation objects with page + bbox
    """

    @abstractmethod
    async def answer(self, query: Query, chunks: list[Chunk]) -> Answer:
        """Generate a grounded, cited answer.

        If grounding confidence is below threshold, returns an Answer
        with text = "I don't know, based on the provided documents."
        """
        ...


class BaseGrounder(ABC):
    """Verify claims against retrieved content."""

    @abstractmethod
    def verify_claims(
        self,
        claims: list[str],
        chunks: list[Chunk],
        threshold: float = 0.5,
    ) -> list[tuple[str, str | None, float]]:
        """For each claim, return (claim_text, supporting_chunk_id or None, confidence)."""
        ...
