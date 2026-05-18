"""VLM answerer — the generation layer.

Sends raw image bytes + text chunks to a vision-language model and
produces a grounded, cited answer. This is the end of the pipeline.

Supports two backends:
- Anthropic (Claude 3.5+ with vision)
- OpenAI (GPT-4o with vision)
"""

from __future__ import annotations

import logging
from typing import Any

from multimodal_rag.config import GenerationConfig, Settings
from multimodal_rag.generate.grounding import GroundingVerifier
from multimodal_rag.generate.prompt_builder import (
    build_anthropic_messages,
    build_messages,
)
from multimodal_rag.schemas import Answer, Chunk, Query

logger = logging.getLogger(__name__)


class VLMAnswerer:
    """Generate grounded answers using a vision-language model.

    The key principle: images are sent as raw bytes to the VLM.
    We never substitute captions for images. The model sees the actual
    pixels of charts, figures, and diagrams.
    """

    def __init__(
        self,
        config: GenerationConfig | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.config = config or GenerationConfig()
        self._settings = settings or Settings()
        self._verifier = GroundingVerifier(self.config)
        self._client: Any = None

    def answer(self, query: Query, chunks: list[Chunk]) -> Answer:
        """Generate a grounded answer from retrieved chunks.

        Args:
            query: The user's question.
            chunks: Retrieved and reranked chunks (may include visual chunks).

        Returns:
            Answer with citations, grounding score, and the chunks used.
        """
        if not chunks:
            return Answer(
                query=query.text,
                text="I don't know, based on the provided documents.",
                citations=[],
                retrieved_chunks=[],
                is_grounded=False,
                confidence=0.0,
            )

        # Generate raw response from VLM
        raw_text = self._call_vlm(query, chunks)

        # Verify grounding and build answer
        answer = self._verifier.verify_and_build_answer(raw_text, query, chunks)

        return answer

    def _call_vlm(self, query: Query, chunks: list[Chunk]) -> str:
        """Call the VLM API and return raw text response."""
        if self.config.provider == "anthropic":
            return self._call_anthropic(query, chunks)
        elif self.config.provider == "openai":
            return self._call_openai(query, chunks)
        else:
            raise ValueError(f"Unknown provider: {self.config.provider}")

    def _call_anthropic(self, query: Query, chunks: list[Chunk]) -> str:
        """Call Anthropic Claude with vision support."""
        import anthropic

        if self._client is None:
            self._client = anthropic.Anthropic(
                api_key=self._settings.anthropic_api_key or None,
            )

        system_prompt, messages = build_anthropic_messages(query, chunks, self.config)

        response = self._client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system_prompt,
            messages=messages,
        )

        return response.content[0].text

    def _call_openai(self, query: Query, chunks: list[Chunk]) -> str:
        """Call OpenAI GPT-4o with vision support."""
        import openai

        if self._client is None:
            self._client = openai.OpenAI(
                api_key=self._settings.openai_api_key or None,
            )

        messages = build_messages(query, chunks, self.config)

        response = self._client.chat.completions.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=messages,
        )

        return response.choices[0].message.content


class MockVLMAnswerer:
    """Mock VLM answerer for testing. Returns deterministic grounded responses."""

    def __init__(
        self,
        config: GenerationConfig | None = None,
    ) -> None:
        self.config = config or GenerationConfig()
        self._verifier = GroundingVerifier(self.config)

    def answer(self, query: Query, chunks: list[Chunk]) -> Answer:
        if not chunks:
            return Answer(
                query=query.text,
                text="I don't know, based on the provided documents.",
                citations=[],
                retrieved_chunks=[],
                is_grounded=False,
                confidence=0.0,
            )

        # Build a synthetic grounded answer referencing all chunks
        parts: list[str] = []
        for chunk in chunks:
            if chunk.content_text:
                excerpt = chunk.content_text[:80]
                parts.append(f"Based on the document: {excerpt} [{chunk.id}].")

        if not parts:
            parts.append("I don't know, based on the provided documents.")

        raw_text = " ".join(parts)
        return self._verifier.verify_and_build_answer(raw_text, query, chunks)
