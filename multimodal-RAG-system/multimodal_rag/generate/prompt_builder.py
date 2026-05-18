"""Prompt builder — assembles multimodal messages for VLM calls.

This is where the "images flow through, not around" principle materializes.
When retrieved chunks include images, we send the raw image bytes to the VLM,
not text descriptions of those images.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

from multimodal_rag.config import GenerationConfig
from multimodal_rag.schemas import Chunk, Modality, Query

logger = logging.getLogger(__name__)

# System prompt that enforces grounded, cited answers
SYSTEM_PROMPT = """You are a precise document analysis assistant. You answer questions using ONLY the provided document chunks. Follow these rules strictly:

1. GROUNDED ANSWERS ONLY: Every claim must be supported by at least one provided chunk. If you cannot find support in the chunks, say "I cannot determine this from the provided documents."

2. CITE EVERY CLAIM: After each claim, cite the source using [chunk_id]. For example: "Revenue grew 15% [abc123]."

3. USE VISUAL CONTENT: When image chunks are provided, analyze them directly. Describe what you see in charts, figures, and diagrams. Do not ignore visual content.

4. CROSS-MODAL REASONING: When answering questions that span text and images/tables, synthesize information across modalities. Compare numbers in tables with trends in charts.

5. CONFIDENCE: If you are uncertain about a claim, prefix it with "Based on the available chunks," and still cite the most relevant chunk.

6. FORMAT: Structure your answer clearly. Use bullet points for lists. Reference specific page numbers when available."""

CHUNK_TEMPLATE = """--- Chunk {index} ---
ID: {chunk_id}
Type: {modality}
Page: {page}
Section: {section}
Content:
{content}
---"""


def build_messages(
    query: Query,
    chunks: list[Chunk],
    config: GenerationConfig | None = None,
) -> list[dict[str, Any]]:
    """Build a multimodal message list for a VLM API call.

    Text chunks become text content blocks.
    Visual chunks become image_url content blocks with base64-encoded bytes.
    Tables become text blocks with their Markdown representation.

    Returns messages in the OpenAI-compatible format (works for both
    Anthropic and OpenAI with minimal adaptation).
    """
    config = config or GenerationConfig()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    # Build context content blocks
    context_blocks: list[dict[str, Any]] = []
    image_count = 0

    for i, chunk in enumerate(chunks):
        section = " > ".join(chunk.parent_heading_path) if chunk.parent_heading_path else chunk.parent_section

        # Add text representation for every chunk
        text_content = CHUNK_TEMPLATE.format(
            index=i + 1,
            chunk_id=chunk.id,
            modality=chunk.modality.value,
            page=chunk.page_number,
            section=section or "N/A",
            content=chunk.content_text or f"[{chunk.modality.value} content]",
        )
        context_blocks.append({"type": "text", "text": text_content})

        # For visual chunks, also include the raw image
        if chunk.is_visual and chunk.content_bytes and image_count < config.max_images_per_query:
            image_b64 = base64.b64encode(chunk.content_bytes).decode("utf-8")
            # Detect image type from bytes
            mime_type = _detect_mime_type(chunk.content_bytes)
            context_blocks.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{image_b64}",
                },
            })
            image_count += 1

    # Add the user question
    context_blocks.append({
        "type": "text",
        "text": f"\n\nQuestion: {query.text}\n\nAnswer with citations [chunk_id] for every claim:",
    })

    messages.append({"role": "user", "content": context_blocks})

    return messages


def build_anthropic_messages(
    query: Query,
    chunks: list[Chunk],
    config: GenerationConfig | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Build messages in Anthropic's native format.

    Returns (system_prompt, messages) tuple.
    Anthropic uses a different content block format for images.
    """
    config = config or GenerationConfig()

    content_blocks: list[dict[str, Any]] = []
    image_count = 0

    for i, chunk in enumerate(chunks):
        section = " > ".join(chunk.parent_heading_path) if chunk.parent_heading_path else chunk.parent_section

        text_content = CHUNK_TEMPLATE.format(
            index=i + 1,
            chunk_id=chunk.id,
            modality=chunk.modality.value,
            page=chunk.page_number,
            section=section or "N/A",
            content=chunk.content_text or f"[{chunk.modality.value} content]",
        )
        content_blocks.append({"type": "text", "text": text_content})

        if chunk.is_visual and chunk.content_bytes and image_count < config.max_images_per_query:
            mime_type = _detect_mime_type(chunk.content_bytes)
            image_b64 = base64.b64encode(chunk.content_bytes).decode("utf-8")
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime_type,
                    "data": image_b64,
                },
            })
            image_count += 1

    content_blocks.append({
        "type": "text",
        "text": f"\n\nQuestion: {query.text}\n\nAnswer with citations [chunk_id] for every claim:",
    })

    messages = [{"role": "user", "content": content_blocks}]
    return SYSTEM_PROMPT, messages


def _detect_mime_type(data: bytes) -> str:
    """Detect image MIME type from magic bytes."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:2] == b"\xff\xd8":
        return "image/jpeg"
    if data[:4] == b"GIF8":
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"  # Default assumption
