"""Visual embedder using OpenCLIP (SigLIP by default).

Embeds image bytes directly — no caption intermediary. This is the core
multimodal principle: images are queried as images, not as text surrogates.
"""

from __future__ import annotations

import io
import logging
from typing import Any

from multimodal_rag.config import VisualEmbedderConfig
from multimodal_rag.embed._base import BaseEmbedder
from multimodal_rag.schemas import Chunk

logger = logging.getLogger(__name__)


class VisualEmbedder(BaseEmbedder):
    """Embed images using a vision encoder (SigLIP via OpenCLIP).

    Populates chunk.embedding_visual for chunks with content_bytes.
    Also supports text→visual-space embedding for cross-modal queries.
    """

    def __init__(self, config: VisualEmbedderConfig | None = None) -> None:
        self.config = config or VisualEmbedderConfig()
        self._model: Any = None
        self._preprocess: Any = None
        self._tokenizer: Any = None

    @property
    def dimension(self) -> int:
        return self.config.dimension

    def _load_model(self) -> None:
        if self._model is not None:
            return

        import open_clip
        import torch

        logger.info(
            "Loading visual embedder: %s (%s)",
            self.config.model_name,
            self.config.pretrained,
        )

        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            self.config.model_name,
            pretrained=self.config.pretrained,
        )
        self._tokenizer = open_clip.get_tokenizer(self.config.model_name)

        device = self.config.device
        self._model = self._model.to(device)
        self._model.eval()
        self._device = device

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        import torch
        from PIL import Image

        visual_chunks = [(i, c) for i, c in enumerate(chunks) if c.content_bytes]
        if not visual_chunks:
            return chunks

        self._load_model()

        # Process in batches
        batch_size = self.config.batch_size
        for batch_start in range(0, len(visual_chunks), batch_size):
            batch = visual_chunks[batch_start : batch_start + batch_size]

            images = []
            for _, chunk in batch:
                img = Image.open(io.BytesIO(chunk.content_bytes))  # type: ignore[arg-type]
                img = img.convert("RGB")
                images.append(self._preprocess(img))

            image_tensor = torch.stack(images).to(self._device)

            with torch.no_grad():
                features = self._model.encode_image(image_tensor)
                if self.config.normalize:
                    features = features / features.norm(dim=-1, keepdim=True)

            for j, (idx, _) in enumerate(batch):
                chunks[idx].embedding_visual = features[j].cpu().tolist()

        return chunks

    def embed_query(self, text: str) -> list[float]:
        """Embed a text query into visual embedding space for cross-modal retrieval."""
        import torch

        self._load_model()

        tokens = self._tokenizer([text]).to(self._device)
        with torch.no_grad():
            features = self._model.encode_text(tokens)
            if self.config.normalize:
                features = features / features.norm(dim=-1, keepdim=True)

        return features[0].cpu().tolist()
