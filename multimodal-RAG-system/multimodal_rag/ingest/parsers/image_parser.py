"""Parser for standalone image files (PNG, JPG, etc.)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from multimodal_rag.ingest.parsers._base import BaseParser
from multimodal_rag.schemas import BBox, Chunk, Document, Modality

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


class ImageParser(BaseParser):
    def supported_extensions(self) -> list[str]:
        return list(_IMAGE_EXTENSIONS)

    def can_parse(self, path: Path) -> bool:
        return path.suffix.lower() in _IMAGE_EXTENSIONS

    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        file_bytes = path.read_bytes()
        doc_id = hashlib.sha256(file_bytes).hexdigest()[:16]

        from PIL import Image
        import io

        img = Image.open(io.BytesIO(file_bytes))
        width, height = img.size

        # Convert to PNG bytes
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        document = Document(
            id=doc_id,
            path=str(path),
            title=path.stem,
            file_type=path.suffix.lstrip(".").lower(),
            num_pages=1,
        )

        chunk = Chunk(
            document_id=doc_id,
            document_path=str(path),
            document_title=path.stem,
            modality=Modality.IMAGE,
            content_bytes=png_bytes,
            page_number=1,
            bbox=BBox(x0=0, y0=0, x1=float(width), y1=float(height)),
            metadata={"image_width": width, "image_height": height},
        )
        chunk.compute_id()

        return document, [chunk]
