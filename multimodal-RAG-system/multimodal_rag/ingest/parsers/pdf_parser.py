"""PDF parser using PyMuPDF with layout-preserving extraction.

Extracts text blocks, images, and tables with bounding boxes and reading order.
This is the most critical parser — PDFs are the primary use case.
"""

from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path

import fitz  # PyMuPDF

from multimodal_rag.config import IngestConfig
from multimodal_rag.ingest.parsers._base import BaseParser
from multimodal_rag.schemas import BBox, Chunk, Document, Modality, TableData

logger = logging.getLogger(__name__)


class PDFParser(BaseParser):
    """Parse PDFs with layout-preserving extraction via PyMuPDF.

    Strategy:
    1. Extract text blocks with bounding boxes (dict-mode extraction)
    2. Extract images with bounding boxes
    3. Detect tables via heuristic line detection (basic) or delegate to table extractor
    4. Assign reading order by (page, y-position, x-position)
    """

    def __init__(self, config: IngestConfig | None = None) -> None:
        self.config = config or IngestConfig()

    def supported_extensions(self) -> list[str]:
        return [".pdf"]

    def can_parse(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        file_bytes = path.read_bytes()
        doc_id = hashlib.sha256(file_bytes).hexdigest()[:16]

        pdf = fitz.open(path)
        title = pdf.metadata.get("title", "") or path.stem if pdf.metadata else path.stem

        document = Document(
            id=doc_id,
            path=str(path),
            title=title,
            file_type="pdf",
            num_pages=len(pdf),
            metadata={k: v for k, v in (pdf.metadata or {}).items() if v},
        )

        chunks: list[Chunk] = []
        max_pages = self.config.max_pages or len(pdf)

        for page_idx in range(min(len(pdf), max_pages)):
            page = pdf[page_idx]
            page_num = page_idx + 1

            # Extract text blocks with layout
            text_chunks = self._extract_text_blocks(page, page_num, doc_id, path, title)
            chunks.extend(text_chunks)

            # Extract images
            if self.config.extract_images:
                image_chunks = self._extract_images(page, page_num, doc_id, path, title)
                chunks.extend(image_chunks)

        pdf.close()

        # Assign reading order across the full document
        chunks = self._assign_reading_order(chunks)

        # Compute stable IDs
        for chunk in chunks:
            chunk.compute_id()

        # Set neighbor links
        self._link_neighbors(chunks)

        return document, chunks

    def _extract_text_blocks(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        doc_path: Path,
        doc_title: str,
    ) -> list[Chunk]:
        """Extract text blocks with bounding boxes using PyMuPDF dict extraction."""
        chunks: list[Chunk] = []

        # "dict" mode gives us blocks with precise bounding boxes
        page_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

        for block in page_dict.get("blocks", []):
            if block["type"] != 0:  # 0 = text block, 1 = image block
                continue

            # Assemble text from spans within the block
            block_text = ""
            for line in block.get("lines", []):
                line_text = ""
                for span in line.get("spans", []):
                    line_text += span.get("text", "")
                if line_text.strip():
                    block_text += line_text + "\n"

            block_text = block_text.strip()
            if not block_text or len(block_text) < 3:
                continue

            bbox = BBox(
                x0=block["bbox"][0],
                y0=block["bbox"][1],
                x1=block["bbox"][2],
                y1=block["bbox"][3],
            )

            chunks.append(
                Chunk(
                    document_id=doc_id,
                    document_path=str(doc_path),
                    document_title=doc_title,
                    modality=Modality.TEXT,
                    content_text=block_text,
                    page_number=page_num,
                    bbox=bbox,
                )
            )

        return chunks

    def _extract_images(
        self,
        page: fitz.Page,
        page_num: int,
        doc_id: str,
        doc_path: Path,
        doc_title: str,
    ) -> list[Chunk]:
        """Extract embedded images with bounding boxes."""
        chunks: list[Chunk] = []
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]

            try:
                base_image = page.parent.extract_image(xref)
            except Exception:
                logger.debug("Failed to extract image xref=%d on page %d", xref, page_num)
                continue

            if not base_image or not base_image.get("image"):
                continue

            image_bytes = base_image["image"]

            # Get image bbox on page
            bbox = self._get_image_bbox(page, img_info)
            if bbox and bbox.area < self.config.min_image_area:
                continue  # Skip tiny images (icons, bullets, etc.)

            # Convert to PNG if not already
            image_bytes = self._ensure_png(image_bytes, base_image.get("ext", "png"))

            chunks.append(
                Chunk(
                    document_id=doc_id,
                    document_path=str(doc_path),
                    document_title=doc_title,
                    modality=Modality.IMAGE,
                    content_bytes=image_bytes,
                    page_number=page_num,
                    bbox=bbox,
                    metadata={
                        "image_width": base_image.get("width", 0),
                        "image_height": base_image.get("height", 0),
                        "image_format": base_image.get("ext", "unknown"),
                    },
                )
            )

        return chunks

    def _get_image_bbox(self, page: fitz.Page, img_info: tuple) -> BBox | None:
        """Find the bounding box of an image on the page."""
        xref = img_info[0]
        try:
            rects = page.get_image_rects(xref)
            if rects:
                r = rects[0]
                return BBox(x0=r.x0, y0=r.y0, x1=r.x1, y1=r.y1)
        except Exception:
            pass
        return None

    def _ensure_png(self, image_bytes: bytes, ext: str) -> bytes:
        """Convert image to PNG format if it isn't already."""
        if ext.lower() == "png":
            return image_bytes
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(image_bytes))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
        except Exception:
            return image_bytes  # Return original if conversion fails

    def _assign_reading_order(self, chunks: list[Chunk]) -> list[Chunk]:
        """Sort chunks by (page_number, y-position, x-position) and assign order indices."""
        def sort_key(c: Chunk) -> tuple[int, float, float]:
            if c.bbox:
                return (c.page_number, c.bbox.y0, c.bbox.x0)
            return (c.page_number, 0.0, 0.0)

        chunks.sort(key=sort_key)
        for i, chunk in enumerate(chunks):
            chunk.reading_order_index = i
        return chunks

    def _link_neighbors(self, chunks: list[Chunk]) -> None:
        """Set neighbor IDs for context expansion."""
        for i, chunk in enumerate(chunks):
            neighbors: list[str] = []
            if i > 0 and chunks[i - 1].page_number == chunk.page_number:
                neighbors.append(chunks[i - 1].id)
            if i < len(chunks) - 1 and chunks[i + 1].page_number == chunk.page_number:
                neighbors.append(chunks[i + 1].id)
            chunk.neighbors = neighbors
